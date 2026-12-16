from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .representation import (
    ROTATION_GATES,
    TWO_QUBIT_GATES,
    CircuitState,
    CircuitVocabulary,
    circular_to_angle,
    derive_slots,
    normalize_circular,
)


def global_mean_pool(
    x: torch.Tensor, batch: torch.Tensor, num_graphs: int | None = None
) -> torch.Tensor:
    if num_graphs is None:
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    output = torch.zeros((num_graphs, x.size(-1)), device=x.device, dtype=x.dtype)
    output.index_add_(0, batch, x)
    counts = torch.zeros(num_graphs, device=x.device, dtype=x.dtype)
    counts.index_add_(0, batch, torch.ones(batch.numel(), device=x.device, dtype=x.dtype))
    return output / counts.clamp(min=1.0).unsqueeze(-1)


class GraphConvLayer(nn.Module):
    """Exact architecture used by quantum_circuit_gnn_plots_3."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.skip = (
            nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        )
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        hidden = self.lin(x)
        if edge_index.numel():
            source, destination = edge_index
            aggregate = torch.zeros_like(hidden)
            aggregate.index_add_(0, destination, hidden[source])
            degree = torch.zeros(hidden.size(0), device=hidden.device, dtype=hidden.dtype)
            degree.index_add_(
                0,
                destination,
                torch.ones(destination.numel(), device=hidden.device, dtype=hidden.dtype),
            )
            hidden = hidden + aggregate / degree.clamp(min=1.0).unsqueeze(-1)
        return self.dropout(F.leaky_relu(self.norm(hidden), 0.02))


class QuantumCircuitGNN(nn.Module):
    def __init__(
        self,
        node_dim: int = 17,
        global_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.node_in = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [GraphConvLayer(hidden_dim, hidden_dim, dropout) for _ in range(num_layers)]
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(global_dim, 32),
            nn.LeakyReLU(0.02),
            nn.Linear(32, 32),
            nn.LeakyReLU(0.02),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 32, 256),
            nn.LeakyReLU(0.02),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.02),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.02),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        hidden = F.leaky_relu(self.node_in(x), 0.02)
        for convolution in self.convs:
            hidden = convolution(hidden, edge_index)
        pooled = global_mean_pool(hidden, batch)
        if global_features.dim() == 1:
            global_features = global_features.unsqueeze(0)
        global_hidden = self.global_mlp(global_features)
        return self.head(torch.cat([pooled, global_hidden], dim=-1)).squeeze(-1)


@dataclass
class GuidanceResult:
    energy: torch.Tensor
    active_gradient: torch.Tensor | None
    gate_gradient: torch.Tensor | None
    placement_gradient: torch.Tensor | None
    theta_gradient: torch.Tensor | None


class FrozenEnergyPredictor:
    """Adapter from soft diffusion decisions into the supplied pretrained GNN."""

    predictor_gate_vocab = ("H", "RX", "RY", "RZ", "CZ", "CNOT", "OTHER")

    def __init__(
        self,
        checkpoint: str | Path,
        vocab: CircuitVocabulary,
        device: torch.device | str,
    ) -> None:
        self.device = torch.device(device)
        self.vocab = vocab
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model = QuantumCircuitGNN(dropout=0.0).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        stats = payload["stats"]
        self.x_mean = torch.as_tensor(stats["x_mean"], device=self.device)
        self.x_std = torch.as_tensor(stats["x_std"], device=self.device)
        self.g_mean = torch.as_tensor(stats["g_mean"], device=self.device)
        self.g_std = torch.as_tensor(stats["g_std"], device=self.device)

    def _hard_topology(
        self,
        active_logits: torch.Tensor,
        gate_logits: torch.Tensor,
        placement_logits: torch.Tensor,
    ) -> tuple[list[int], list[tuple[int, int]], list[dict[str, Any]]]:
        hard_active = active_logits.argmax(dim=-1)
        hard_gate = gate_logits.argmax(dim=-1)
        hard_placement = placement_logits.argmax(dim=-1)
        hard_theta = torch.zeros((*hard_gate.shape, 2), device=hard_gate.device, dtype=torch.float32)
        hard_state = CircuitState(hard_active, hard_gate, hard_theta, hard_placement)
        slots = derive_slots(hard_state, self.vocab)
        selected = [int(slot["slot"]) for slot in slots]
        node_index = {f"q{q}": q for q in range(self.vocab.max_qubits)}
        for gate_index in range(len(slots)):
            node_index[f"g{gate_index}"] = self.vocab.max_qubits + gate_index
        directed_edges: list[tuple[int, int]] = []
        previous: list[int | None] = [None] * self.vocab.max_qubits
        for gate_index, slot in enumerate(slots):
            gate_node = self.vocab.max_qubits + gate_index
            for qubit in slot["qubits"]:
                directed_edges.extend([(gate_node, qubit), (qubit, gate_node)])
                if previous[qubit] is not None:
                    directed_edges.extend([(previous[qubit], gate_node), (gate_node, previous[qubit])])
                previous[qubit] = gate_node
        return selected, directed_edges, slots

    def _soft_features(
        self,
        active_logits: torch.Tensor,
        gate_logits: torch.Tensor,
        placement_logits: torch.Tensor,
        theta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        selected, edges, slots = self._hard_topology(
            active_logits.detach(), gate_logits.detach(), placement_logits.detach()
        )
        # Preserve the existing predictor feature contract: it still receives one scalar angle.
        # atan2 is differentiable, so energy guidance gradients flow back to both circular channels.
        theta_angle = circular_to_angle(normalize_circular(theta))
        if not selected:
            # Keep one straight-through gate node so gradients can revive an empty circuit.
            selected = [int(active_logits[:, 1].argmax().item())]
            slots = [{"layer_index": 0, "qubits": (0,), "arity": 1}]
            edges = [
                (self.vocab.max_qubits, 0),
                (0, self.vocab.max_qubits),
            ]
        active_prob = active_logits.softmax(dim=-1)[:, 1]
        gate_prob = gate_logits.softmax(dim=-1)
        placement_prob = placement_logits.softmax(dim=-1)
        node_count = self.vocab.max_qubits + len(selected)
        degree = torch.zeros(node_count, device=self.device)
        if edges:
            edge_tensor = torch.tensor(edges, dtype=torch.long, device=self.device).t().contiguous()
            degree.index_add_(
                0,
                edge_tensor[1],
                torch.ones(edge_tensor.size(1), device=self.device),
            )
        else:
            edge_tensor = torch.zeros((2, 0), dtype=torch.long, device=self.device)
        features = []
        denominator = max(1, node_count - 1)
        for qubit in range(self.vocab.max_qubits):
            gate_one_hot = torch.zeros(7, device=self.device)
            vector = torch.cat(
                [
                    torch.tensor(
                        [
                            1.0,
                            0.0,
                            qubit / denominator,
                            degree[qubit] / denominator,
                        ],
                        device=self.device,
                    ),
                    gate_one_hot,
                    torch.tensor(
                        [
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            qubit / max(1, self.vocab.max_qubits - 1),
                            0.0,
                        ],
                        device=self.device,
                    ),
                ]
            )
            features.append(vector)
        single_ids = [
            self.vocab.gate_types.index(name)
            for name in self.vocab.gate_types
            if name not in TWO_QUBIT_GATES
        ]
        two_ids = [
            self.vocab.gate_types.index(name)
            for name in self.vocab.gate_types
            if name in TWO_QUBIT_GATES
        ]
        max_layer = max(1, max(int(slot["layer_index"]) for slot in slots))
        one_denominator = max(1, self.vocab.max_qubits - 1)
        single_positions = torch.arange(self.vocab.max_qubits, device=self.device).float()
        pair_q0, pair_q1 = [], []
        for placement in range(self.vocab.max_qubits, self.vocab.placement_count):
            q0, q1 = self.vocab.decode_placement(placement, True)
            pair_q0.append(q0)
            pair_q1.append(q1)
        pair_q0_tensor = torch.tensor(pair_q0, device=self.device).float()
        pair_q1_tensor = torch.tensor(pair_q1, device=self.device).float()
        for local_index, slot_index in enumerate(selected):
            slot = slots[local_index]
            probability = gate_prob[slot_index]
            predictor_one_hot = torch.zeros(7, device=self.device)
            for diffusion_id, gate_name in enumerate(self.vocab.gate_types):
                predictor_id = self.predictor_gate_vocab.index(gate_name)
                predictor_one_hot[predictor_id] = probability[diffusion_id]
            single_probability = probability[single_ids].sum()
            two_probability = probability[two_ids].sum()
            arity = 0.5 * single_probability + two_probability
            placement_probability = placement_prob[slot_index]
            q0 = (
                (placement_probability[: self.vocab.max_qubits] * single_positions).sum()
                + (
                    placement_probability[self.vocab.max_qubits :] * pair_q0_tensor
                ).sum()
            ) / one_denominator
            q1 = (
                placement_probability[self.vocab.max_qubits :] * pair_q1_tensor
            ).sum() / one_denominator
            angle_probability = sum(
                probability[self.vocab.gate_types.index(name)] for name in ROTATION_GATES
            )
            soft_active = active_prob[slot_index]
            gate_node_index = self.vocab.max_qubits + local_index
            vector = torch.cat(
                [
                    torch.stack(
                        [
                            torch.zeros((), device=self.device),
                            soft_active,
                            torch.tensor(gate_node_index / denominator, device=self.device),
                            degree[gate_node_index] / denominator,
                        ]
                    ),
                    predictor_one_hot * soft_active,
                    torch.stack(
                        [
                            arity * soft_active,
                            torch.tensor(
                                float(slot["layer_index"]) / max_layer,
                                device=self.device,
                            ),
                            torch.zeros((), device=self.device),
                            theta_angle[slot_index] * angle_probability * soft_active,
                            q0 * soft_active,
                            q1 * soft_active,
                        ]
                    ),
                ]
            )
            features.append(vector)
        x = torch.stack(features)
        num_active = active_prob.sum()
        expected_two = (
            active_prob.unsqueeze(-1) * gate_prob[:, two_ids]
        ).sum()
        expected_single = num_active - expected_two
        # Unknown training-run metadata is set to the checkpoint mean, hence zero after normalization.
        global_raw = self.g_mean.clone()
        global_raw[0] = float(node_count)
        global_raw[1] = float(len(edges) // 2)
        global_raw[2] = float(self.vocab.max_qubits)
        global_raw[3] = num_active
        global_raw[4] = expected_single
        global_raw[5] = expected_two
        global_raw[6] = num_active.clamp(min=1.0)
        normalized_x = (x - self.x_mean) / self.x_std
        normalized_global = (global_raw - self.g_mean) / self.g_std
        batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        return normalized_x, edge_tensor, batch, normalized_global

    def energy_from_logits(
        self,
        active_logits: torch.Tensor,
        gate_logits: torch.Tensor,
        placement_logits: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        x, edge_index, batch, global_features = self._soft_features(
            active_logits, gate_logits, placement_logits, theta
        )
        return self.model(x, edge_index, batch, global_features).reshape(())

    def energy_from_state(self, state: CircuitState) -> float:
        active = state.active.to(self.device).view(-1)
        gate = state.gate.to(self.device).view(-1)
        placement = state.placement.to(self.device).view(-1)
        theta = state.theta.to(self.device)
        active_logits = F.one_hot(active.long(), num_classes=2).float() * 12.0
        gate_logits = F.one_hot(
            gate.long(), num_classes=self.vocab.gate_count
        ).float() * 12.0
        placement_logits = F.one_hot(
            placement.long(), num_classes=self.vocab.placement_count
        ).float() * 12.0
        with torch.no_grad():
            energy = self.energy_from_logits(
                active_logits, gate_logits, placement_logits, theta
            )
        return float(energy.cpu())

    def guide(
        self,
        active_logits: torch.Tensor,
        gate_logits: torch.Tensor,
        placement_logits: torch.Tensor,
        theta: torch.Tensor,
    ) -> GuidanceResult:
        energy = self.energy_from_logits(
            active_logits, gate_logits, placement_logits, theta
        )
        gradients = torch.autograd.grad(
            energy,
            (active_logits, gate_logits, placement_logits, theta),
            allow_unused=True,
        )
        return GuidanceResult(energy, *gradients)

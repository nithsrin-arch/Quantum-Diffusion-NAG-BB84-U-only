from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch


GATE_TYPES = ("H", "RX", "RY", "RZ", "CZ", "CNOT")
ROTATION_GATES = frozenset({"RX", "RY", "RZ"})
TWO_QUBIT_GATES = frozenset({"CZ", "CNOT"})


@dataclass(frozen=True)
class CircuitVocabulary:
    max_qubits: int
    gate_types: tuple[str, ...] = GATE_TYPES

    def __post_init__(self) -> None:
        if self.max_qubits < 2:     # this to make sure that the circuit has at least 2 qubits because we need two qubits for two-qubit gates.
            raise ValueError("max_qubits must be at least 2 for two-qubit gates")

    @property
    def gate_count(self) -> int:        #gate count based on the gate_types tuple.
        return len(self.gate_types)

    @property
    def placement_count(self) -> int:  #placement count. n + n(n-1) this include single and two qubit gates.
        return self.max_qubits + self.max_qubits * (self.max_qubits - 1)

    def gate_id(self, gate: str) -> int:
        gate = str(gate).upper()
        return self.gate_types.index(gate) if gate in self.gate_types else 0

    def placement_id(self, qubits: Sequence[int]) -> int:
        if len(qubits) == 1:
            return int(qubits[0]) % self.max_qubits
        if len(qubits) >= 2:
            control = int(qubits[0]) % self.max_qubits
            target = int(qubits[1]) % self.max_qubits
            if control == target:
                raise ValueError(f"Invalid gate: control and target qubits are the same")
            pair_offset = control * (self.max_qubits - 1) # this is just for optimization and will be used to calculate the target position in a single array.
            target_offset = target if target < control else target - 1
            return self.max_qubits + pair_offset + target_offset
        return 0

    def decode_placement(self, placement: int, two_qubit: bool) -> tuple[int, ...]:  # this function is used to decode the placement back to qubit tuple.
        placement = int(placement)
        if not two_qubit:
            return (placement % self.max_qubits,)
        pair_index = max(0, placement - self.max_qubits) % max(
            1, self.max_qubits * (self.max_qubits - 1)
        )
        control = pair_index // max(1, self.max_qubits - 1)
        target_offset = pair_index % max(1, self.max_qubits - 1)
        target = target_offset if target_offset < control else target_offset + 1
        return (control, target)

    def legal_placement_mask(self, gate_ids: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(
            (*gate_ids.shape, self.placement_count),
            dtype=torch.bool,
            device=gate_ids.device,
        )
        two_gate_ids = {
            self.gate_types.index(gate)
            for gate in TWO_QUBIT_GATES
            if gate in self.gate_types
        }
        two = torch.zeros_like(gate_ids, dtype=torch.bool)
        for gate_id in two_gate_ids:
            two |= gate_ids == gate_id
        result[..., : self.max_qubits] = (~two).unsqueeze(-1)
        result[..., self.max_qubits :] = two.unsqueeze(-1)
        return result


@dataclass
class CircuitState:
    """Independent variables M, C, circular theta=(cos(theta), sin(theta)), and P."""

    active: torch.Tensor
    gate: torch.Tensor
    theta: torch.Tensor
    placement: torch.Tensor

    def to(self, device: torch.device | str) -> "CircuitState": #note all the tensors are moved to the same device or else the computation will fail.
        return CircuitState(
            self.active.to(device),
            self.gate.to(device),
            self.theta.to(device),
            self.placement.to(device),
        )

    def detach(self) -> "CircuitState": #this fucntion is useful when generating outputs to graphs, visualising results, evaluating samples.
        return CircuitState(
            self.active.detach(),
            self.gate.detach(),
            self.theta.detach(),
            self.placement.detach(),
        )

    def clone(self) -> "CircuitState":
        return CircuitState(
            self.active.clone(),
            self.gate.clone(),
            self.theta.clone(),
            self.placement.clone(),
        )


def angle_to_circular(theta: torch.Tensor) -> torch.Tensor:
    """Map angle(s) in radians to circular coordinates (..., 2) = (cos, sin)."""
    return torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)


def circular_to_angle(theta_circular: torch.Tensor) -> torch.Tensor:
    """Decode circular coordinates (..., 2) to the principal angle in [-pi, pi]."""
    if theta_circular.size(-1) != 2:
        raise ValueError(
            "Circular theta must have final dimension 2: (cos(theta), sin(theta))."
        )
    return torch.atan2(theta_circular[..., 1], theta_circular[..., 0])


def normalize_circular(theta_circular: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Project arbitrary 2-D vectors onto S^1, using angle 0 for near-zero vectors."""
    if theta_circular.size(-1) != 2:
        raise ValueError(
            "Circular theta must have final dimension 2: (cos(theta), sin(theta))."
        )
    norm = theta_circular.norm(dim=-1, keepdim=True)
    normalized = theta_circular / norm.clamp(min=eps)
    fallback = torch.zeros_like(theta_circular)
    fallback[..., 0] = 1.0
    return torch.where(norm > eps, normalized, fallback)


def graph_metadata(graph: nx.Graph) -> dict[str, Any]: # reads the metadata from the graph. 
    metadata = graph.graph.get("metadata", {}) if isinstance(graph.graph, dict) else {}
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def _node_qubits(attrs: Mapping[str, Any]) -> tuple[int, ...]:
    qubits = attrs.get("qubits", ())
    if isinstance(qubits, str):
        try:
            qubits = ast.literal_eval(qubits)
        except (SyntaxError, ValueError):
            qubits = ()
    if isinstance(qubits, (int, np.integer)):
        return (int(qubits),)
    return tuple(int(q) for q in qubits or ())

# The below function is required before giving circuit data to a diffusion model.
def graph_to_state(
    graph: nx.Graph,
    vocab: CircuitVocabulary,
    max_slots: int,
    allow_truncation: bool = False, # added to avoid implicit truncation.
) -> CircuitState:
    gate_nodes = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("node_type") == "gate" or str(node).startswith("g"):
            gate_nodes.append((node, attrs))
            # the below function sorts the gate nodes based on layer and then gate id.
    gate_nodes.sort(
        key=lambda item: (
            int(item[1].get("layer_index", item[1].get("layer", 0))),
            int(item[1].get("gate_id", str(item[0])[1:] if str(item[0])[1:].isdigit() else 0)),
        )
    )

    #added this additionally to avoid implicit truncation of gates when the number of gates is greater than the max_slots.
    if len(gate_nodes) > max_slots and not allow_truncation:
        raise ValueError( 
            f"Circuit contains {len(gate_nodes)} gates,"
            f"which exceeds max_slots={max_slots}." 
        )
    selected_gates_nodes = gate_nodes[:max_slots]
    active = torch.zeros(max_slots, dtype=torch.long)
    gate = torch.zeros(max_slots, dtype=torch.long)
    # Rotation parameters are represented on the unit circle as (cos(theta), sin(theta)).
    # Non-rotation/inactive slots stay at (0, 0) and are masked from the angle loss.
    theta = torch.zeros((max_slots, 2), dtype=torch.float32)
    placement = torch.zeros(max_slots, dtype=torch.long)
    
   
    for slot, (_, attrs) in enumerate(selected_gates_nodes):
        gate_name = str(attrs.get("gate_type", "H")).upper()
        gate_id = vocab.gate_id(gate_name)
        qubits = _node_qubits(attrs)
        params = attrs.get("params")
        angle = float(params[0]) if isinstance(params, (list, tuple)) and params else 0.0
        active[slot] = 1
        gate[slot] = gate_id
        if gate_name in ROTATION_GATES:
            theta[slot, 0] = math.cos(angle)
            theta[slot, 1] = math.sin(angle)
        placement[slot] = vocab.placement_id(qubits)
    return CircuitState(active, gate, theta, placement)


def derive_slots(state: CircuitState, vocab: CircuitVocabulary) -> list[dict[str, Any]]:
    active = state.active.detach().cpu().view(-1)
    gate = state.gate.detach().cpu().view(-1)
    theta = circular_to_angle(state.theta.detach().cpu()).view(-1)
    placement = state.placement.detach().cpu().view(-1)
    slots = []
    last_layer = [-1] * vocab.max_qubits
    for slot_index in range(active.numel()):
        if int(active[slot_index]) != 1:
            continue
        gate_id = int(gate[slot_index]) % vocab.gate_count
        gate_name = vocab.gate_types[gate_id]
        is_two = gate_name in TWO_QUBIT_GATES
        qubits = vocab.decode_placement(int(placement[slot_index]), is_two)
        layer = max((last_layer[q] for q in qubits), default=-1) + 1
        for qubit in qubits:
            last_layer[qubit] = layer
        slots.append(
            {
                "slot": slot_index,
                "gate_type": gate_name,
                "qubits": qubits,
                "theta": float(theta[slot_index]) if gate_name in ROTATION_GATES else 0.0,
                "arity": len(qubits),
                "layer_index": layer,
            }
        )
    return slots


def state_to_graph(
    state: CircuitState,
    vocab: CircuitVocabulary,
    metadata: Mapping[str, Any] | None = None,
) -> nx.MultiDiGraph:
    """Deterministically derive every graph field from M, C, theta and P."""
    graph = nx.MultiDiGraph()
    for qubit in range(vocab.max_qubits):
        graph.add_node(f"q{qubit}", node_type="qubit", qubit_index=qubit)
    previous_gate: list[str | None] = [None] * vocab.max_qubits
    slots = derive_slots(state, vocab)
    for gate_index, slot in enumerate(slots):
        node = f"g{gate_index}"
        params = [slot["theta"]] if slot["gate_type"] in ROTATION_GATES else None
        graph.add_node(
            node,
            node_type="gate",
            gate_id=gate_index,
            source_slot=slot["slot"],
            gate_type=slot["gate_type"],
            qubits=slot["qubits"],
            params=params,
            layer_index=slot["layer_index"],
            block_index=0,
        )
        for qubit in slot["qubits"]:
            graph.add_edge(node, f"q{qubit}", edge_type="acts_on", qubit=qubit)
            if previous_gate[qubit] is not None:
                graph.add_edge(
                    previous_gate[qubit],
                    node,
                    edge_type="next_on_wire",
                    qubit=qubit,
                )
            previous_gate[qubit] = node
    meta = dict(metadata or {})
    single_count = sum(slot["arity"] == 1 for slot in slots)
    two_count = len(slots) - single_count
    meta.update(
        {
            "num_qubits": vocab.max_qubits,
            "num_gates": len(slots),
            "num_single_qubit_gates": single_count,
            "num_two_qubit_gates": two_count,
            "depth": max((slot["layer_index"] for slot in slots), default=-1) + 1,
            "diffused_variables": ["Mi", "Ci", "cos(thetai)", "sin(thetai)", "Pi"],
            "theta_representation": "circular_cos_sin_v1",
            "derived_variables": [
                "arity",
                "layer_index",
                "acts_on",
                "next_on_wire",
                "gate_counts",
                "depth",
            ],
        }
    )
    graph.graph["metadata"] = meta
    return graph


def repair_state(state: CircuitState, vocab: CircuitVocabulary) -> CircuitState:
    repaired = state.clone()
    repaired.active = (repaired.active > 0).long()
    repaired.gate = repaired.gate.long().remainder(vocab.gate_count)
    repaired.placement = repaired.placement.long().remainder(vocab.placement_count)
    repaired.theta = normalize_circular(repaired.theta)
    legal = vocab.legal_placement_mask(repaired.gate)
    current_legal = legal.gather(-1, repaired.placement.unsqueeze(-1)).squeeze(-1)
    fallback = legal.float().argmax(dim=-1)
    repaired.placement = torch.where(current_legal, repaired.placement, fallback)
    rotation_ids = torch.zeros_like(repaired.gate, dtype=torch.bool)
    for gate_name in ROTATION_GATES:
        rotation_ids |= repaired.gate == vocab.gate_types.index(gate_name)
    repaired.theta = torch.where(
        (repaired.active.bool() & rotation_ids).unsqueeze(-1),
        repaired.theta,
        torch.zeros_like(repaired.theta),
    )
    return repaired


def save_graph_pickle(graph: nx.Graph, path: str | Path) -> None:
    import pickle

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(graph, handle)


def plot_circuit_graph(graph: nx.Graph, path: str | Path, title: str) -> None:
    metadata = graph_metadata(graph)
    num_qubits = int(metadata.get("num_qubits", 1))
    gate_nodes = [
        (node, attrs)
        for node, attrs in graph.nodes(data=True)
        if attrs.get("node_type") == "gate"
    ]
    width = min(36.0, max(10.0, 0.28 * len(gate_nodes) + 4.0))
    height = max(4.0, 0.75 * num_qubits + 2.0)
    fig, ax = plt.subplots(figsize=(width, height))
    for qubit in range(num_qubits):
        y = num_qubits - 1 - qubit
        ax.hlines(y, -0.5, max(1, len(gate_nodes)), color="#cbd5e1", linewidth=1.2)
        ax.text(-0.7, y, f"q{qubit}", va="center", ha="right", fontsize=9)
    colors = {
        "H": "#0ea5e9",
        "RX": "#8b5cf6",
        "RY": "#a855f7",
        "RZ": "#d946ef",
        "CZ": "#f97316",
        "CNOT": "#ef4444",
    }
    for index, (_, attrs) in enumerate(gate_nodes):
        qubits = tuple(attrs.get("qubits", (0,)))
        ys = [num_qubits - 1 - int(q) for q in qubits]
        x = index
        if len(ys) == 2:
            ax.vlines(x, min(ys), max(ys), color="#475569", linewidth=1.5)
        gate = str(attrs.get("gate_type", "?"))
        for y in ys:
            ax.scatter(x, y, s=240, color=colors.get(gate, "#64748b"), zorder=3)
        label = gate
        params = attrs.get("params")
        if params:
            label += f"\n{float(params[0]):.2f}"
        ax.text(x, float(np.mean(ys)), label, ha="center", va="center", fontsize=6.5, color="white", zorder=4)
    ax.set_title(title)
    ax.set_xlim(-1.0, max(1, len(gate_nodes)))
    ax.set_ylim(-1, num_qubits)
    ax.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

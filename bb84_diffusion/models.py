from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .simulator import CHANNEL_TYPES, PARAM_DIM, params_to_unitary


CONDITION_DIM = 2 + len(CHANNEL_TYPES) + 1


def timestep_embedding(timesteps: torch.Tensor, dimension: int) -> torch.Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(1, half - 1)
    )
    arguments = timesteps.float().unsqueeze(-1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(arguments), torch.cos(arguments)], dim=-1)
    return F.pad(embedding, (0, dimension - embedding.size(-1)))


def attack_condition(
    qber: torch.Tensor,
    eve_information: torch.Tensor,
    channel_ids: torch.Tensor,
    channel_strengths: torch.Tensor,
) -> torch.Tensor:
    channels = F.one_hot(channel_ids.long(), num_classes=len(CHANNEL_TYPES)).float()
    return torch.cat(
        [qber.unsqueeze(-1), eve_information.unsqueeze(-1), channels, channel_strengths.unsqueeze(-1)],
        dim=-1,
    )


class BB84UDenoiser(nn.Module):
    """Transformer score network over the coordinates of U; no other value is diffused.

    ``param_dim`` selects the attack group: 15 -> SU(4) (one probe, default),
    63 -> SU(8) (two probes), and so on. One token per coordinate, so the same
    architecture scales to the larger probe register.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        param_dim: int = PARAM_DIM,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.param_dim = param_dim
        self.input_projection = nn.Linear(1, hidden_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, param_dim, hidden_dim) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(CONDITION_DIM, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        noisy_u: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        condition_hidden = self.condition_mlp(condition)
        if force_unconditional:
            condition_hidden = torch.zeros_like(condition_hidden)
        hidden = (
            self.input_projection(noisy_u.unsqueeze(-1))
            + self.position_embedding
            + self.time_mlp(timestep_embedding(timesteps, self.hidden_dim)).unsqueeze(1)
            + condition_hidden.unsqueeze(1)
        )
        return self.output(self.norm(self.transformer(hidden))).squeeze(-1)


class EdgeGraphConv(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        source, destination = edge_index
        messages = self.message(torch.cat([nodes[:, source], edges], dim=-1))
        aggregate = torch.zeros_like(nodes)
        scatter_index = destination.view(1, -1, 1).expand(nodes.size(0), -1, nodes.size(-1))
        aggregate.scatter_add_(1, scatter_index, messages)
        aggregate = aggregate / nodes.size(1)
        return self.norm(nodes + self.update(torch.cat([nodes, aggregate], dim=-1)))


class BB84AttackGNN(nn.Module):
    """Edge-aware GNN over the ``dim`` x ``dim`` unitary graph.

    Computational basis states are nodes (``dim`` = 4 for SU(4)/one probe, 8 for
    SU(8)/two probes). Every complex U[target, source] becomes a directed edge
    feature, so all information about U is visible to the predictor while the
    topology stays fixed.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        layers: int = 4,
        dropout: float = 0.1,
        dim: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers_count = layers
        self.dropout = dropout
        self.dim = dim
        self.node_in = nn.Linear(dim, hidden_dim)
        self.convs = nn.ModuleList(
            [EdgeGraphConv(hidden_dim, 4, dropout) for _ in range(layers)]
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(len(CHANNEL_TYPES) + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 2),
        )
        sources, destinations = [], []
        for source in range(dim):
            for destination in range(dim):
                sources.append(source)
                destinations.append(destination)
        self.register_buffer(
            "edge_index", torch.tensor([sources, destinations], dtype=torch.long)
        )
        self.register_buffer("node_identity", torch.eye(dim))

    def forward(
        self,
        u_params: torch.Tensor,
        channel_ids: torch.Tensor,
        channel_strengths: torch.Tensor,
    ) -> torch.Tensor:
        if u_params.dim() == 1:
            u_params = u_params.unsqueeze(0)
            channel_ids = channel_ids.reshape(1)
            channel_strengths = channel_strengths.reshape(1)
        unitary = params_to_unitary(u_params)
        source, destination = self.edge_index
        values = unitary[:, destination, source]
        edges = torch.stack(
            [
                values.real,
                values.imag,
                values.abs(),
                torch.atan2(values.imag, values.real) / math.pi,
            ],
            dim=-1,
        )
        nodes = self.node_in(self.node_identity).unsqueeze(0).expand(u_params.size(0), -1, -1)
        for convolution in self.convs:
            nodes = convolution(nodes, self.edge_index, edges)
        pooled = nodes.mean(dim=1)
        global_features = torch.cat(
            [
                F.one_hot(channel_ids.long(), num_classes=len(CHANNEL_TYPES)).float(),
                channel_strengths.unsqueeze(-1),
                u_params.square().mean(dim=-1, keepdim=True).sqrt(),
            ],
            dim=-1,
        )
        predictions = self.head(torch.cat([pooled, self.global_mlp(global_features)], dim=-1))
        return torch.sigmoid(predictions)


@dataclass
class PredictorOutput:
    qber: torch.Tensor
    eve_information: torch.Tensor


class FrozenBB84Predictor:
    def __init__(self, checkpoint: str, device: torch.device | str) -> None:
        self.device = torch.device(device)
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        config = payload["model_config"]
        self.model = BB84AttackGNN(**config).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def predict(
        self,
        u_params: torch.Tensor,
        channel_ids: torch.Tensor,
        channel_strengths: torch.Tensor,
    ) -> PredictorOutput:
        prediction = self.model(u_params, channel_ids, channel_strengths)
        return PredictorOutput(prediction[..., 0], prediction[..., 1])

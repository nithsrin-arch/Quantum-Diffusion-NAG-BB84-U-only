from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .representation import CircuitState, CircuitVocabulary


def timestep_embedding(timesteps: torch.Tensor, dimension: int) -> torch.Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(1, half - 1)
    )
    arguments = timesteps.float().unsqueeze(-1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(arguments), torch.cos(arguments)], dim=-1)
    if dimension % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


@dataclass
class DenoiserOutput:
    active_logits: torch.Tensor
    gate_logits: torch.Tensor
    placement_logits: torch.Tensor
    theta_noise: torch.Tensor

    def cfg(self, unconditional: "DenoiserOutput", scale: float) -> "DenoiserOutput":
        def combine(cond: torch.Tensor, uncond: torch.Tensor) -> torch.Tensor:
            return uncond + scale * (cond - uncond)

        return DenoiserOutput(
            combine(self.active_logits, unconditional.active_logits),
            combine(self.gate_logits, unconditional.gate_logits),
            combine(self.placement_logits, unconditional.placement_logits),
            combine(self.theta_noise, unconditional.theta_noise),
        )


class QuantumCircuitDenoiser(nn.Module):
    def __init__(
        self,
        vocab: CircuitVocabulary,
        max_slots: int,
        hidden_dim: int = 128,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        prompt_embedding_dim: int = 512,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.max_slots = max_slots
        self.hidden_dim = hidden_dim
        self.active_embedding = nn.Embedding(3, hidden_dim)
        self.gate_embedding = nn.Embedding(vocab.gate_count + 1, hidden_dim)
        self.placement_embedding = nn.Embedding(vocab.placement_count + 1, hidden_dim)
        self.theta_projection = nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU())
        self.position_embedding = nn.Parameter(torch.randn(1, max_slots, hidden_dim) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        # OpenCLIP stays frozen and external to the checkpoint; this small
        # adapter is the prompt-conditioning component trained with the denoiser.
        self.prompt_projection = nn.Sequential(
            nn.LayerNorm(prompt_embedding_dim),
            nn.Linear(prompt_embedding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.active_head = nn.Linear(hidden_dim, 2)
        self.gate_head = nn.Linear(hidden_dim, vocab.gate_count)
        self.placement_head = nn.Linear(hidden_dim, vocab.placement_count)
        self.theta_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        noisy: CircuitState,
        timesteps: torch.Tensor,
        prompt_embeddings: torch.Tensor,
        force_unconditional: bool = False,
    ) -> DenoiserOutput:
        time_condition = self.time_mlp(timestep_embedding(timesteps, self.hidden_dim))
        prompt_condition = self.prompt_projection(prompt_embeddings)
        if force_unconditional:
            prompt_condition = torch.zeros_like(prompt_condition)
        hidden = (
            self.active_embedding(noisy.active)
            + self.gate_embedding(noisy.gate)
            + self.placement_embedding(noisy.placement)
            + self.theta_projection(noisy.theta)
            + self.position_embedding[:, : noisy.active.size(1)]
            + time_condition.unsqueeze(1)
            + prompt_condition.unsqueeze(1)
        )
        hidden = self.norm(self.transformer(hidden))
        return DenoiserOutput(
            self.active_head(hidden),
            self.gate_head(hidden),
            self.placement_head(hidden),
            self.theta_head(hidden),
        )

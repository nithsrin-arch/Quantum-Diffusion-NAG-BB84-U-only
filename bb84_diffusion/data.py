from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .models import attack_condition


class BB84AttackDataset(Dataset):
    def __init__(self, path: str | Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        required = {
            "u_params",
            "qber",
            "eve_information",
            "channel_ids",
            "channel_strengths",
        }
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"dataset is missing fields: {sorted(missing)}")
        self.payload = payload

    def __len__(self) -> int:
        return self.payload["u_params"].size(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {key: value[index] for key, value in self.payload.items()}


def batch_condition(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return attack_condition(
        batch["qber"],
        batch["eve_information"],
        batch["channel_ids"],
        batch["channel_strengths"],
    )

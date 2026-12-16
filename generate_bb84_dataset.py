from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bb84_diffusion.simulator import (
    CHANNEL_TYPES,
    batch_bb84_metrics,
    param_dim_for_probes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate labeled attacks for the BB84 GNN and U-only diffusion."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("bb84_data"))
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument(
        "--probes",
        type=int,
        default=1,
        help="Number of Eve probe qubits: 1 -> SU(4) (default), 2 -> SU(8), 3 -> SU(16), ...",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--parameter-scale-min", type=float, default=0.0)
    parser.add_argument("--parameter-scale-max", type=float, default=1.5)
    parser.add_argument("--max-channel-noise", type=float, default=0.08)
    parser.add_argument(
        "--channel-types",
        default="none,depolarizing,bit_flip,phase_flip",
        help="Comma-separated subset of: " + ", ".join(CHANNEL_TYPES),
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples < 10:
        raise ValueError("--samples must be at least 10")
    if args.probes < 1:
        raise ValueError("--probes must be at least 1")
    if args.parameter_scale_min < 0 or args.parameter_scale_max <= args.parameter_scale_min:
        raise ValueError("parameter scales must satisfy 0 <= min < max")
    if not 0 <= args.max_channel_noise <= 1:
        raise ValueError("--max-channel-noise must be between 0 and 1")
    if args.train_ratio <= 0 or args.validation_ratio <= 0:
        raise ValueError("split ratios must be positive")
    if args.train_ratio + args.validation_ratio >= 1:
        raise ValueError("train + validation ratios must be less than 1")

    selected_channels = [value.strip() for value in args.channel_types.split(",") if value.strip()]
    unknown = set(selected_channels).difference(CHANNEL_TYPES)
    if unknown:
        raise ValueError(f"unknown channel types: {sorted(unknown)}")
    if not selected_channels:
        raise ValueError("at least one channel type is required")

    param_dim = param_dim_for_probes(args.probes)
    generator = torch.Generator().manual_seed(args.seed)
    directions = torch.randn((args.samples, param_dim), generator=generator)
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = torch.empty(args.samples).uniform_(
        args.parameter_scale_min, args.parameter_scale_max, generator=generator
    )
    u_params = directions * scales.unsqueeze(-1)
    # Anchor examples make the no-attack limit explicit in every generated corpus.
    u_params[0] = 0.0

    selected_ids = torch.tensor([CHANNEL_TYPES.index(value) for value in selected_channels])
    channel_ids = selected_ids[
        torch.randint(len(selected_ids), (args.samples,), generator=generator)
    ]
    channel_strengths = torch.rand(args.samples, generator=generator) * args.max_channel_noise
    channel_strengths[channel_ids == CHANNEL_TYPES.index("none")] = 0.0

    device = torch.device(args.device)
    qber_chunks, information_chunks, helstrom_chunks = [], [], []
    for start in range(0, args.samples, args.batch_size):
        stop = min(args.samples, start + args.batch_size)
        qber, information, helstrom = batch_bb84_metrics(
            u_params[start:stop].to(device),
            channel_ids[start:stop].to(device),
            channel_strengths[start:stop].to(device),
        )
        qber_chunks.append(qber.cpu())
        information_chunks.append(information.cpu())
        helstrom_chunks.append(helstrom.cpu())
    payload = {
        "u_params": u_params.float(),
        "qber": torch.cat(qber_chunks).float(),
        "eve_information": torch.cat(information_chunks).float(),
        "eve_helstrom": torch.cat(helstrom_chunks).float(),
        "channel_ids": channel_ids.long(),
        "channel_strengths": channel_strengths.float(),
    }

    permutation = torch.randperm(args.samples, generator=generator)
    train_end = int(args.samples * args.train_ratio)
    validation_end = train_end + int(args.samples * args.validation_ratio)
    splits = {
        "train": permutation[:train_end],
        "validation": permutation[train_end:validation_end],
        "test": permutation[validation_end:],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, indices in splits.items():
        torch.save(
            {key: value[indices] for key, value in payload.items()},
            args.out_dir / f"{name}.pt",
        )
    print(
        f"Saved {args.samples} labeled attacks ({args.probes} probe(s), "
        f"SU({2 ** (1 + args.probes)}), {param_dim} coordinates) to {args.out_dir}"
    )
    print(
        f"QBER range: {payload['qber'].min():.6f} .. {payload['qber'].max():.6f}; "
        f"Holevo chi range: {payload['eve_information'].min():.6f} .. "
        f"{payload['eve_information'].max():.6f}; "
        f"Helstrom F_AE range: {payload['eve_helstrom'].min():.6f} .. "
        f"{payload['eve_helstrom'].max():.6f}"
    )


if __name__ == "__main__":
    main()

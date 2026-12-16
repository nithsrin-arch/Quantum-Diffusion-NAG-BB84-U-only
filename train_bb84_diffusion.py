from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from bb84_diffusion.data import BB84AttackDataset, batch_condition
from bb84_diffusion.diffusion import BETA_SCHEDULES, NOISE_TYPES, UOnlyDiffusion
from bb84_diffusion.models import BB84UDenoiser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train diffusion on U only for BB84 attacks.")
    parser.add_argument("--data-dir", type=Path, default=Path("bb84_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/bb84_diffusion"))
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.02)
    parser.add_argument("--beta-schedule", choices=BETA_SCHEDULES, default="cosine")
    parser.add_argument("--noise-type", choices=NOISE_TYPES, default="gaussian")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def evaluate(
    model: BB84UDenoiser,
    diffusion: UOnlyDiffusion,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            clean = batch["u_params"].to(device)
            condition = batch_condition(batch).to(device)
            loss = diffusion.loss(model, clean, condition, condition_dropout=0.0)
            total += float(loss) * clean.size(0)
            count += clean.size(0)
    return total / count


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_dataset = BB84AttackDataset(args.data_dir / "train.pt")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        BB84AttackDataset(args.data_dir / "validation.pt"),
        batch_size=args.batch_size,
    )
    # Infer the attack group from the data so SU(4)/SU(8)/... all train unchanged.
    param_dim = int(train_dataset.payload["u_params"].shape[-1])
    model_config = {
        "hidden_dim": args.hidden_dim,
        "layers": args.layers,
        "heads": args.heads,
        "dropout": args.dropout,
        "param_dim": param_dim,
    }
    diffusion_config = {
        "timesteps": args.timesteps,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
        "beta_schedule": args.beta_schedule,
        "noise_type": args.noise_type,
    }
    model = BB84UDenoiser(**model_config).to(device)
    diffusion = UOnlyDiffusion(**diffusion_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_validation = float("inf")
    with (args.out_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "validation_loss"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            count = 0
            for batch in train_loader:
                clean = batch["u_params"].to(device)
                condition = batch_condition(batch).to(device)
                loss = diffusion.loss(
                    model, clean, condition, condition_dropout=args.condition_dropout
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach()) * clean.size(0)
                count += clean.size(0)
            train_loss = total / count
            validation_loss = evaluate(model, diffusion, validation_loader, device)
            writer.writerow([epoch, train_loss, validation_loss])
            handle.flush()
            print(
                f"epoch={epoch:04d} train={train_loss:.6f} "
                f"validation={validation_loss:.6f}"
            )
            if validation_loss < best_validation:
                best_validation = validation_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": model_config,
                        "diffusion_config": diffusion_config,
                        "best_validation_loss": best_validation,
                    },
                    args.out_dir / "best_bb84_diffusion.pt",
                )


if __name__ == "__main__":
    main()

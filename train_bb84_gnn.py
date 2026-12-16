from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from bb84_diffusion.data import BB84AttackDataset
from bb84_diffusion.models import BB84AttackGNN
from bb84_diffusion.simulator import unitary_dim_from_param_dim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the BB84 QBER/information GNN.")
    parser.add_argument("--data-dir", type=Path, default=Path("bb84_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/bb84_gnn"))
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--qber-loss-weight", type=float, default=1.0)
    parser.add_argument("--information-loss-weight", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def run_epoch(
    model: BB84AttackGNN,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    qber_weight: float,
    information_weight: float,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = total_qber_mae = total_information_mae = 0.0
    examples = 0
    for batch in loader:
        params = batch["u_params"].to(device)
        channel_ids = batch["channel_ids"].to(device)
        strengths = batch["channel_strengths"].to(device)
        target = torch.stack(
            [batch["qber"], batch["eve_information"]], dim=-1
        ).to(device)
        prediction = model(params, channel_ids, strengths)
        qber_loss = nn.functional.mse_loss(prediction[:, 0], target[:, 0])
        information_loss = nn.functional.mse_loss(prediction[:, 1], target[:, 1])
        loss = qber_weight * qber_loss + information_weight * information_loss
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        batch_size = params.size(0)
        examples += batch_size
        total_loss += float(loss.detach()) * batch_size
        total_qber_mae += float((prediction[:, 0] - target[:, 0]).abs().sum().detach())
        total_information_mae += float(
            (prediction[:, 1] - target[:, 1]).abs().sum().detach()
        )
    return (
        total_loss / examples,
        total_qber_mae / examples,
        total_information_mae / examples,
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_data = BB84AttackDataset(args.data_dir / "train.pt")
    validation_data = BB84AttackDataset(args.data_dir / "validation.pt")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size)

    # Infer the unitary dimension from the data so SU(4)/SU(8)/... all train unchanged.
    param_dim = int(train_data.payload["u_params"].shape[-1])
    model_config = {
        "hidden_dim": args.hidden_dim,
        "layers": args.layers,
        "dropout": args.dropout,
        "dim": unitary_dim_from_param_dim(param_dim),
    }
    model = BB84AttackGNN(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.out_dir / "history.csv"
    best_loss = float("inf")
    stale_epochs = 0
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "validation_loss",
                "validation_qber_mae",
                "validation_information_mae",
            ]
        )
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(
                model,
                train_loader,
                device,
                optimizer,
                args.qber_loss_weight,
                args.information_loss_weight,
            )
            with torch.no_grad():
                validation_metrics = run_epoch(
                    model,
                    validation_loader,
                    device,
                    None,
                    args.qber_loss_weight,
                    args.information_loss_weight,
                )
            writer.writerow(
                [epoch, train_metrics[0], validation_metrics[0], validation_metrics[1], validation_metrics[2]]
            )
            handle.flush()
            print(
                f"epoch={epoch:04d} train={train_metrics[0]:.6f} "
                f"validation={validation_metrics[0]:.6f} "
                f"qber_mae={validation_metrics[1]:.6f} "
                f"info_mae={validation_metrics[2]:.6f}"
            )
            if validation_metrics[0] < best_loss:
                best_loss = validation_metrics[0]
                stale_epochs = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": model_config,
                        "best_validation_loss": best_loss,
                    },
                    args.out_dir / "best_bb84_gnn.pt",
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"Early stopping after {args.patience} stale epochs")
                    break


if __name__ == "__main__":
    main()

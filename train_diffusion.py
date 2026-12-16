from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from quantum_diffusion.data import QuantumCircuitDataset, make_collate
from quantum_diffusion.diffusion import HybridCircuitDiffusion
from quantum_diffusion.models import QuantumCircuitDenoiser
from quantum_diffusion.prompting import OpenCLIPTextEncoder
from quantum_diffusion.representation import (
    CircuitVocabulary,
    plot_circuit_graph,
    state_to_graph,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DiffusionNAG adapted to the four independent quantum-circuit variables."
    )
    parser.add_argument("--train-data", required=True, help="Graph pickle file or directory.")
    parser.add_argument(
        "--hamiltonians",
        help="Optional JSON mapping graph filenames/architectures/families to Hamiltonian terms.",
    )
    parser.add_argument("--require-hamiltonian", action="store_true")
    parser.add_argument("--out-dir", default="runs/quantum_diffusion")
    parser.add_argument("--max-qubits", type=int, default=8)
    parser.add_argument("--max-slots", type=int, default=200)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--categorical-beta-start", type=float, default=1e-3)
    parser.add_argument("--categorical-beta-end", type=float, default=0.10)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--openclip-model", default="ViT-B-32")
    parser.add_argument("--openclip-pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--visualize-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def save_checkpoint(
    path: Path,
    model: QuantumCircuitDenoiser,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_validation: float,
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_validation": best_validation,
            "config": vars(args),
            "format": "quantum-diffusion-nag-v3-openclip-prompt",
            "diffused_variables": ["Mi", "Ci", "cos(thetai)", "sin(thetai)", "Pi"],
            "theta_representation": "circular_cos_sin_v1",
            "conditioning": "openclip_text_v1",
        },
        path,
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_graphs").mkdir(exist_ok=True)
    vocab = CircuitVocabulary(args.max_qubits)
    dataset = QuantumCircuitDataset(
        args.train_data,
        vocab,
        args.max_slots,
        hamiltonian_sidecar=args.hamiltonians,
        require_hamiltonian=args.require_hamiltonian,
        limit=args.limit,
    )
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    validation_count = max(1, int(round(len(indices) * args.validation_ratio)))
    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:] or validation_indices
    collate = make_collate(vocab)
    training_loader = DataLoader(
        Subset(dataset, training_indices),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    device = torch.device(args.device)
    text_encoder = OpenCLIPTextEncoder(
        args.openclip_model, args.openclip_pretrained, device
    )
    model = QuantumCircuitDenoiser(
        vocab,
        args.max_slots,
        args.hidden_dim,
        args.layers,
        args.heads,
        args.dropout,
        text_encoder.output_dim,
    ).to(device)
    diffusion = HybridCircuitDiffusion(
        vocab,
        args.timesteps,
        categorical_beta_start=args.categorical_beta_start,
        categorical_beta_end=args.categorical_beta_end,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_validation = float("inf")
    history: list[dict[str, float | int]] = []
    first_example = dataset[training_indices[0]]
    clean_graph = state_to_graph(first_example.state, vocab, first_example.metadata)
    plot_circuit_graph(
        clean_graph,
        output / "training_graphs" / "initial_clean_graph.png",
        "Training example: initial clean graph",
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = []
        last_visual = None
        for batch in training_loader:
            batch = batch.to(device)
            prompt_embeddings = text_encoder.encode(batch.prompts)
            optimizer.zero_grad(set_to_none=True)
            loss, noisy, denoised, sampled_times = diffusion.loss(
                model,
                batch.state,
                prompt_embeddings,
                args.condition_dropout,
            )
            loss.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals.append(loss.scalars())
            last_visual = (batch, noisy, denoised, sampled_times)
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for batch in validation_loader:
                batch = batch.to(device)
                prompt_embeddings = text_encoder.encode(batch.prompts)
                loss, _, _, _ = diffusion.loss(
                    model,
                    batch.state,
                    prompt_embeddings,
                    condition_dropout=0.0,
                )
                validation_losses.append(float(loss.total.cpu()))
        row = {
            "epoch": epoch,
            **{
                f"train_{name}": float(np.mean([entry[name] for entry in totals]))
                for name in totals[0]
            },
            "validation_total": float(np.mean(validation_losses)),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d} | train {row['train_total']:.5f} | "
            f"validation {row['validation_total']:.5f}"
        )
        if row["validation_total"] < best_validation:
            best_validation = float(row["validation_total"])
            save_checkpoint(
                output / "best_diffusion.pt",
                model,
                optimizer,
                epoch,
                best_validation,
                args,
            )
        if epoch % args.checkpoint_every == 0:
            save_checkpoint(
                output / f"checkpoint_epoch_{epoch:04d}.pt",
                model,
                optimizer,
                epoch,
                best_validation,
                args,
            )
        if last_visual and (
            epoch == 1 or epoch == args.epochs or epoch % args.visualize_every == 0
        ):
            batch, noisy, denoised, sampled_times = last_visual
            reconstructed = diffusion.reconstruct(noisy, denoised, sampled_times)
            graph = state_to_graph(
                type(reconstructed)(
                    reconstructed.active[0],
                    reconstructed.gate[0],
                    reconstructed.theta[0],
                    reconstructed.placement[0],
                ),
                vocab,
                batch.metadata[0],
            )
            plot_circuit_graph(
                graph,
                output / "training_graphs" / f"final_reconstruction_epoch_{epoch:04d}.png",
                f"Training denoised graph after epoch {epoch}",
            )
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (output / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"Best checkpoint: {output / 'best_diffusion.pt'}")
    print(f"Initial/final training graphs: {output / 'training_graphs'}")


if __name__ == "__main__":
    main()

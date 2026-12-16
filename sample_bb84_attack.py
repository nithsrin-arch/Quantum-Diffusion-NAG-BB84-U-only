from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from bb84_diffusion.diffusion import UOnlyDiffusion
from bb84_diffusion.models import (
    BB84UDenoiser,
    FrozenBB84Predictor,
    attack_condition,
)
from bb84_diffusion.simulator import CHANNEL_TYPES, bb84_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and exactly evaluate predictor-guided BB84 attacks."
    )
    parser.add_argument("--diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--gnn-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/bb84_samples"))
    parser.add_argument("--num-candidates", type=int, default=32)
    parser.add_argument("--target-qber", type=float, default=0.08)
    parser.add_argument("--target-eve-information", type=float, default=0.7)
    parser.add_argument("--max-qber", type=float, default=0.11)
    parser.add_argument("--qber-penalty", type=float, default=20.0)
    parser.add_argument("--channel-type", choices=CHANNEL_TYPES, default="depolarizing")
    parser.add_argument("--channel-strength", type=float, default=0.02)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--predictor-guidance-scale", type=float, default=0.03)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _binary_entropy(q: float) -> float:
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)


def helstrom_envelope(qber: float) -> float:
    """Best individual-attack F_AE reachable at a given QBER (one probe suffices)."""
    q = min(max(qber, 0.0), 1.0)
    return 0.5 + math.sqrt(q * (1.0 - q))


def holevo_envelope(qber: float) -> float:
    """Collective-attack Holevo ceiling h(Q); one probe cannot saturate it."""
    return _binary_entropy(min(max(qber, 0.0), 1.0))


def complex_matrix_payload(matrix: torch.Tensor) -> list[list[dict[str, float]]]:
    return [
        [
            {"real": float(value.real), "imag": float(value.imag)}
            for value in row
        ]
        for row in matrix.detach().cpu()
    ]


def main() -> None:
    args = parse_args()
    if args.num_candidates < 1:
        raise ValueError("--num-candidates must be positive")
    if not 0 <= args.channel_strength <= 1:
        raise ValueError("--channel-strength must be between 0 and 1")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    payload = torch.load(args.diffusion_checkpoint, map_location=device, weights_only=False)
    model = BB84UDenoiser(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    diffusion = UOnlyDiffusion(**payload["diffusion_config"]).to(device)
    predictor = FrozenBB84Predictor(str(args.gnn_checkpoint), device)

    count = args.num_candidates
    qber_condition = torch.full((count,), args.target_qber, device=device)
    information_condition = torch.full(
        (count,), args.target_eve_information, device=device
    )
    channel_ids = torch.full(
        (count,), CHANNEL_TYPES.index(args.channel_type), dtype=torch.long, device=device
    )
    channel_strengths = torch.full((count,), args.channel_strength, device=device)
    condition = attack_condition(
        qber_condition, information_condition, channel_ids, channel_strengths
    )
    candidates, trace = diffusion.sample(
        model,
        condition,
        channel_ids,
        channel_strengths,
        predictor=predictor,
        cfg_scale=args.cfg_scale,
        predictor_guidance_scale=args.predictor_guidance_scale,
        max_qber=args.max_qber,
        qber_penalty=args.qber_penalty,
        deterministic=args.deterministic,
    )
    exact = bb84_metrics(candidates, args.channel_type, channel_strengths)
    with torch.no_grad():
        predicted = predictor.predict(candidates, channel_ids, channel_strengths)
    exact_score = exact["eve_information"] - args.qber_penalty * torch.relu(
        exact["qber"] - args.max_qber
    ).square()
    selected = int(exact_score.argmax().item())
    selected_qber = float(exact["qber"][selected].detach().cpu())
    selected_holevo = float(exact["eve_information"][selected].detach().cpu())
    selected_helstrom = float(exact["eve_helstrom"][selected].detach().cpu())
    unitary_dim = exact["unitary"].shape[-1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model_scope": "Only U is diffused; BB84 states, probe |0>, bases, and channel are fixed.",
        "attack_group": f"SU({unitary_dim})",
        "probe_qubits": int(round(math.log2(unitary_dim))) - 1,
        "channel": {"type": args.channel_type, "strength": args.channel_strength},
        "constraints": {"max_qber": args.max_qber, "qber_penalty": args.qber_penalty},
        "figures_of_merit": {
            "note": (
                "Helstrom F_AE is the individual-attack headline (their Table S2); "
                "Holevo chi is the collective bound. Both are reported against the "
                "closed-form envelope at the realized QBER. One probe can saturate "
                "the Helstrom envelope but not the Holevo h(Q) ceiling."
            ),
            "helstrom_envelope_at_qber": helstrom_envelope(selected_qber),
            "holevo_envelope_at_qber": holevo_envelope(selected_qber),
        },
        "selected_candidate": selected,
        "u_parameters": candidates[selected].detach().cpu().tolist(),
        "unitary": complex_matrix_payload(exact["unitary"][selected]),
        "exact_qber": selected_qber,
        "exact_eve_information": selected_holevo,
        "exact_eve_helstrom": selected_helstrom,
        "gnn_predicted_qber": float(predicted.qber[selected].detach().cpu()),
        "gnn_predicted_eve_information": float(
            predicted.eve_information[selected].detach().cpu()
        ),
        "all_candidates": [
            {
                "index": index,
                "exact_qber": float(exact["qber"][index].detach().cpu()),
                "exact_eve_information": float(
                    exact["eve_information"][index].detach().cpu()
                ),
                "exact_eve_helstrom": float(
                    exact["eve_helstrom"][index].detach().cpu()
                ),
                "score": float(exact_score[index].detach().cpu()),
            }
            for index in range(count)
        ],
        "guidance_trace": [vars(item) for item in trace],
        "diffusion_config": payload["diffusion_config"],
    }
    (args.out_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    torch.save(candidates[selected].detach().cpu(), args.out_dir / "selected_u_params.pt")
    print(json.dumps({key: result[key] for key in (
        "selected_candidate", "exact_qber", "exact_eve_information",
        "exact_eve_helstrom", "gnn_predicted_qber", "gnn_predicted_eve_information"
    )}, indent=2))
    print(f"Saved result to {args.out_dir / 'result.json'}")


if __name__ == "__main__":
    main()

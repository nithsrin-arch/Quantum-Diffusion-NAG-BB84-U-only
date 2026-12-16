from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence  # changes mentioned in onenote

import torch

from quantum_diffusion.diffusion import HybridCircuitDiffusion
from quantum_diffusion.models import QuantumCircuitDenoiser
from quantum_diffusion.prompting import OpenCLIPTextEncoder, PromptSpec
from quantum_diffusion.predictor import FrozenEnergyPredictor
from quantum_diffusion.representation import (
    TWO_QUBIT_GATES,
    CircuitState,
    CircuitVocabulary,
    derive_slots,
    plot_circuit_graph,
    save_graph_pickle,
    state_to_graph,
    
)
from quantum_diffusion.simulator import (
    circuit_energy,
    exact_ground_energy,
    optimize_rotation_angles,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate predictor-guided quantum circuits and report true energy error."
    )
    parser.add_argument("--diffusion-checkpoint", required=True)
    parser.add_argument(
        "--prompt",
        help="Your own natural-language OpenCLIP instruction.",
    )
    parser.add_argument(
        "--prompt-file",
        help="Optional structured prompt JSON. If omitted, missing prompt values are requested interactively.",
    )
    parser.add_argument(
        "--hamiltonian-equation",
        help="Hamiltonian text such as '-1.05 II + 0.39 ZI - 0.18 XX'.",
    )
    parser.add_argument(
        "--num-qubits",
        type=int,
        help="Hamiltonian qubit count. If omitted it is inferred from the Pauli strings.",
    )
    parser.add_argument(
        "--predictor-checkpoint",
        default=str(PROJECT_ROOT / "assets" / "quantum_gnn_best_model.pt"),
    )
    parser.add_argument("--required-energy", type=float)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--slot-budgets", help=("Comma-separated maximum active-slot budgets"),) # changes mentioned in onenote.
    parser.add_argument("--max-active-slots", type=int,help="Use the same maximum active-slot budget for every candidate.",) # changes mentioned in onenote.
    parser.add_argument("--energy-tolerance", type=float,default=0.05,help=("Select the smallest circuit whose energy is no more than this" "amount above the best generated energy."),) # changes mentioned in onenote 
    parser.add_argument(
        "--predictor-guidance-scale",
        type=float,
        help="Direct prompt value, or an override for --prompt-file.",
    )
    parser.add_argument("--gate-error-file",type=str,default=None)
    parser.add_argument(
        "--gate-error-guidance-scale",
        type=float,
        help="Direct prompt value, or an override for --prompt-file.",
    )
    parser.add_argument("--show-all-candidates",action="store_true",help=("Display every generated candidate and its energy." "If omitted, only the selected candidate is displayed."),) 
    parser.add_argument(
        "--cfg-scale",
        type=float,
        help="Direct prompt value, or an override for --prompt-file.",
    )
    parser.add_argument("--angle-opt-steps", type=int, default=0)
    parser.add_argument("--angle-learning-rate", type=float, default=0.05)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="runs/generated_circuit")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def _interactive_value(
    label: str,
    current: Any,
    cast: Any = str,
    input_fn: Any = input,
) -> Any:
    if current is not None:
        return current
    try:
        raw = input_fn(label).strip()
    except EOFError as error:
        raise ValueError(
            "Interactive prompt input is unavailable. Supply the corresponding "
            "command-line options or use --prompt-file."
        ) from error
    if not raw:
        raise ValueError(f"A value is required for: {label.strip()}")
    try:
        return cast(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid value for {label.strip()}: {raw!r}") from error


def resolve_prompt_spec(args: argparse.Namespace, input_fn: Any = input) -> PromptSpec:
    """Load a prompt file or collect a user-authored prompt interactively."""
    if args.prompt_file:
        spec = PromptSpec.load(args.prompt_file)
        if not args.prompt:
            return spec
        return PromptSpec.from_data(
            {
                "description": args.prompt,
                "hamiltonian": spec.hamiltonian.to_jsonable(),
                "guidance_terms": spec.guidance_terms,
            }
        )

    instruction = _interactive_value(
        "OpenCLIP instruction: ", args.prompt, input_fn=input_fn
    )
    equation = _interactive_value(
        "Hamiltonian equation: ", args.hamiltonian_equation, input_fn=input_fn
    )
    predictor_scale = _interactive_value(
        "Predictor guidance scale: ",
        args.predictor_guidance_scale,
        float,
        input_fn=input_fn,
    )
    gate_error_scale = _interactive_value(
        "Gate-error guidance scale: ",
        args.gate_error_guidance_scale,
        float,
        input_fn=input_fn,
    )
    cfg_scale = _interactive_value(
        "Classifier-free guidance (CFG) scale: ",
        args.cfg_scale,
        float,
        input_fn=input_fn,
    )
    data = {
        "description": instruction,
        "hamiltonian_equation": equation,
        "guidance_terms": {
            "predictor_guidance_scale": predictor_scale,
            "gate_error_guidance_scale": gate_error_scale,
            "cfg_scale": cfg_scale,
        },
    }
    if args.num_qubits is not None:
        data["num_qubits"] = args.num_qubits
    return PromptSpec.from_data(data)


def slice_state(state: CircuitState, index: int) -> CircuitState:
    return CircuitState(
        state.active[index].detach().cpu(),
        state.gate[index].detach().cpu(),
        state.theta[index].detach().cpu(),
        state.placement[index].detach().cpu(),
    )
    # changes mentioned in onenote
def resolve_slot_budgets(raw_budgets: Optional[str], max_active_slots: Optional[int], num_candidates: int, model_max_slots:int,)-> list[int]:
    if num_candidates < 1:
        raise ValueError( " Number of candidates must be at least 1")
    if raw_budgets and max_active_slots is not None:
        raise ValueError("Use either --slot-budgets or --max-active-slots, not both of them.")
    if raw_budgets:
        try:
            base_budgets=[int(value.strip()) for value in raw_budgets.split(",")
            if value.strip()]
        except ValueError as error:
            raise ValueError("--slot-budgets must contain comma-separated integers") from error
        if not base_budgets:
            raise ValueError("--slot-budgets must contain at least one integer")
    elif max_active_slots is not None:
        base_budgets = [max_active_slots]
    else:
        base_budgets = [model_max_slots]
    invalid = [ budget for budget in base_budgets if budget < 1 or budget > model_max_slots]
    if invalid:
        raise ValueError(" Every slot budget must be between 1 and the checkpoint capacity" f"({model_max_slots}); invalid values: {invalid}")
    return [ base_budgets[index % len(base_budgets)] for index in range(num_candidates)]


def select_with_energy_tolerance(candidates: Sequence[dict[str, Any]], energy_tolerance: float,)-> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    if not candidates:
        raise ValueError("At least one candidate is required")
    if energy_tolerance <=0:
        raise ValueError("Energy tolerance must be positive")
    lowest_energy = min(candidates,key=lambda item: item["circuit_energy"],) 
    cutoff = lowest_energy["circuit_energy"] + energy_tolerance
    acceptable = [ item for item in candidates if item["circuit_energy"] <=cutoff + 1e-12]
    compact = min(acceptable,key=lambda item: (item["num_active_gates"],item["circuit_energy"],item["candidate"],),)
    return compact, lowest_energy, acceptable

def load_gate_error_matrix(
    path: str,
    vocab: CircuitVocabulary,
    device: torch.device,
) -> torch.Tensor:
    data = json.loads(Path(path).read_text())

    default_single = float(
        data.get("default_single_qubit_error", 0.0)
    )

    default_two = float(
        data.get("default_two_qubit_error", 0.0)
    )

    error_matrix = torch.zeros(
        (
            vocab.gate_count,
            vocab.placement_count,
        ),
        dtype=torch.float32,
        device=device,
    )

    single_config = data.get("single_qubit", {})
    two_config = data.get("two_qubit", {})

    for gate_id, gate_name in enumerate(vocab.gate_types):

        # ----------------------------------------
        # TWO-QUBIT GATES
        # ----------------------------------------
        if gate_name in TWO_QUBIT_GATES:

            gate_config = two_config.get(
                gate_name,
                {},
            )

            gate_default = float(
                gate_config.get(
                    "default",
                    default_two,
                )
            )

            for placement in range(
                vocab.max_qubits,
                vocab.placement_count,
            ):
                q0, q1 = vocab.decode_placement(
                    placement,
                    True,
                )

                pair_name = f"{q0}-{q1}"

                error = float(
                    gate_config.get(
                        pair_name,
                        gate_default,
                    )
                )

                error_matrix[
                    gate_id,
                    placement,
                ] = error

        # ----------------------------------------
        # SINGLE-QUBIT GATES
        # ----------------------------------------
        else:

            gate_config = single_config.get(
                gate_name,
                {},
            )

            gate_default = float(
                gate_config.get(
                    "default",
                    default_single,
                )
            )

            for qubit in range(vocab.max_qubits):

                error = float(
                    gate_config.get(
                        str(qubit),
                        gate_default,
                    )
                )

                error_matrix[
                    gate_id,
                    qubit,
                ] = error

    if (error_matrix < 0).any():
        raise ValueError(
            "Gate error probabilities cannot be negative."
        )

    if (error_matrix >= 1).any():
        raise ValueError(
            "Gate error probabilities must be less than 1."
        )

    return error_matrix   


def circuit_gate_error_metrics(state: CircuitState, vocab:CircuitVocabulary, gate_error_matrix: torch.Tensor,)-> tuple[float, float]:
    slots = derive_slots(state, vocab)
    total_log_success = 0.0
    for slot in slots:
        gate_name = slot["gate_type"]
        gate_id = vocab.gate_id(gate_name)
        placement_id = vocab.placement_id(slot["qubits"])

        gate_error = float(gate_error_matrix[gate_id, placement_id,].detach().cpu())
        gate_error = max(0.0,min(gate_error, 1.0 - 1e-12),)

        total_log_success += math.log1p(-gate_error)
    success_probability = math.exp(total_log_success)
    gate_error_cost = -total_log_success
    return (gate_error_cost, success_probability)



def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    checkpoint = torch.load(
        args.diffusion_checkpoint, map_location=device, weights_only=False
    )
    config = checkpoint["config"]
    if checkpoint.get("conditioning") != "openclip_text_v1":
        raise ValueError(
            "This inference code requires an OpenCLIP-conditioned checkpoint. "
            "Retrain the diffusion model with the revised train_diffusion.py."
        )
    if checkpoint.get("theta_representation") != "circular_cos_sin_v1":
        raise ValueError(
            "This code expects a circular-theta diffusion checkpoint. "
            "Retrain with the revised model because old scalar-theta checkpoints "
            "have incompatible 1-D angle projection/head weights."
        )
    vocab = CircuitVocabulary(int(config["max_qubits"]))
    max_slots = int(config["max_slots"])
    slot_budgets = resolve_slot_budgets(args.slot_budgets, args.max_active_slots, args.num_candidates, max_slots,) 
    gate_error_matrix = None
    if args.gate_error_file is not None:
        gate_error_matrix = load_gate_error_matrix(args.gate_error_file, vocab, device,)
    prompt_spec = resolve_prompt_spec(args)
    predictor_guidance_scale = (
        args.predictor_guidance_scale
        if args.predictor_guidance_scale is not None
        else prompt_spec.guidance_terms["predictor_guidance_scale"]
    )
    gate_error_guidance_scale = (
        args.gate_error_guidance_scale
        if args.gate_error_guidance_scale is not None
        else prompt_spec.guidance_terms["gate_error_guidance_scale"]
    )
    cfg_scale = (
        args.cfg_scale
        if args.cfg_scale is not None
        else prompt_spec.guidance_terms["cfg_scale"]
    )
    prompt_spec = PromptSpec.from_data(
        {
            "description": prompt_spec.description,
            "hamiltonian": prompt_spec.hamiltonian.to_jsonable(),
            "guidance_terms": {
                **prompt_spec.guidance_terms,
                "predictor_guidance_scale": predictor_guidance_scale,
                "gate_error_guidance_scale": gate_error_guidance_scale,
                "cfg_scale": cfg_scale,
            },
        }
    )
    if gate_error_guidance_scale > 0 and gate_error_matrix is None:
        raise ValueError("--gate-error-guidance-scale > 0 requires " " --gate-error-file.")
    diffusion = HybridCircuitDiffusion(
        vocab,
        int(config.get("timesteps", 200)),
        categorical_beta_start=float(config.get("categorical_beta_start", 1e-3)),
        categorical_beta_end=float(config.get("categorical_beta_end", 0.10)),
    ).to(device)
    text_encoder = OpenCLIPTextEncoder(
        str(config["openclip_model"]),
        str(config["openclip_pretrained"]),
        device,
    )
    model = QuantumCircuitDenoiser(
        vocab,
        max_slots,
        int(config.get("hidden_dim", 128)),
        int(config.get("layers", 4)),
        int(config.get("heads", 4)),
        float(config.get("dropout", 0.1)),
        text_encoder.output_dim,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    hamiltonian = prompt_spec.hamiltonian
    if hamiltonian.num_qubits > vocab.max_qubits:
        raise ValueError(
            f"Hamiltonian has {hamiltonian.num_qubits} qubits but the model supports "
            f"only {vocab.max_qubits}."
        )
    hamiltonian = hamiltonian.pad(vocab.max_qubits)
    required_energy = (
        args.required_energy
        if args.required_energy is not None
        else exact_ground_energy(hamiltonian)
    )
    prompt_embeddings = text_encoder.encode(
        [prompt_spec.text] * args.num_candidates
    )
    predictor = FrozenEnergyPredictor(
        args.predictor_checkpoint,
        vocab,
        device,
    )
    generated, trace = diffusion.sample(
        model,
        prompt_embeddings,
        max_slots,
        slot_budgets=slot_budgets,
        predictor=predictor,
        predictor_guidance_scale=predictor_guidance_scale,
        gate_error_matrix=gate_error_matrix,
        gate_error_guidance_scale=gate_error_guidance_scale,
        cfg_scale=cfg_scale,
        deterministic=args.deterministic,
    )
    candidates: list[dict[str, Any]] = []
    states: list[CircuitState] = []
    for index in range(args.num_candidates):
        state = slice_state(generated, index)
        preoptimization_energy = circuit_energy(state, vocab, hamiltonian)
        optimization_history = [preoptimization_energy]
        if args.angle_opt_steps > 0:
            optimization = optimize_rotation_angles(
                state,
                vocab,
                hamiltonian,
                args.angle_opt_steps,
                args.angle_learning_rate,
            )
            state = optimization.state
            optimization_history = optimization.history
        true_energy = circuit_energy(state, vocab, hamiltonian)
        predicted_energy = predictor.energy_from_state(state)
        gate_error_cost = None
        success_probability = None
        if gate_error_matrix is not None:
            (
                gate_error_cost,
                success_probability,
            ) = circuit_gate_error_metrics(state, vocab, gate_error_matrix,)
        states.append(state)
        candidates.append(
            {
                "candidate": index,
                "slot_budget": slot_budgets[index],
                "preoptimization_energy": preoptimization_energy,
                "circuit_energy": true_energy,
                "predictor_energy": predicted_energy,
                "required_energy": required_energy,
                "signed_energy_difference": true_energy - required_energy,
                "absolute_energy_difference": abs(true_energy - required_energy),
                "num_active_gates": int(state.active.sum()),
                "gate_error_cost": gate_error_cost,
                "success_probability": success_probability,
                "angle_optimization_history": optimization_history,
            }
        )
    lowest_energy_record, best_record, acceptable_candidates =( select_with_energy_tolerance(candidates,args.energy_tolerance,))
    candidates.sort(key = lambda item: item["circuit_energy"])
    if args.show_all_candidates:
        print("\n" + "-" * 100)
        print("All generated candidates:")
        print("-" * 90)
        print( f"{'Candidate':<12}"
            f"{'Budget':<10}"
            f"{'Gates':<10}"
            f"{'Energy':<18}"
            f"{'Predictor':<18}"
            f"{'|E-E*|':<18}"
            f"{'Gate Error':<14}"
            f"{'Success':<14}"
            f"{'Status':<15}"
        )
        print("-" * 90)
        acceptable_ids = { item["candidate"] for item in acceptable_candidates}
        for candidate in candidates:
            if candidate["candidate"] == best_record["candidate"]:
                status = " SELECTED "
            elif candidate["candidate"] == lowest_energy_record["candidate"] : 
                status = " BEST ENERGY "
            elif candidate["candidate"] in acceptable_ids:
                status = "ACCEPTABLE "
            else:
                status = ""
            if candidate["gate_error_cost"] is None:
                gate_error_text = "-"
                success_text = "-"
            else:
                gate_error_text = (
                    f"{candidate['gate_error_cost']:.6f}"
                )

                success_text = (
                    f"{100.0 * candidate['success_probability']:.2f}"
                )
            print(f"{candidate['candidate']:<12}"
                f"{candidate['slot_budget']:<10}"
                f"{candidate['num_active_gates']:<10}"
                f"{candidate['circuit_energy']:<18.10f}"
                f"{candidate['predictor_energy']:<18.10f}"
                f"{candidate['absolute_energy_difference']:<18.10f}"
                f"{gate_error_text:<14}"
                f"{success_text:<14}"
                f"{status:<15}"
            )
        print("-" * 90) 
    best_state = states[int(best_record["candidate"])]
    graph_metadata = {
        **best_record,
        "hamiltonian": hamiltonian.to_jsonable(),
        "conditioning_prompt": prompt_spec.text,
        "guidance_terms": prompt_spec.guidance_terms,
        "predictor_guidance_scale": predictor_guidance_scale,
        "gate_error_guidance_scale": gate_error_guidance_scale,
        "cfg_scale": cfg_scale,
        "selection_method": "energy_tolerance_then_minimum_gate_count",
        "energy_tolerance": args.energy_tolerance,
        "lowest_energy_record": lowest_energy_record["circuit_energy"],
    }
    final_graph = state_to_graph(best_state, vocab, graph_metadata)
    save_graph_pickle(final_graph, output / "final_graph.gpickle")
    plot_circuit_graph(
        final_graph,
        output / "final_graph.png",
        (
            f"Generated circuit | E={best_record['circuit_energy']:.8f} | "
            f"|E-E*|={best_record['absolute_energy_difference']:.8f}"
        ),
    )
    best_by_budget ={}
    for budget in sorted(set(slot_budgets)):
        budget_candidates = [ item for item in candidates if item["slot_budget"] == budget]
        if budget_candidates:
            best_by_budget[str(budget)] = min(budget_candidates,key=lambda item:item["circuit_energy"])
    result = {
         "best" : best_record,
         "best_compact_within_tolerance": best_record,
         "best_raw_energy" : lowest_energy_record,
         "selection":{"method" : "energy_tolerance_then_minimum_gate_count",
         "energy_tolerance" : args.energy_tolerance,
         "energy_cutoff" : (lowest_energy_record["circuit_energy"] + args.energy_tolerance),
         "acceptable_candidates_ids": [item["candidate"] for item in acceptable_candidates],},
         "slot_budgets" : slot_budgets,
         "best_by_budget" : best_by_budget,
         "candidates" : candidates,
         "final_slots" : derive_slots(best_state, vocab),
         "hamiltonian": hamiltonian.to_jsonable(),
         "conditioning_prompt": prompt_spec.text,
         "guidance_terms": {
             **prompt_spec.guidance_terms,
             "predictor_guidance_scale": predictor_guidance_scale,
             "gate_error_guidance_scale": gate_error_guidance_scale,
             "cfg_scale": cfg_scale,
         },
         "guidance_trace":trace,
         "outputs": { " final_graph": " final_graph.gpickle",
         "final_graph_plot": "final_graph.png",},}
    
    (output / "result.json").write_text(json.dumps(result, indent=2))
    print(f"Final graph: {output / 'final_graph.gpickle'}")
    print(f"Final graph plot: {output / 'final_graph.png'}")
    print(
        "Selected compact circuit energy: "
        f"{best_record['circuit_energy']:.10f}"
    )
    print(
        "Selected compact circuit gates: "
        f"{best_record['num_active_gates']}"
    )
    print(
        "Selected slot budget: "
        f"{best_record['slot_budget']}"
    )
    print(
        "Lowest generated energy: "
        f"{lowest_energy_record['circuit_energy']:.10f}"
    )
    print(
        "Energy tolerance: "
        f"{args.energy_tolerance:.10f}"
    )
    print(f"Required energy: {required_energy:.10f}")
    print(
        "Absolute energy difference: "
        f"{best_record['absolute_energy_difference']:.10f}"
    )
    print(f"Predictor energy: {best_record['predictor_energy']:.10f}")
    if (
        best_record["success_probability"]
        is not None
    ):
        print(
            "Estimated gate success probability: "
            f"{100.0 * best_record['success_probability']:.4f}%"
        )

        print(
            "Gate-error cost: "
            f"{best_record['gate_error_cost']:.8f}"
        )
    print(f"Full report: {output / 'result.json'}")


if __name__ == "__main__":
    main()

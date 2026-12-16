from __future__ import annotations

import math
from argparse import Namespace
from pathlib import Path

import torch

from quantum_diffusion.diffusion import HybridCircuitDiffusion
from quantum_diffusion.hamiltonian import Hamiltonian
from quantum_diffusion.models import QuantumCircuitDenoiser
from quantum_diffusion.prompting import PromptSpec, build_conditioning_prompt
from quantum_diffusion.predictor import FrozenEnergyPredictor
from quantum_diffusion.representation import (
    CircuitState,
    CircuitVocabulary,
    graph_metadata,
    repair_state,
    state_to_graph,
    angle_to_circular,
)
from quantum_diffusion.simulator import circuit_energy, exact_ground_energy
from infer import resolve_prompt_spec


ROOT = Path(__file__).resolve().parents[1]


def test_only_four_variables_are_stored_and_graph_fields_are_derived() -> None:
    vocab = CircuitVocabulary(2)
    state = CircuitState(
        active=torch.tensor([1, 1, 1, 0]),
        gate=torch.tensor([0, 2, 5, 0]),  # H, RY, CNOT
        theta=torch.stack([
            angle_to_circular(torch.tensor(0.0)),
            angle_to_circular(torch.tensor(0.63)),
            angle_to_circular(torch.tensor(0.0)),
            angle_to_circular(torch.tensor(0.0)),
        ]),
        placement=torch.tensor([0, 1, 2, 0]),  # q0, q1, q0->q1
    )
    graph = state_to_graph(repair_state(state, vocab), vocab)
    metadata = graph_metadata(graph)
    assert metadata["diffused_variables"] == [
        "Mi", "Ci", "cos(thetai)", "sin(thetai)", "Pi"
    ]
    assert metadata["num_gates"] == 3
    assert graph.nodes["g0"]["params"] is None
    assert abs(graph.nodes["g1"]["params"][0] - 0.63) < 1e-6
    assert graph.nodes["g2"]["qubits"] == (0, 1)
    assert any(attrs["edge_type"] == "acts_on" for *_, attrs in graph.edges(data=True))
    assert any(
        attrs["edge_type"] == "next_on_wire" for *_, attrs in graph.edges(data=True)
    )


def test_statevector_energy_and_ground_energy() -> None:
    vocab = CircuitVocabulary(2)
    hamiltonian = Hamiltonian.from_data(
        {
            "num_qubits": 2,
            "terms": [{"coefficient": 1.0, "pauli": "ZI"}],
        }
    )
    zero_circuit = CircuitState(
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        torch.zeros((2, 2)),
        torch.zeros(2, dtype=torch.long),
    )
    assert circuit_energy(zero_circuit, vocab, hamiltonian) == 1.0
    assert exact_ground_energy(hamiltonian) == -1.0
    h_circuit = zero_circuit.clone()
    h_circuit.active[0] = 1
    h_circuit.gate[0] = 0
    assert abs(circuit_energy(h_circuit, vocab, hamiltonian)) < 1e-12


def test_training_loss_backpropagates_all_heads() -> None:
    torch.manual_seed(4)
    vocab = CircuitVocabulary(2)
    clean = CircuitState(
        torch.tensor([[1, 1, 0, 0]]),
        torch.tensor([[0, 2, 0, 0]]),
        torch.stack([
            torch.stack([
                angle_to_circular(torch.tensor(0.0)),
                angle_to_circular(torch.tensor(0.3)),
                torch.zeros(2),
                torch.zeros(2),
            ])
        ]),
        torch.tensor([[0, 1, 0, 0]]),
    )
    hamiltonian = Hamiltonian.from_data(
        {"num_qubits": 2, "terms": [{"coefficient": 1.0, "pauli": "ZZ"}]}
    )
    prompt_embeddings = torch.randn(1, 16)
    model = QuantumCircuitDenoiser(
        vocab, 4, hidden_dim=32, layers=1, heads=4, prompt_embedding_dim=16
    )
    diffusion = HybridCircuitDiffusion(vocab, timesteps=8)
    loss, _, _, _ = diffusion.loss(model, clean, prompt_embeddings)
    loss.total.backward()
    for head in (
        model.active_head,
        model.gate_head,
        model.placement_head,
        model.theta_head,
    ):
        assert head.weight.grad is not None
        assert torch.isfinite(head.weight.grad).all()


def test_prompt_supplies_hamiltonian_and_guidance_terms() -> None:
    spec = PromptSpec.from_data(
        {
            "hamiltonian_equation": "-1.05 II + 0.39 ZI - 0.18 XX",
            "num_qubits": 2,
            "guidance_terms": {
                "predictor_guidance_scale": 0.03,
                "gate_error_guidance_scale": 0.01,
                "cfg_scale": 1.5,
            },
        }
    )
    assert spec.hamiltonian.num_qubits == 2
    assert len(spec.hamiltonian.terms) == 3
    assert spec.guidance_terms["cfg_scale"] == 1.5
    assert "Hamiltonian equation:" in spec.text
    assert "predictor_guidance_scale=0.03" in spec.text


def test_canonical_prompt_contains_training_condition() -> None:
    hamiltonian = Hamiltonian.from_data(
        {"num_qubits": 2, "terms": [{"coefficient": 1.0, "pauli": "ZZ"}]}
    )
    prompt = build_conditioning_prompt(
        hamiltonian, {"cfg_scale": 1.5}, "Generate a low-energy circuit"
    )
    assert prompt.startswith("Generate a low-energy circuit.")
    assert "1 ZZ" in prompt


def test_user_can_type_prompt_interactively() -> None:
    answers = iter(
        [
            "Generate my compact circuit",
            "-1.05 II + 0.39 ZI - 0.18 XX",
            "0.04",
            "0.0",
            "1.7",
        ]
    )
    args = Namespace(
        prompt_file=None,
        prompt=None,
        hamiltonian_equation=None,
        num_qubits=None,
        predictor_guidance_scale=None,
        gate_error_guidance_scale=None,
        cfg_scale=None,
    )
    spec = resolve_prompt_spec(args, input_fn=lambda _: next(answers))
    assert spec.hamiltonian.num_qubits == 2
    assert spec.guidance_terms["predictor_guidance_scale"] == 0.04
    assert spec.guidance_terms["cfg_scale"] == 1.7
    assert spec.text.startswith("Generate my compact circuit.")


def test_supplied_predictor_checkpoint_is_frozen_and_differentiable() -> None:
    vocab = CircuitVocabulary(2)
    predictor = FrozenEnergyPredictor(
        ROOT / "assets" / "quantum_gnn_best_model.pt", vocab, "cpu"
    )
    assert not any(parameter.requires_grad for parameter in predictor.model.parameters())
    active = torch.randn(3, 2, requires_grad=True)
    gate = torch.randn(3, vocab.gate_count, requires_grad=True)
    placement = torch.randn(3, vocab.placement_count, requires_grad=True)
    theta = torch.randn(3, 2, requires_grad=True)
    guidance = predictor.guide(active, gate, placement, theta)
    assert torch.isfinite(guidance.energy)
    assert guidance.active_gradient is not None
    assert guidance.gate_gradient is not None

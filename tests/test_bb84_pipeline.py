from __future__ import annotations

import torch

from bb84_diffusion.diffusion import UOnlyDiffusion
from bb84_diffusion.models import BB84AttackGNN, BB84UDenoiser, attack_condition
from bb84_diffusion.simulator import (
    CHANNEL_TYPES,
    PARAM_DIM,
    batch_bb84_metrics,
    bb84_metrics,
    param_dim_for_probes,
    params_to_unitary,
    unitary_dim_from_param_dim,
)


def test_zero_parameters_are_identity_and_no_attack() -> None:
    parameters = torch.zeros(PARAM_DIM)
    unitary = params_to_unitary(parameters)
    assert torch.allclose(unitary, torch.eye(4, dtype=unitary.dtype), atol=1e-6)
    metrics = bb84_metrics(parameters)
    assert abs(float(metrics["qber"])) < 1e-6
    assert abs(float(metrics["eve_information"])) < 1e-6
    # No attack -> Eve cannot distinguish the signals: Helstrom success = 1/2.
    assert abs(float(metrics["eve_helstrom"]) - 0.5) < 1e-6


def test_physical_depolarizing_noise_is_separate_from_u() -> None:
    metrics = bb84_metrics(
        torch.zeros(PARAM_DIM), channel_type="depolarizing", channel_strength=0.2
    )
    assert abs(float(metrics["qber"]) - 0.1) < 1e-5
    assert abs(float(metrics["eve_information"])) < 1e-6


def test_parameterization_is_unitary() -> None:
    parameters = torch.randn(5, PARAM_DIM)
    unitary = params_to_unitary(parameters)
    identity = torch.eye(4, dtype=unitary.dtype).expand(5, -1, -1)
    product = unitary.conj().transpose(-2, -1) @ unitary
    assert torch.allclose(product, identity, atol=2e-5)


def test_diffusion_changes_only_u_coordinates() -> None:
    clean = torch.randn(3, PARAM_DIM)
    diffusion = UOnlyDiffusion(timesteps=8, noise_type="gaussian")
    noisy, noise = diffusion.q_sample(clean, torch.tensor([0, 3, 7]))
    assert noisy.shape == clean.shape
    assert noise.shape == clean.shape

    channel_ids = torch.tensor([0, 1, 2])
    strengths = torch.tensor([0.0, 0.02, 0.03])
    condition = attack_condition(
        torch.tensor([0.0, 0.1, 0.2]),
        torch.tensor([0.0, 0.3, 0.4]),
        channel_ids,
        strengths,
    )
    model = BB84UDenoiser(hidden_dim=32, layers=1, heads=4)
    loss = diffusion.loss(model, clean, condition)
    loss.backward()
    assert model.output.weight.grad is not None
    assert torch.isfinite(model.output.weight.grad).all()


def test_gnn_is_differentiable_with_respect_to_u() -> None:
    model = BB84AttackGNN(hidden_dim=32, layers=2, dropout=0.0)
    parameters = torch.randn(4, PARAM_DIM, requires_grad=True)
    prediction = model(
        parameters,
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([0.0, 0.01, 0.02, 0.03]),
    )
    assert prediction.shape == (4, 2)
    prediction.sum().backward()
    assert parameters.grad is not None
    assert torch.isfinite(parameters.grad).all()


def test_amplitude_damping_channel_is_supported_and_eve_is_channel_independent() -> None:
    assert "amplitude_damping" in CHANNEL_TYPES
    parameters = torch.randn(PARAM_DIM) * 0.7
    clean = bb84_metrics(parameters, channel_type="none", channel_strength=0.0)
    damped = bb84_metrics(
        parameters, channel_type="amplitude_damping", channel_strength=0.3
    )
    # The channel acts on Bob after U, so Eve's state (both figures) is unchanged,
    # while Bob's QBER does move.
    assert abs(float(clean["eve_information"]) - float(damped["eve_information"])) < 1e-6
    assert abs(float(clean["eve_helstrom"]) - float(damped["eve_helstrom"])) < 1e-6
    assert float(damped["qber"]) != float(clean["qber"])


def test_helstrom_never_exceeds_closed_form_envelope() -> None:
    torch.manual_seed(0)
    parameters = torch.randn(64, PARAM_DIM) * 1.2
    metrics = bb84_metrics(parameters)
    qber = metrics["qber"]
    envelope = 0.5 + torch.sqrt((qber * (1.0 - qber)).clamp(min=0.0))
    # One probe can reach, but not beat, the individual-attack Helstrom envelope.
    assert torch.all(metrics["eve_helstrom"] <= envelope + 1e-5)
    assert torch.all(metrics["eve_helstrom"] >= 0.5 - 1e-6)


def test_su8_two_probe_attacks_are_unitary_and_evaluable() -> None:
    param_dim = param_dim_for_probes(2)
    assert param_dim == 63
    assert unitary_dim_from_param_dim(param_dim) == 8
    parameters = torch.randn(3, param_dim)
    unitary = params_to_unitary(parameters)
    identity = torch.eye(8, dtype=unitary.dtype).expand(3, -1, -1)
    product = unitary.conj().transpose(-2, -1) @ unitary
    assert torch.allclose(product, identity, atol=5e-5)
    metrics = bb84_metrics(parameters, channel_type="depolarizing", channel_strength=0.05)
    assert metrics["qber"].shape == (3,)
    assert torch.all(metrics["eve_helstrom"] >= 0.5 - 1e-6)


def test_batch_metrics_returns_three_aligned_figures() -> None:
    parameters = torch.randn(5, PARAM_DIM) * 0.5
    channel_ids = torch.tensor([0, 1, 2, 3, 4])
    strengths = torch.tensor([0.0, 0.1, 0.1, 0.1, 0.2])
    qber, holevo, helstrom = batch_bb84_metrics(parameters, channel_ids, strengths)
    assert qber.shape == holevo.shape == helstrom.shape == (5,)
    for index in range(5):
        single = bb84_metrics(
            parameters[index], CHANNEL_TYPES[channel_ids[index]], float(strengths[index])
        )
        assert abs(float(single["eve_helstrom"]) - float(helstrom[index])) < 1e-5


def test_su8_denoiser_and_gnn_accept_the_larger_group() -> None:
    param_dim = param_dim_for_probes(2)
    denoiser = BB84UDenoiser(hidden_dim=32, layers=1, heads=4, param_dim=param_dim)
    assert denoiser.position_embedding.shape[1] == param_dim
    gnn = BB84AttackGNN(hidden_dim=32, layers=1, dropout=0.0, dim=8)
    parameters = torch.randn(2, param_dim)
    prediction = gnn(parameters, torch.tensor([0, 4]), torch.tensor([0.0, 0.1]))
    assert prediction.shape == (2, 2)

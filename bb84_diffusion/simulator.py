from __future__ import annotations

import itertools
import math
from functools import lru_cache, reduce

import torch


# amplitude_damping is appended LAST so existing channel ids (0..3) are unchanged
# and old datasets/checkpoints remain readable.
CHANNEL_TYPES = ("none", "depolarizing", "bit_flip", "phase_flip", "amplitude_damping")

# Default is a single Eve probe qubit -> U in SU(4) -> 15 real coordinates.
PARAM_DIM = 15


# ---------------------------------------------------------------------------
# Probe-count / parameter-dimension helpers (SU(4) = 1 probe, SU(8) = 2 probes)
# ---------------------------------------------------------------------------
def param_dim_for_probes(n_probe: int) -> int:
    """Number of real SU(2^(1+n_probe)) coordinates for ``n_probe`` Eve probes."""
    if n_probe < 1:
        raise ValueError("n_probe must be >= 1")
    return 4 ** (1 + n_probe) - 1


def total_qubits_from_param_dim(param_dim: int) -> int:
    """Total qubits (1 signal + probes) implied by a coordinate count 4^n - 1."""
    n = round(math.log(param_dim + 1, 4))
    if 4 ** n - 1 != param_dim:
        raise ValueError(
            f"param_dim {param_dim} is not 4^n - 1 for any integer n; "
            "use 15 (SU(4), 1 probe), 63 (SU(8), 2 probes), 255 (SU(16), 3 probes), ..."
        )
    if n < 2:
        raise ValueError("param_dim must describe at least a 2-qubit (signal+probe) unitary")
    return n


def probe_dim_from_param_dim(param_dim: int) -> int:
    """Hilbert-space dimension of Eve's probe register, M = 2^n_probe."""
    return 2 ** (total_qubits_from_param_dim(param_dim) - 1)


def unitary_dim_from_param_dim(param_dim: int) -> int:
    """Side length of U: 2^(1 + n_probe)."""
    return 2 ** total_qubits_from_param_dim(param_dim)


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if dtype == torch.float64 else torch.complex64


# ---------------------------------------------------------------------------
# Pauli-product generators of SU(2^n)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _cpu_pauli_generators(n_qubits: int, dtype: torch.dtype) -> torch.Tensor:
    complex_dtype = _complex_dtype(dtype)
    one = torch.tensor(1.0, dtype=complex_dtype)
    zero = torch.tensor(0.0, dtype=complex_dtype)
    imaginary = torch.tensor(1.0j, dtype=complex_dtype)
    matrices = {
        "I": torch.stack([torch.stack([one, zero]), torch.stack([zero, one])]),
        "X": torch.stack([torch.stack([zero, one]), torch.stack([one, zero])]),
        "Y": torch.stack(
            [torch.stack([zero, -imaginary]), torch.stack([imaginary, zero])]
        ),
        "Z": torch.stack([torch.stack([one, zero]), torch.stack([zero, -one])]),
    }
    generators = []
    for labels in itertools.product("IXYZ", repeat=n_qubits):
        if all(label == "I" for label in labels):
            continue
        generators.append(reduce(torch.kron, (matrices[label] for label in labels)))
    return torch.stack(generators)


def pauli_generators(
    n_qubits: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the 4^n - 1 traceless Hermitian Pauli-product generators of SU(2^n)."""
    return _cpu_pauli_generators(n_qubits, dtype).to(device)


def params_to_unitary(params: torch.Tensor) -> torch.Tensor:
    """Map real Lie-algebra coordinates to a valid SU(2^n) unitary.

    U = exp(-i/2 * sum_j params_j P_j), with P_j the non-identity Pauli products.
    The number of qubits is inferred from the coordinate count (15 -> SU(4) with
    one probe, 63 -> SU(8) with two probes, ...). The global phase is fixed and
    irrelevant to BB84 measurement statistics.
    """
    n_qubits = total_qubits_from_param_dim(params.shape[-1])
    generators = pauli_generators(n_qubits, params.device, params.dtype)
    hamiltonian = torch.einsum("...p,pij->...ij", params.to(generators.dtype), generators)
    return torch.matrix_exp(-0.5j * hamiltonian)


# ---------------------------------------------------------------------------
# Partial traces over a (1 signal qubit) x (M-dim probe register) split
# ---------------------------------------------------------------------------
def _partial_trace_eve(rho: torch.Tensor, probe_dim: int) -> torch.Tensor:
    """Trace out Eve's probe register (dim M); keep Bob's signal qubit (dim 2)."""
    shape = rho.shape[:-2]
    reshaped = rho.reshape(*shape, 2, probe_dim, 2, probe_dim)
    return torch.einsum("...ambm->...ab", reshaped)


def _partial_trace_bob(rho: torch.Tensor, probe_dim: int) -> torch.Tensor:
    """Trace out Bob's signal qubit; keep Eve's probe register (dim M)."""
    shape = rho.shape[:-2]
    reshaped = rho.reshape(*shape, 2, probe_dim, 2, probe_dim)
    return torch.einsum("...smsn->...mn", reshaped)


# ---------------------------------------------------------------------------
# Physical channel on Bob's qubit (acts AFTER U; Eve's state stays channel-free)
# ---------------------------------------------------------------------------
def _apply_bob_channel(
    rho_bob: torch.Tensor,
    channel_type: str,
    strength: torch.Tensor,
) -> torch.Tensor:
    if channel_type not in CHANNEL_TYPES:
        raise ValueError(f"unsupported channel type {channel_type!r}")
    strength = strength.to(rho_bob.real.dtype).clamp(0.0, 1.0)
    if channel_type == "none":
        return rho_bob
    complex_dtype = rho_bob.dtype

    if channel_type == "amplitude_damping":
        # Non-Pauli relaxation toward |0>: K0 = diag(1, sqrt(1-s)),
        # K1 = sqrt(s) |0><1|. Built per sample so strength may vary in a batch.
        batch_shape = rho_bob.shape[:-2]
        gamma = strength
        while gamma.dim() < len(batch_shape):
            gamma = gamma.unsqueeze(-1)
        gamma = gamma.expand(batch_shape) if batch_shape else gamma
        keep = torch.sqrt((1.0 - gamma).clamp(min=0.0)).to(complex_dtype)
        decay = torch.sqrt(gamma.clamp(min=0.0)).to(complex_dtype)
        k0 = torch.zeros(*batch_shape, 2, 2, device=rho_bob.device, dtype=complex_dtype)
        k1 = torch.zeros(*batch_shape, 2, 2, device=rho_bob.device, dtype=complex_dtype)
        k0[..., 0, 0] = 1.0
        k0[..., 1, 1] = keep
        k1[..., 0, 1] = decay
        return (
            k0 @ rho_bob @ k0.conj().transpose(-2, -1)
            + k1 @ rho_bob @ k1.conj().transpose(-2, -1)
        )

    while strength.dim() < rho_bob.dim():
        strength = strength.unsqueeze(-1)
    if channel_type == "depolarizing":
        identity = torch.eye(2, device=rho_bob.device, dtype=complex_dtype)
        return (1.0 - strength) * rho_bob + strength * identity / 2.0
    if channel_type == "bit_flip":
        operator = torch.tensor(
            [[0.0, 1.0], [1.0, 0.0]], device=rho_bob.device, dtype=complex_dtype
        )
    else:  # phase_flip
        operator = torch.tensor(
            [[1.0, 0.0], [0.0, -1.0]], device=rho_bob.device, dtype=complex_dtype
        )
    flipped = operator @ rho_bob @ operator.conj().transpose(-2, -1)
    return (1.0 - strength) * rho_bob + strength * flipped


def _entropy(rho: torch.Tensor) -> torch.Tensor:
    eigenvalues = torch.linalg.eigvalsh(rho).real.clamp(min=1e-8, max=1.0)
    return -(eigenvalues * torch.log2(eigenvalues)).sum(dim=-1)


def _trace_distance(rho_a: torch.Tensor, rho_b: torch.Tensor) -> torch.Tensor:
    """(1/2) ||rho_a - rho_b||_1 for Hermitian inputs."""
    eigenvalues = torch.linalg.eigvalsh(rho_a - rho_b).real
    return 0.5 * eigenvalues.abs().sum(dim=-1)


def _bb84_states(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    complex_dtype = _complex_dtype(dtype)
    zero = torch.tensor([1.0, 0.0], device=device, dtype=complex_dtype)
    one = torch.tensor([0.0, 1.0], device=device, dtype=complex_dtype)
    plus = (zero + one) / torch.sqrt(torch.tensor(2.0, device=device, dtype=dtype))
    minus = (zero - one) / torch.sqrt(torch.tensor(2.0, device=device, dtype=dtype))
    return torch.stack([zero, one, plus, minus])


def bb84_metrics(
    params: torch.Tensor,
    channel_type: str = "none",
    channel_strength: float | torch.Tensor = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute BB84 attack metrics for an attack unitary U.

    Alice's four BB84 states are equally likely. Eve initializes her probe
    register in |0...0>, applies U to (signal, probe), forwards the signal to
    Bob, and keeps the probe until basis reconciliation. The physical channel
    acts only on Bob after U. Only U is variable.

    Returns:
        qber            -- sifted-key QBER at Bob.
        eve_information -- Eve's Holevo information chi, averaged over Z and X
                           (the collective-attack figure of merit, Eq. S3).
        eve_helstrom    -- Eve's Helstrom success probability F_AE, averaged
                           over the two bases (the individual-attack figure of
                           merit, Eq. 3 / Table S2): 1/2 + 1/4 ||rho0 - rho1||_1.
        unitary         -- the realized attack unitary U.
    """
    squeeze = params.dim() == 1
    if squeeze:
        params = params.unsqueeze(0)
    probe_dim = probe_dim_from_param_dim(params.shape[-1])
    unitary = params_to_unitary(params)
    states = _bb84_states(params.device, params.dtype)
    probe_zero = torch.zeros(probe_dim, device=params.device, dtype=states.dtype)
    probe_zero[0] = 1.0
    inputs = torch.stack([torch.kron(state, probe_zero) for state in states])
    outputs = torch.einsum("bij,sj->bsi", unitary, inputs)
    rho_joint = outputs.unsqueeze(-1) @ outputs.conj().unsqueeze(-2)
    rho_bob = _partial_trace_eve(rho_joint, probe_dim)
    rho_eve = _partial_trace_bob(rho_joint, probe_dim)

    strength = torch.as_tensor(channel_strength, device=params.device, dtype=params.dtype)
    if strength.dim() == 0:
        strength = strength.expand(params.size(0))
    if strength.shape != (params.size(0),):
        raise ValueError("channel_strength must be scalar or contain one value per attack")
    rho_bob = _apply_bob_channel(rho_bob, channel_type, strength)

    projectors = states.unsqueeze(-1) @ states.conj().unsqueeze(-2)
    correct = torch.einsum("sij,bsji->bs", projectors, rho_bob).real
    qber = (1.0 - correct).mean(dim=-1).clamp(0.0, 1.0)

    z_average = 0.5 * (rho_eve[:, 0] + rho_eve[:, 1])
    x_average = 0.5 * (rho_eve[:, 2] + rho_eve[:, 3])
    z_holevo = _entropy(z_average) - 0.5 * (
        _entropy(rho_eve[:, 0]) + _entropy(rho_eve[:, 1])
    )
    x_holevo = _entropy(x_average) - 0.5 * (
        _entropy(rho_eve[:, 2]) + _entropy(rho_eve[:, 3])
    )
    eve_information = (0.5 * (z_holevo + x_holevo)).clamp(0.0, 1.0)

    # Helstrom success probability (optimal individual discrimination) per basis.
    z_helstrom = 0.5 + 0.5 * _trace_distance(rho_eve[:, 0], rho_eve[:, 1])
    x_helstrom = 0.5 + 0.5 * _trace_distance(rho_eve[:, 2], rho_eve[:, 3])
    eve_helstrom = (0.5 * (z_helstrom + x_helstrom)).clamp(0.5, 1.0)

    result = {
        "qber": qber,
        "eve_information": eve_information,
        "eve_helstrom": eve_helstrom,
        "unitary": unitary,
    }
    if squeeze:
        return {key: value[0] for key, value in result.items()}
    return result


def batch_bb84_metrics(
    params: torch.Tensor,
    channel_ids: torch.Tensor,
    channel_strengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a batch that may contain different channel types.

    Returns (qber, eve_information, eve_helstrom).
    """
    qber = torch.empty(params.size(0), device=params.device, dtype=params.dtype)
    information = torch.empty_like(qber)
    helstrom = torch.empty_like(qber)
    for channel_id, channel_name in enumerate(CHANNEL_TYPES):
        selected = channel_ids == channel_id
        if selected.any():
            metrics = bb84_metrics(
                params[selected], channel_name, channel_strengths[selected]
            )
            qber[selected] = metrics["qber"]
            information[selected] = metrics["eve_information"]
            helstrom[selected] = metrics["eve_helstrom"]
    return qber, information, helstrom

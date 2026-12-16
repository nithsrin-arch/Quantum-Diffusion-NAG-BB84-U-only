from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .hamiltonian import Hamiltonian
from .representation import (
    CircuitState,
    CircuitVocabulary,
    angle_to_circular,
    circular_to_angle,
    derive_slots,
)


def _single_qubit_matrix(gate: str, theta: float) -> np.ndarray:
    if gate == "H":
        return np.asarray([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    cosine = math.cos(theta / 2)
    sine = math.sin(theta / 2)
    if gate == "RX":
        return np.asarray([[cosine, -1j * sine], [-1j * sine, cosine]], dtype=np.complex128)
    if gate == "RY":
        return np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.complex128)
    if gate == "RZ":
        return np.asarray(
            [[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]],
            dtype=np.complex128,
        )
    raise ValueError(f"Unsupported single-qubit gate: {gate}")


def _apply_single(
    statevector: np.ndarray,
    matrix: np.ndarray,
    qubit: int,
) -> None:
    mask = 1 << qubit
    for basis in range(statevector.size):
        if basis & mask:
            continue
        paired = basis | mask
        zero = statevector[basis]
        one = statevector[paired]
        statevector[basis] = matrix[0, 0] * zero + matrix[0, 1] * one
        statevector[paired] = matrix[1, 0] * zero + matrix[1, 1] * one


def simulate_statevector(
    state: CircuitState,
    vocab: CircuitVocabulary,
) -> np.ndarray:
    if vocab.max_qubits > 20:
        raise ValueError("Dense statevector simulation is limited to 20 qubits.")
    statevector = np.zeros(2**vocab.max_qubits, dtype=np.complex128)
    statevector[0] = 1.0
    for slot in derive_slots(state, vocab):
        gate = slot["gate_type"]
        qubits = slot["qubits"]
        if gate in {"H", "RX", "RY", "RZ"}:
            _apply_single(
                statevector,
                _single_qubit_matrix(gate, slot["theta"]),
                qubits[0],
            )
        elif gate == "CZ":
            q0_mask, q1_mask = 1 << qubits[0], 1 << qubits[1]
            for basis in range(statevector.size):
                if basis & q0_mask and basis & q1_mask:
                    statevector[basis] *= -1
        elif gate == "CNOT":
            control_mask, target_mask = 1 << qubits[0], 1 << qubits[1]
            for basis in range(statevector.size):
                if basis & control_mask and not basis & target_mask:
                    paired = basis | target_mask
                    statevector[basis], statevector[paired] = (
                        statevector[paired],
                        statevector[basis],
                    )
        else:
            raise ValueError(f"Unsupported gate: {gate}")
    return statevector


def pauli_expectation(statevector: np.ndarray, pauli: str) -> float:
    transformed = np.zeros_like(statevector)
    for basis, amplitude in enumerate(statevector):
        target = basis
        phase = 1.0 + 0.0j
        for qubit, operator in enumerate(pauli):
            bit = (basis >> qubit) & 1
            if operator == "X":
                target ^= 1 << qubit
            elif operator == "Y":
                target ^= 1 << qubit
                phase *= 1j if bit == 0 else -1j
            elif operator == "Z":
                phase *= 1 if bit == 0 else -1
        transformed[target] += phase * amplitude
    return float(np.vdot(statevector, transformed).real)


def circuit_energy(
    state: CircuitState,
    vocab: CircuitVocabulary,
    hamiltonian: Hamiltonian,
) -> float:
    if hamiltonian.num_qubits != vocab.max_qubits:
        raise ValueError(
            f"Hamiltonian has {hamiltonian.num_qubits} qubits, "
            f"but circuit vocabulary has {vocab.max_qubits}."
        )
    statevector = simulate_statevector(state, vocab)
    return float(
        sum(
            term.coefficient * pauli_expectation(statevector, term.pauli)
            for term in hamiltonian.terms
        )
    )


def exact_ground_energy(hamiltonian: Hamiltonian, max_qubits: int = 12) -> float:
    if hamiltonian.num_qubits > max_qubits:
        raise ValueError(
            f"Exact diagonalization is limited to {max_qubits} qubits; "
            "pass --required-energy explicitly."
        )
    matrices = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.asarray([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.asarray([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.asarray([[1, 0], [0, -1]], dtype=np.complex128),
    }
    dimension = 2**hamiltonian.num_qubits
    dense = np.zeros((dimension, dimension), dtype=np.complex128)
    for term in hamiltonian.terms:
        operator = np.asarray([[1.0 + 0.0j]])
        # Reverse because q0 is represented by the least-significant basis bit.
        for pauli in reversed(term.pauli):
            operator = np.kron(operator, matrices[pauli])
        dense += term.coefficient * operator
    return float(np.linalg.eigvalsh(dense)[0].real)


@dataclass
class AngleOptimizationResult:
    state: CircuitState
    initial_energy: float
    final_energy: float
    history: list[float]


def optimize_rotation_angles(
    state: CircuitState,
    vocab: CircuitVocabulary,
    hamiltonian: Hamiltonian,
    steps: int,
    learning_rate: float = 0.05,
) -> AngleOptimizationResult:
    optimized = state.clone()
    initial = circuit_energy(optimized, vocab, hamiltonian)
    active_indices = [
        slot["slot"]
        for slot in derive_slots(optimized, vocab)
        if slot["gate_type"] in {"RX", "RY", "RZ"}
    ]
    # Optimize a temporary scalar angle, then immediately map it back onto S^1.
    # The persistent circuit state never stores a wrapped scalar theta.
    angles = circular_to_angle(optimized.theta).clone()
    first_moment = torch.zeros_like(angles)
    second_moment = torch.zeros_like(angles)
    history = [initial]
    for step in range(1, steps + 1):
        gradient = torch.zeros_like(angles)
        for slot_index in active_indices:
            plus = optimized.clone()
            minus = optimized.clone()
            plus.theta[slot_index] = angle_to_circular(
                angles[slot_index] + math.pi / 2
            )
            minus.theta[slot_index] = angle_to_circular(
                angles[slot_index] - math.pi / 2
            )
            gradient[slot_index] = 0.5 * (
                circuit_energy(plus, vocab, hamiltonian)
                - circuit_energy(minus, vocab, hamiltonian)
            )
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient.square()
        corrected_first = first_moment / (1 - 0.9**step)
        corrected_second = second_moment / (1 - 0.999**step)
        angles -= learning_rate * corrected_first / (
            corrected_second.sqrt() + 1e-8
        )
        for slot_index in active_indices:
            optimized.theta[slot_index] = angle_to_circular(angles[slot_index])
        history.append(circuit_energy(optimized, vocab, hamiltonian))
    return AngleOptimizationResult(
        optimized,
        initial,
        history[-1],
        history,
    )

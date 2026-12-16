from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

PAULI_TO_ID = {"I": 0, "X": 1, "Y": 2, "Z": 3}


@dataclass(frozen=True)
class HamiltonianTerm:
    coefficient: float
    pauli: str


@dataclass(frozen=True)
class Hamiltonian:
    terms: tuple[HamiltonianTerm, ...]
    num_qubits: int

    @classmethod
    def from_data(cls, data: Any, num_qubits: int | None = None) -> "Hamiltonian":
        if isinstance(data, Mapping):
            num_qubits = int(data.get("num_qubits", num_qubits or 0)) or None
            data = data.get("terms", data.get("hamiltonian", []))
        if isinstance(data, str):
            data = parse_hamiltonian_expression(data)
        terms = []
        for item in data or []:
            if isinstance(item, Mapping):
                coefficient = float(item.get("coefficient", item.get("coeff", 0.0)))
                pauli = str(item.get("pauli", item.get("pauli_string", ""))).upper()
            else:
                coefficient, pauli = float(item[0]), str(item[1]).upper()
            pauli = pauli.replace(" ", "")
            terms.append(HamiltonianTerm(coefficient, pauli))
        inferred = max((len(term.pauli) for term in terms), default=0)
        nq = int(num_qubits or inferred)
        if nq <= 0:
            raise ValueError("Hamiltonian requires num_qubits or at least one Pauli term.")
        normalized = []
        for term in terms:
            if not set(term.pauli) <= set(PAULI_TO_ID):
                raise ValueError(f"Invalid Pauli string: {term.pauli!r}")
            if len(term.pauli) > nq:
                raise ValueError(f"Pauli string {term.pauli!r} exceeds {nq} qubits.")
            normalized.append(HamiltonianTerm(term.coefficient, term.pauli.ljust(nq, "I")))
        return cls(tuple(normalized), nq)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "num_qubits": self.num_qubits,
            "terms": [
                {"coefficient": term.coefficient, "pauli": term.pauli}
                for term in self.terms
            ],
        }

    def pad(self, num_qubits: int) -> "Hamiltonian":
        if num_qubits < self.num_qubits:
            raise ValueError(
                f"Cannot pad a {self.num_qubits}-qubit Hamiltonian to {num_qubits} qubits."
            )
        return Hamiltonian(
            tuple(
                HamiltonianTerm(term.coefficient, term.pauli.ljust(num_qubits, "I"))
                for term in self.terms
            ),
            num_qubits,
        )


def parse_hamiltonian_expression(expression: str) -> list[dict[str, Any]]:
    """Parse forms such as ``-1.05 II + 0.39 ZI - 0.18 XX``."""
    expression = expression.replace("\n", " ").strip()
    if not expression:
        return []
    expression = re.sub(r"(?<![eE])\s+-\s+", " + -", expression)
    parts = [part.strip() for part in expression.split("+") if part.strip()]
    result = []
    for part in parts:
        match = re.fullmatch(
            r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\*?\s*([IXYZixyz]+)",
            part,
        )
        if not match:
            raise ValueError(f"Cannot parse Hamiltonian term: {part!r}")
        result.append({"coefficient": float(match.group(1)), "pauli": match.group(2).upper()})
    return result


def load_hamiltonian(path: str | Path) -> Hamiltonian:
    data = json.loads(Path(path).read_text())
    return Hamiltonian.from_data(data)


def find_hamiltonian(
    graph_metadata: Mapping[str, Any],
    sidecar: Mapping[str, Any] | None,
    source_name: str,
    num_qubits: int,
) -> Hamiltonian | None:
    for key in ("hamiltonian", "hamiltonian_terms", "pauli_terms"):
        if key in graph_metadata:
            return Hamiltonian.from_data(graph_metadata[key], num_qubits=num_qubits)
    if not sidecar:
        return None
    architecture = str(graph_metadata.get("architecture_name", ""))
    family = str(graph_metadata.get("source_family", graph_metadata.get("family", "")))
    candidates = [
        source_name,
        Path(source_name).stem,
        architecture,
        family,
        "default",
    ]
    graph_map = sidecar.get("graphs", sidecar)
    for candidate in candidates:
        if candidate and candidate in graph_map:
            return Hamiltonian.from_data(graph_map[candidate], num_qubits=num_qubits)
    return None


def collate_hamiltonians(
    hamiltonians: Sequence[Hamiltonian | None],
    max_qubits: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_terms = max(1, max((len(h.terms) if h else 0 for h in hamiltonians), default=0))
    coeff = torch.zeros((len(hamiltonians), max_terms), dtype=torch.float32, device=device)
    pauli = torch.zeros(
        (len(hamiltonians), max_terms, max_qubits),
        dtype=torch.long,
        device=device,
    )
    mask = torch.zeros((len(hamiltonians), max_terms), dtype=torch.bool, device=device)
    for batch_index, hamiltonian in enumerate(hamiltonians):
        if hamiltonian is None:
            continue
        for term_index, term in enumerate(hamiltonian.terms):
            coeff[batch_index, term_index] = term.coefficient
            ids = [PAULI_TO_ID[c] for c in term.pauli[:max_qubits]]
            pauli[batch_index, term_index, : len(ids)] = torch.tensor(ids, device=device)
            mask[batch_index, term_index] = True
    return coeff, pauli, mask

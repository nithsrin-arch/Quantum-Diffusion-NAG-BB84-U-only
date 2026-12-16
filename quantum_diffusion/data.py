from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import networkx as nx
import numpy as np
import torch
from torch.utils.data import Dataset

from .hamiltonian import Hamiltonian, find_hamiltonian
from .prompting import build_conditioning_prompt
from .representation import CircuitState, CircuitVocabulary, graph_metadata, graph_to_state


@dataclass
class CircuitExample:
    state: CircuitState
    hamiltonian: Hamiltonian | None
    metadata: dict[str, Any]
    source: str
    prompt: str


@dataclass
class CircuitBatch:
    state: CircuitState
    metadata: list[dict[str, Any]]
    sources: list[str]
    prompts: list[str]

    def to(self, device: torch.device | str) -> "CircuitBatch":
        return CircuitBatch(
            self.state.to(device),
            self.metadata,
            self.sources,
            self.prompts,
        )


def _extract_graphs(obj: Any) -> list[nx.Graph]:
    graph_types = (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
    if isinstance(obj, graph_types):
        return [obj]
    if isinstance(obj, (list, tuple)): #this is used to extract graphs from a list of objects
        return [item for item in obj if isinstance(item, graph_types)]
    if isinstance(obj, Mapping):
        for key in ("networkx_graphs", "graphs", "graph_list", "data"):
            value = obj.get(key)
            if isinstance(value, graph_types):
                return [value]
            if isinstance(value, (list, tuple)):
                return [item for item in value if isinstance(item, graph_types)]
    raise ValueError("Unsupported pickle structure; expected a NetworkX graph or graph list.")


def graph_files(source: str | Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    suffixes = {".gpickle", ".pickle", ".pkl"}
    files = sorted(path for path in source.rglob("*") if path.suffix.lower() in suffixes)
    if not files:
        raise FileNotFoundError(f"No graph pickle files found below {source}")
    return files


class QuantumCircuitDataset(Dataset[CircuitExample]):
    def __init__(
        self,
        source: str | Path,
        vocab: CircuitVocabulary,
        max_slots: int,
        hamiltonian_sidecar: str | Path | None = None,
        require_hamiltonian: bool = False,
        limit: int | None = None,
    ) -> None:
        self.vocab = vocab
        self.max_slots = max_slots
        self.records: list[tuple[Path, int]] = []
        self._cache: dict[Path, list[nx.Graph]] = {}
        self.sidecar = (
            json.loads(Path(hamiltonian_sidecar).read_text())
            if hamiltonian_sidecar
            else None
        )
        self.require_hamiltonian = require_hamiltonian
        for path in graph_files(source):
            try:
                with path.open("rb") as handle:
                    graphs = _extract_graphs(pickle.load(handle))
            except Exception:
                continue
            self._cache[path] = graphs
            for index in range(len(graphs)):
                self.records.append((path, index))
                if limit and len(self.records) >= limit:
                    break
            if limit and len(self.records) >= limit:
                break
        if not self.records:
            raise FileNotFoundError(f"No readable NetworkX graphs found in {source}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> CircuitExample:
        path, graph_index = self.records[index]
        graph = self._cache[path][graph_index]
        metadata = graph_metadata(graph)
        metadata.setdefault("source_file", path.name)
        lower_name = path.name.lower()
        for prefix, family in (
            ("fh8q", "FH"),
            ("fhaph", "FH"),
            ("h2", "H2"),
            ("heh", "HeH+"),
            ("xyz", "XYZ"),
            ("4q", "4Q"),
        ):
            if lower_name.startswith(prefix):
                metadata.setdefault("source_family", family)
                break
        # Sidecar entries can attach prompt fields to the same key that supplies
        # the exact Hamiltonian, keeping training and inference prompt formats aligned.
        if self.sidecar:
            graph_map = self.sidecar.get("graphs", self.sidecar)
            architecture = str(metadata.get("architecture_name", ""))
            family = str(metadata.get("source_family", metadata.get("family", "")))
            for candidate in (path.name, path.stem, architecture, family, "default"):
                entry = graph_map.get(candidate) if candidate else None
                if isinstance(entry, Mapping):
                    for key in (
                        "conditioning_prompt",
                        "guidance_terms",
                        "prompt_description",
                    ):
                        if key in entry:
                            metadata.setdefault(key, entry[key])
                    break
        num_qubits = int(metadata.get("num_qubits", metadata.get("n_qubits", self.vocab.max_qubits)))
        hamiltonian = find_hamiltonian(
            metadata,
            self.sidecar,
            path.name,
            min(num_qubits, self.vocab.max_qubits),
        )
        if self.require_hamiltonian and hamiltonian is None:
            raise ValueError(
                f"No Hamiltonian found for {path.name}. Add graph metadata or --hamiltonians."
            )
        return CircuitExample(
            graph_to_state(graph, self.vocab, self.max_slots),
            hamiltonian,
            metadata,
            f"{path.name}#{graph_index}",
            str(metadata.get("conditioning_prompt", "")).strip()
            or build_conditioning_prompt(
                hamiltonian,
                metadata.get("guidance_terms")
                if isinstance(metadata.get("guidance_terms"), Mapping)
                else None,
                str(metadata.get("prompt_description", "")),
            ),
        )


def make_collate(vocab: CircuitVocabulary):
    def collate(examples: Sequence[CircuitExample]) -> CircuitBatch:
        state = CircuitState(
            torch.stack([example.state.active for example in examples]),
            torch.stack([example.state.gate for example in examples]),
            torch.stack([example.state.theta for example in examples]),
            torch.stack([example.state.placement for example in examples]),
        )
        return CircuitBatch(
            state,
            [example.metadata for example in examples],
            [example.source for example in examples],
            [example.prompt for example in examples],
        )

    return collate

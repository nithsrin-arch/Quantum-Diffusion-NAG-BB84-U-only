#!/usr/bin/env python3
"""Balanced 70/10/20 splitter for QuantumDiffusionNAG hybrid graphs.

The program reads a folder containing NetworkX graph pickle files and creates
train, validation, and test folders.  It does not merely shuffle once.  It
constructs many seeded candidate splits and retains the split that best
preserves the observed architecture possibilities across all three subsets.

Balanced properties include, when available:
  * Hamiltonian family and qubit count;
  * architecture depth;
  * entangler, rotation, pre-H, post-H, order, and shift choices;
  * the same choices at each block position;
  * gate-type presence/counts and per-block gate patterns;
  * best-energy, proxy-score, and gate-count quantile bins;
  * genome values when a genome is stored in metadata.

Exact file counts are enforced.  With 1,000 graphs and the default ratios the
result is exactly 700 train, 100 validation, and 200 test graphs.

Examples
--------
Basic use:

    python split_quantum_graph_dataset.py \
        --source hybrid_graphs_out \
        --output dataset_split \
        --trials 500 \
        --seed 42

Use hard links instead of copying graph files:

    python split_quantum_graph_dataset.py \
        --source hybrid_graphs_out \
        --output dataset_split \
        --mode hardlink \
        --trials 1000 \
        --seed 42

The program automatically detects ``hamiltonian_sidecar.json`` in the source
folder.  A sidecar may also be supplied explicitly using ``--sidecar``.
"""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx

try:
    import numpy as np
except Exception:  # pragma: no cover - fallback is used only without NumPy
    np = None


GRAPH_TYPES = (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_RATIOS = (0.70, 0.10, 0.20)
DEFAULT_PATTERNS = ("graph_*.gpickle", "graph_*.pickle", "graph_*.pkl")

BLOCK_PATTERN = re.compile(
    r"(?P<entangler>ring_cz|line_cz|ring_cnot|line_cnot|none)-"
    r"(?P<rotation>rxryrz|rxry|rxrz|ryrz|none)-"
    r"p(?P<pre_h>[01])-q(?P<post_h>[01])-"
    r"(?P<order>ent_then_rot|rot_then_ent|h_ent_rot|rot_ent_h)-"
    r"s(?P<shift>\d+)"
)


@dataclass
class GraphSample:
    path: Path
    relative_path: str
    graph: nx.Graph
    metadata: dict[str, Any]
    tokens: set[str] = field(default_factory=set)
    structural_hash: str = ""
    numeric_values: dict[str, float] = field(default_factory=dict)

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def parse_jsonish(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception:
            return value


def scalar_text(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        if math.isfinite(value):
            return format(value, ".12g")
        return str(value)
    if isinstance(value, (str, int)):
        return str(value).strip().replace(" ", "_")
    return json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"))


def nested_get(mapping: Mapping[str, Any], path: str) -> Any:
    current: Any = mapping
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def graph_metadata(graph: nx.Graph) -> dict[str, Any]:
    raw = graph.graph.get("metadata", graph.graph)
    return dict(raw) if isinstance(raw, Mapping) else {}


def extract_one_graph(obj: Any, path: Path) -> nx.Graph:
    if isinstance(obj, GRAPH_TYPES):
        return obj
    if isinstance(obj, Mapping):
        for key in ("graph", "networkx_graph"):
            value = obj.get(key)
            if isinstance(value, GRAPH_TYPES):
                return value
    raise ValueError(
        f"{path} does not contain one NetworkX graph. "
        "Use individual graph_XXXX.gpickle files rather than all_graphs.pkl."
    )


def discover_graph_paths(
    source: Path,
    patterns: Sequence[str],
    output: Path | None,
) -> list[Path]:
    if not source.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {source}")

    output_resolved = output.resolve() if output is not None and output.exists() else None
    found: dict[Path, None] = {}
    for pattern in patterns:
        for path in source.rglob(pattern):
            if not path.is_file():
                continue
            if path.name == "all_graphs.pkl":
                continue
            if output_resolved is not None:
                try:
                    path.resolve().relative_to(output_resolved)
                    continue
                except ValueError:
                    pass
            found[path] = None
    paths = sorted(found)
    if not paths:
        raise FileNotFoundError(
            f"No graph files were found below {source} using patterns {list(patterns)}."
        )
    return paths


# ---------------------------------------------------------------------------
# Feature extraction for balanced splitting
# ---------------------------------------------------------------------------


def normalize_block(block: Any) -> dict[str, Any] | None:
    block = parse_jsonish(block)
    if isinstance(block, Mapping):
        return {
            "entangler": block.get("entangler", "none"),
            "rotation": block.get("rotation", "none"),
            "pre_h": bool(block.get("pre_h", False)),
            "post_h": bool(block.get("post_h", False)),
            "order": block.get("order", "ent_then_rot"),
            "shift": int(block.get("shift", 0)),
        }
    if isinstance(block, (list, tuple)) and len(block) >= 6:
        return {
            "entangler": block[0],
            "rotation": block[1],
            "pre_h": bool(block[2]),
            "post_h": bool(block[3]),
            "order": block[4],
            "shift": int(block[5]),
        }
    return None


def blocks_from_architecture_name(name: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for match in BLOCK_PATTERN.finditer(name):
        blocks.append(
            {
                "entangler": match.group("entangler"),
                "rotation": match.group("rotation"),
                "pre_h": match.group("pre_h") == "1",
                "post_h": match.group("post_h") == "1",
                "order": match.group("order"),
                "shift": int(match.group("shift")),
            }
        )
    return blocks


def architecture_blocks(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_blocks = metadata.get("blocks")
    if raw_blocks is not None:
        parsed = parse_jsonish(raw_blocks)
        if isinstance(parsed, (list, tuple)):
            blocks = [normalize_block(block) for block in parsed]
            valid = [block for block in blocks if block is not None]
            if valid:
                return valid

    name = str(metadata.get("architecture_name", ""))
    if name:
        blocks = blocks_from_architecture_name(name)
        if blocks:
            return blocks
    return []


def add_block_tokens(tokens: set[str], blocks: Sequence[Mapping[str, Any]]) -> None:
    if not blocks:
        return
    tokens.add(f"architecture:block_count={len(blocks)}")
    value_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for index, block in enumerate(blocks):
        values = {
            "entangler": scalar_text(block.get("entangler", "none")),
            "rotation": scalar_text(block.get("rotation", "none")),
            "pre_h": scalar_text(bool(block.get("pre_h", False))),
            "post_h": scalar_text(bool(block.get("post_h", False))),
            "order": scalar_text(block.get("order", "ent_then_rot")),
            "shift": scalar_text(int(block.get("shift", 0))),
        }
        for field_name, value in values.items():
            tokens.add(f"choice:{field_name}={value}")
            tokens.add(f"block:{index}:{field_name}={value}")
            value_counts[field_name][value] += 1

        tokens.add(
            "choice:entangler_rotation="
            f"{values['entangler']}|{values['rotation']}"
        )
        tokens.add(
            f"block:{index}:signature="
            f"{values['entangler']}|{values['rotation']}|"
            f"p{values['pre_h']}|q{values['post_h']}|"
            f"{values['order']}|s{values['shift']}"
        )

    for field_name, counter in value_counts.items():
        for value, count in counter.items():
            tokens.add(f"count:{field_name}:{value}={count}")


def add_event_tokens(tokens: set[str], metadata: Mapping[str, Any], graph: nx.Graph) -> None:
    events = metadata.get("circuit_events")
    if not isinstance(events, list):
        events = []
        for node, attrs in graph.nodes(data=True):
            if attrs.get("node_type") != "gate":
                continue
            events.append(
                {
                    "gate_id": attrs.get("gate_id", attrs.get("sequence_index", node)),
                    "gate_type": attrs.get("gate_type", "unknown"),
                    "qubits": attrs.get("qubits", []),
                    "block_index": attrs.get("block_index", 0),
                    "layer_index": attrs.get("layer_index", attrs.get("sequence_index", 0)),
                }
            )

    def event_order(event: Mapping[str, Any]) -> tuple[int, int]:
        return (
            int(event.get("layer_index", event.get("gate_id", 0)) or 0),
            int(event.get("gate_id", 0) or 0),
        )

    events = sorted(
        [event for event in events if isinstance(event, Mapping)],
        key=event_order,
    )
    gate_counts: Counter[str] = Counter()
    block_sequences: dict[int, list[str]] = defaultdict(list)
    for event in events:
        gate_type = str(event.get("gate_type", "unknown")).upper()
        gate_counts[gate_type] += 1
        block_index = int(event.get("block_index", 0) or 0)
        block_sequences[block_index].append(gate_type)

    for gate_type, count in gate_counts.items():
        tokens.add(f"gate:present={gate_type}")
        tokens.add(f"gate:count:{gate_type}={count}")
    for block_index, sequence in block_sequences.items():
        sequence_text = ",".join(sequence)
        tokens.add(f"gate:block:{block_index}:sequence={sequence_text}")
        for gate_type, count in Counter(sequence).items():
            tokens.add(f"gate:block:{block_index}:{gate_type}={count}")


def structural_hash(metadata: Mapping[str, Any], graph: nx.Graph) -> str:
    blocks = architecture_blocks(metadata)
    if blocks:
        payload: Any = {"blocks": blocks, "n_qubits": metadata.get("n_qubits", metadata.get("num_qubits"))}
    else:
        events = metadata.get("circuit_events")
        if not isinstance(events, list):
            events = []
            for node, attrs in graph.nodes(data=True):
                if attrs.get("node_type") == "gate":
                    events.append(
                        {
                            "gate_type": attrs.get("gate_type"),
                            "qubits": attrs.get("qubits"),
                            "block_index": attrs.get("block_index"),
                            "layer_index": attrs.get("layer_index"),
                        }
                    )
        canonical_events = []
        for event in events:
            if not isinstance(event, Mapping):
                continue
            canonical_events.append(
                {
                    "gate_type": event.get("gate_type"),
                    "qubits": list(event.get("qubits", [])),
                    "block_index": event.get("block_index"),
                    "layer_index": event.get("layer_index"),
                }
            )
        payload = {
            "events": canonical_events,
            "n_qubits": metadata.get("n_qubits", metadata.get("num_qubits")),
        }
    encoded = json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def sample_tokens(
    graph: nx.Graph,
    metadata: Mapping[str, Any],
    extra_metadata_fields: Sequence[str],
) -> tuple[set[str], dict[str, float]]:
    tokens: set[str] = set()

    default_fields = (
        "n_qubits",
        "num_qubits",
        "depth",
        "hamiltonian_family",
        "hamiltonian.family",
        "mode",
        "backend",
        "num_restarts",
    )
    for field_name in (*default_fields, *extra_metadata_fields):
        value = nested_get(metadata, field_name)
        if value is None:
            continue
        # n_qubits and num_qubits are aliases; use one canonical token.
        canonical_name = "num_qubits" if field_name in {"n_qubits", "num_qubits"} else field_name
        tokens.add(f"meta:{canonical_name}={scalar_text(value)}")

    blocks = architecture_blocks(metadata)
    add_block_tokens(tokens, blocks)
    add_event_tokens(tokens, metadata, graph)

    genome = parse_jsonish(metadata.get("genome"))
    if isinstance(genome, (list, tuple)):
        for index, value in enumerate(genome):
            tokens.add(f"genome:{index}={scalar_text(value)}")

    for field_name in (
        "num_gates",
        "num_single_qubit_gates",
        "num_two_qubit_gates",
    ):
        value = metadata.get(field_name)
        if value is not None:
            tokens.add(f"meta:{field_name}={scalar_text(value)}")

    numeric: dict[str, float] = {}
    for field_name in (
        "best_energy",
        "mean_best_energy",
        "proxy_score",
        "num_gates",
        "num_single_qubit_gates",
        "num_two_qubit_gates",
    ):
        value = safe_float(metadata.get(field_name))
        if value is not None:
            numeric[field_name] = value

    return tokens, numeric


def load_samples(
    source: Path,
    paths: Sequence[Path],
    extra_metadata_fields: Sequence[str],
) -> list[GraphSample]:
    samples: list[GraphSample] = []
    for index, path in enumerate(paths):
        with path.open("rb") as handle:
            graph = extract_one_graph(pickle.load(handle), path)
        metadata = graph_metadata(graph)
        tokens, numeric = sample_tokens(graph, metadata, extra_metadata_fields)
        samples.append(
            GraphSample(
                path=path,
                relative_path=path.relative_to(source).as_posix(),
                graph=graph,
                metadata=metadata,
                tokens=tokens,
                structural_hash=structural_hash(metadata, graph),
                numeric_values=numeric,
            )
        )
        if (index + 1) % 250 == 0 or index == len(paths) - 1:
            print(f"Loaded {index + 1}/{len(paths)} graphs", file=sys.stderr)
    return samples


def quantile_edges(values: Sequence[float], bins: int) -> list[float]:
    if not values or bins <= 1:
        return []
    unique = sorted(set(values))
    if len(unique) <= 1:
        return []
    effective_bins = min(bins, len(unique))
    if np is not None:
        raw = np.quantile(
            np.asarray(values, dtype=float),
            np.linspace(0.0, 1.0, effective_bins + 1),
        ).tolist()
    else:  # simple nearest-rank fallback
        ordered = sorted(values)
        raw = []
        for index in range(effective_bins + 1):
            position = round(index * (len(ordered) - 1) / effective_bins)
            raw.append(float(ordered[position]))
    # Internal boundaries only; duplicates are removed.
    edges: list[float] = []
    for value in raw[1:-1]:
        number = float(value)
        if not edges or not math.isclose(number, edges[-1], rel_tol=0.0, abs_tol=1e-15):
            edges.append(number)
    return edges


def bin_index(value: float, edges: Sequence[float]) -> int:
    index = 0
    for edge in edges:
        if value > edge or math.isclose(value, edge, rel_tol=0.0, abs_tol=1e-15):
            index += 1
        else:
            break
    return index


def add_numeric_bin_tokens(samples: Sequence[GraphSample], bins: int) -> dict[str, list[float]]:
    fields = sorted({field for sample in samples for field in sample.numeric_values})
    boundaries: dict[str, list[float]] = {}
    for field_name in fields:
        values = [
            sample.numeric_values[field_name]
            for sample in samples
            if field_name in sample.numeric_values
        ]
        edges = quantile_edges(values, bins)
        boundaries[field_name] = edges
        for sample in samples:
            if field_name in sample.numeric_values:
                index = bin_index(sample.numeric_values[field_name], edges)
                sample.tokens.add(f"bin:{field_name}=q{index}")
    return boundaries


# ---------------------------------------------------------------------------
# Balanced randomized search
# ---------------------------------------------------------------------------


def normalize_ratios(ratios: Sequence[float]) -> tuple[float, float, float]:
    if len(ratios) != 3:
        raise ValueError("Exactly three ratios are required: train validation test.")
    if any(value < 0 for value in ratios):
        raise ValueError("Split ratios cannot be negative.")
    total = float(sum(ratios))
    if total <= 0:
        raise ValueError("Split ratios must have a positive sum.")
    normalized = tuple(float(value) / total for value in ratios)
    return normalized  # type: ignore[return-value]


def exact_target_counts(n_items: int, ratios: Sequence[float]) -> dict[str, int]:
    raw = [n_items * ratio for ratio in ratios]
    counts = [int(math.floor(value)) for value in raw]
    remainder = n_items - sum(counts)
    order = sorted(
        range(3),
        key=lambda index: (raw[index] - counts[index], ratios[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1
    return dict(zip(SPLIT_NAMES, counts))


def token_weight(token: str) -> float:
    if token.startswith("choice:"):
        return 3.0
    if token.startswith("block:"):
        return 2.5
    if token.startswith("count:"):
        return 2.0
    if token.startswith("genome:"):
        return 2.0
    if token.startswith("gate:block:"):
        return 1.8
    if token.startswith("gate:"):
        return 1.5
    if token.startswith("bin:"):
        return 1.4
    if token.startswith("meta:"):
        return 1.2
    return 1.0


def count_tokens(samples: Sequence[GraphSample]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sample in samples:
        counts.update(sample.tokens)
    return counts


def assignment_counts(
    samples: Sequence[GraphSample],
    assignments: Sequence[int],
) -> list[Counter[str]]:
    counters = [Counter(), Counter(), Counter()]
    for sample, split_index in zip(samples, assignments):
        counters[split_index].update(sample.tokens)
    return counters


def split_score(
    token_totals: Mapping[str, int],
    counters: Sequence[Mapping[str, int]],
    ratios: Sequence[float],
) -> float:
    score = 0.0
    for token, total in token_totals.items():
        if total <= 1:
            continue
        weight = token_weight(token)
        for split_index, ratio in enumerate(ratios):
            expected = total * ratio
            actual = counters[split_index].get(token, 0)
            # Scale by sqrt(expected) to avoid letting very frequent features
            # completely overwhelm meaningful rare architecture choices.
            score += weight * abs(actual - expected) / math.sqrt(max(expected, 1.0))
            # A category should appear in a subset once its expected count is at
            # least one.  Missing such coverage receives a strong penalty.
            if expected >= 1.0 and actual == 0:
                score += weight * 25.0
    return score


def token_component_score(
    token: str,
    total: int,
    counts: Sequence[int],
    ratios: Sequence[float],
) -> float:
    """Return the contribution of one token to the global balance score."""
    if total <= 1:
        return 0.0
    weight = token_weight(token)
    score = 0.0
    for split_index, ratio in enumerate(ratios):
        expected = total * ratio
        actual = counts[split_index]
        score += weight * abs(actual - expected) / math.sqrt(max(expected, 1.0))
        if expected >= 1.0 and actual == 0:
            score += weight * 25.0
    return score


def swap_delta(
    first_index: int,
    second_index: int,
    samples: Sequence[GraphSample],
    assignments: Sequence[int],
    counters: Sequence[Mapping[str, int]],
    token_totals: Mapping[str, int],
    ratios: Sequence[float],
) -> float:
    """Score change caused by swapping two samples from different splits."""
    first_split = assignments[first_index]
    second_split = assignments[second_index]
    if first_split == second_split:
        return 0.0

    first_tokens = samples[first_index].tokens
    second_tokens = samples[second_index].tokens
    affected = first_tokens.symmetric_difference(second_tokens)
    before = 0.0
    after = 0.0
    for token in affected:
        total = token_totals[token]
        old_counts = [int(counters[index].get(token, 0)) for index in range(3)]
        new_counts = old_counts.copy()
        if token in first_tokens:
            new_counts[first_split] -= 1
            new_counts[second_split] += 1
        else:
            new_counts[second_split] -= 1
            new_counts[first_split] += 1
        before += token_component_score(token, total, old_counts, ratios)
        after += token_component_score(token, total, new_counts, ratios)
    return after - before


def apply_swap(
    first_index: int,
    second_index: int,
    samples: Sequence[GraphSample],
    assignments: list[int],
    counters: Sequence[Counter[str]],
) -> None:
    first_split = assignments[first_index]
    second_split = assignments[second_index]
    if first_split == second_split:
        return

    first_only = samples[first_index].tokens - samples[second_index].tokens
    second_only = samples[second_index].tokens - samples[first_index].tokens
    for token in first_only:
        counters[first_split][token] -= 1
        counters[second_split][token] += 1
    for token in second_only:
        counters[second_split][token] -= 1
        counters[first_split][token] += 1
    assignments[first_index], assignments[second_index] = second_split, first_split


def refine_with_swaps(
    samples: Sequence[GraphSample],
    assignments: list[int],
    counters: list[Counter[str]],
    token_totals: Mapping[str, int],
    ratios: Sequence[float],
    seed: int,
    swap_steps: int,
) -> tuple[list[int], list[Counter[str]], float, int]:
    """Improve the selected exact-size split using pairwise swaps."""
    rng = random.Random(seed)
    accepted = 0

    # Explicitly repair missing category coverage whenever a beneficial swap
    # exists. Split sizes remain unchanged because every operation is a swap.
    for _ in range(max(1, len(token_totals) * 2)):
        missing: list[tuple[str, int]] = []
        for token, total in token_totals.items():
            if total <= 1:
                continue
            for split_index, ratio in enumerate(ratios):
                if total * ratio >= 1.0 and counters[split_index].get(token, 0) == 0:
                    missing.append((token, split_index))
        if not missing:
            break
        rng.shuffle(missing)
        repaired = False
        for token, target_split in missing:
            donors = [
                index
                for index, sample in enumerate(samples)
                if token in sample.tokens and assignments[index] != target_split
            ]
            recipients = [
                index
                for index in range(len(samples))
                if assignments[index] == target_split
            ]
            rng.shuffle(donors)
            rng.shuffle(recipients)
            best_pair: tuple[int, int] | None = None
            best_delta = float("inf")
            for donor in donors:
                for recipient in recipients:
                    delta = swap_delta(
                        donor,
                        recipient,
                        samples,
                        assignments,
                        counters,
                        token_totals,
                        ratios,
                    )
                    if delta < best_delta:
                        best_delta = delta
                        best_pair = (donor, recipient)
            if best_pair is not None and best_delta < -1e-12:
                apply_swap(*best_pair, samples, assignments, counters)
                accepted += 1
                repaired = True
                break
        if not repaired:
            break

    # Randomized hill climbing for general distribution improvement.
    for _ in range(max(0, swap_steps)):
        first = rng.randrange(len(samples))
        second = rng.randrange(len(samples))
        if assignments[first] == assignments[second]:
            continue
        delta = swap_delta(
            first,
            second,
            samples,
            assignments,
            counters,
            token_totals,
            ratios,
        )
        if delta < -1e-12:
            apply_swap(first, second, samples, assignments, counters)
            accepted += 1

    score = split_score(token_totals, counters, ratios)
    return assignments, counters, score, accepted


def greedy_candidate(
    samples: Sequence[GraphSample],
    token_totals: Mapping[str, int],
    targets: Mapping[str, int],
    ratios: Sequence[float],
    trial_seed: int,
) -> list[int]:
    rng = random.Random(trial_seed)
    split_targets = [targets[name] for name in SPLIT_NAMES]
    remaining = split_targets.copy()
    counters = [Counter(), Counter(), Counter()]
    assignments = [-1] * len(samples)

    rarity: list[float] = []
    for sample in samples:
        rarity.append(
            sum(
                token_weight(token) / math.sqrt(max(token_totals[token], 1))
                for token in sample.tokens
            )
        )

    order = list(range(len(samples)))
    rng.shuffle(order)
    order.sort(key=lambda index: rarity[index], reverse=True)

    for item_index in order:
        sample = samples[item_index]
        choices: list[tuple[float, int]] = []
        for split_index in range(3):
            if remaining[split_index] <= 0:
                continue
            utility = 0.0
            for token in sample.tokens:
                total = token_totals[token]
                expected = total * ratios[split_index]
                actual = counters[split_index][token]
                deficit = expected - actual
                weight = token_weight(token)
                utility += weight * deficit / max(expected, 1.0)
                if expected >= 1.0 and actual == 0:
                    utility += weight * 2.5
                if deficit < 0:
                    utility += weight * 0.25 * deficit / max(expected, 1.0)

            # Keep enough room in every split while permitting token balance to
            # decide most assignments.
            target = max(split_targets[split_index], 1)
            utility += 0.35 * remaining[split_index] / target
            utility += rng.random() * 1e-8
            choices.append((utility, split_index))

        if not choices:
            raise RuntimeError("No split has remaining capacity.")
        _, selected = max(choices)
        assignments[item_index] = selected
        remaining[selected] -= 1
        counters[selected].update(sample.tokens)

    if any(value != 0 for value in remaining):
        raise RuntimeError(f"Internal allocation error; remaining capacities: {remaining}")
    return assignments


def search_best_split(
    samples: Sequence[GraphSample],
    ratios: Sequence[float],
    targets: Mapping[str, int],
    seed: int,
    trials: int,
) -> tuple[list[int], float, Counter[str], list[Counter[str]]]:
    if trials <= 0:
        raise ValueError("--trials must be positive.")

    token_totals = count_tokens(samples)
    best_assignments: list[int] | None = None
    best_score = float("inf")
    best_counters: list[Counter[str]] | None = None

    for trial in range(trials):
        assignments = greedy_candidate(
            samples=samples,
            token_totals=token_totals,
            targets=targets,
            ratios=ratios,
            trial_seed=seed + trial * 1_000_003,
        )
        counters = assignment_counts(samples, assignments)
        score = split_score(token_totals, counters, ratios)
        if score < best_score:
            best_score = score
            best_assignments = assignments
            best_counters = counters
        if (trial + 1) % max(1, min(50, trials)) == 0 or trial == trials - 1:
            print(
                f"Evaluated {trial + 1}/{trials} candidate splits; "
                f"best balance score={best_score:.6f}",
                file=sys.stderr,
            )

    assert best_assignments is not None and best_counters is not None
    return best_assignments, best_score, token_totals, best_counters


# ---------------------------------------------------------------------------
# Output files and reports
# ---------------------------------------------------------------------------


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists():
        if not overwrite:
            if any(output.iterdir()):
                raise FileExistsError(
                    f"Output folder is not empty: {output}. Use --overwrite to replace it."
                )
        else:
            shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


def transfer_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "hardlink":
        os.link(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    else:
        raise ValueError(f"Unsupported transfer mode: {mode}")


def sample_identifiers(sample: GraphSample) -> set[str]:
    identifiers = {
        sample.filename,
        sample.stem,
        sample.relative_path,
        str(sample.metadata.get("architecture_id", "")),
        str(sample.metadata.get("architecture_name", "")),
        str(sample.metadata.get("hamiltonian_family", "")),
    }
    hamiltonian = sample.metadata.get("hamiltonian")
    if isinstance(hamiltonian, Mapping):
        identifiers.add(str(hamiltonian.get("family", "")))
    return {value for value in identifiers if value and value not in {"None", "unknown"}}


def subset_sidecar(sidecar: Mapping[str, Any], samples: Sequence[GraphSample]) -> tuple[dict[str, Any], str]:
    graph_map = sidecar.get("graphs")
    if not isinstance(graph_map, Mapping):
        return copy.deepcopy(dict(sidecar)), "copied_full_no_graphs_map"

    top_level = {key: copy.deepcopy(value) for key, value in sidecar.items() if key != "graphs"}
    if "default" in graph_map:
        top_level["graphs"] = {"default": copy.deepcopy(graph_map["default"])}
        return top_level, "shared_default"

    identifiers: set[str] = set()
    for sample in samples:
        identifiers.update(sample_identifiers(sample))
    selected = {
        str(key): copy.deepcopy(value)
        for key, value in graph_map.items()
        if str(key) in identifiers
    }
    if selected:
        top_level["graphs"] = selected
        return top_level, "subset_by_graph_identifier"

    # A single family-keyed Hamiltonian is also shared across the dataset.
    if len(graph_map) == 1:
        top_level["graphs"] = copy.deepcopy(dict(graph_map))
        return top_level, "shared_single_entry"

    top_level["graphs"] = copy.deepcopy(dict(graph_map))
    return top_level, "copied_full_no_matching_keys"


def write_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(payload), indent=indent, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def build_manifest_row(sample: GraphSample, split_name: str) -> dict[str, Any]:
    return {
        "split": split_name,
        "source_relative_path": sample.relative_path,
        "filename": sample.filename,
        "architecture_id": sample.metadata.get("architecture_id"),
        "architecture_name": sample.metadata.get("architecture_name"),
        "depth": sample.metadata.get("depth"),
        "num_qubits": sample.metadata.get("num_qubits", sample.metadata.get("n_qubits")),
        "num_gates": sample.metadata.get("num_gates"),
        "best_energy": sample.metadata.get("best_energy"),
        "proxy_score": sample.metadata.get("proxy_score"),
        "structural_hash": sample.structural_hash,
    }


def write_assignments_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "split",
        "source_relative_path",
        "filename",
        "architecture_id",
        "architecture_name",
        "depth",
        "num_qubits",
        "num_gates",
        "best_energy",
        "proxy_score",
        "structural_hash",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_balance_report(
    samples: Sequence[GraphSample],
    assignments: Sequence[int],
    ratios: Sequence[float],
    targets: Mapping[str, int],
    score: float,
    token_totals: Mapping[str, int],
    counters: Sequence[Mapping[str, int]],
    seed: int,
    trials: int,
    quantile_boundaries: Mapping[str, Sequence[float]],
    accepted_swaps: int,
) -> dict[str, Any]:
    actual = Counter(SPLIT_NAMES[index] for index in assignments)
    feature_rows: list[dict[str, Any]] = []
    coverage_warnings: list[dict[str, Any]] = []

    for token in sorted(token_totals):
        total = token_totals[token]
        row: dict[str, Any] = {"feature": token, "global_count": total}
        missing: list[str] = []
        for split_index, split_name in enumerate(SPLIT_NAMES):
            expected = total * ratios[split_index]
            observed = int(counters[split_index].get(token, 0))
            row[f"{split_name}_expected"] = expected
            row[f"{split_name}_count"] = observed
            if expected >= 1.0 and observed == 0:
                missing.append(split_name)
        feature_rows.append(row)
        if missing:
            coverage_warnings.append(
                {
                    "feature": token,
                    "global_count": total,
                    "missing_splits": missing,
                    "reason": (
                        "Expected at least one occurrence under the requested ratios, "
                        "but the selected exact-size split could not place one there."
                    ),
                }
            )

    grouped_hashes: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        grouped_hashes[sample.structural_hash].append(index)
    duplicate_groups = [
        {
            "structural_hash": digest,
            "count": len(indices),
            "files": [samples[index].relative_path for index in indices],
        }
        for digest, indices in grouped_hashes.items()
        if len(indices) > 1
    ]

    return {
        "strategy": "multi-feature greedy stratification with randomized restarts",
        "ratios": dict(zip(SPLIT_NAMES, ratios)),
        "target_counts": dict(targets),
        "actual_counts": {name: int(actual[name]) for name in SPLIT_NAMES},
        "seed": seed,
        "candidate_trials": trials,
        "accepted_refinement_swaps": accepted_swaps,
        "balance_score": score,
        "numeric_quantile_boundaries": {
            field: list(edges) for field, edges in quantile_boundaries.items()
        },
        "coverage_warning_count": len(coverage_warnings),
        "coverage_warnings": coverage_warnings,
        "feature_distribution": feature_rows,
        "duplicate_structure_group_count": len(duplicate_groups),
        "duplicate_structure_groups": duplicate_groups,
        "interpretation": (
            "Lower balance_score is better for the same dataset and feature extraction. "
            "A possibility occurring too few times cannot be represented in every split."
        ),
    }


def write_balance_csv(path: Path, report: Mapping[str, Any]) -> None:
    rows = report.get("feature_distribution", [])
    fieldnames = [
        "feature",
        "global_count",
        "train_expected",
        "train_count",
        "validation_expected",
        "validation_count",
        "test_expected",
        "test_count",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def write_packed_pickle(path: Path, samples: Sequence[GraphSample], split_name: str) -> None:
    payload = {
        "split": split_name,
        "n_graphs": len(samples),
        "networkx_graphs": [sample.graph for sample in samples],
        "source_relative_paths": [sample.relative_path for sample in samples],
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def materialize_split(
    source: Path,
    output: Path,
    samples: Sequence[GraphSample],
    assignments: Sequence[int],
    mode: str,
    sidecar_path: Path | None,
    write_packed: bool,
    dry_run: bool,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    split_samples: dict[str, list[GraphSample]] = {name: [] for name in SPLIT_NAMES}
    manifest_rows: list[dict[str, Any]] = []

    for sample, split_index in zip(samples, assignments):
        split_name = SPLIT_NAMES[split_index]
        split_samples[split_name].append(sample)
        manifest_rows.append(build_manifest_row(sample, split_name))
        if not dry_run:
            destination = output / split_name / sample.relative_path
            transfer_file(sample.path, destination, mode)

    sidecar_modes: dict[str, str] = {}
    sidecar: dict[str, Any] | None = None
    if sidecar_path is not None:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar, Mapping):
            raise ValueError("Hamiltonian sidecar must contain a JSON object.")
        if not dry_run:
            shutil.copy2(sidecar_path, output / "hamiltonian_sidecar.json")

    if not dry_run:
        for split_name in SPLIT_NAMES:
            rows = [row for row in manifest_rows if row["split"] == split_name]
            write_json(output / split_name / "manifest.json", rows)
            if write_packed:
                write_packed_pickle(
                    output / split_name / "all_graphs.pkl",
                    split_samples[split_name],
                    split_name,
                )
            if sidecar is not None:
                subset, subset_mode = subset_sidecar(sidecar, split_samples[split_name])
                sidecar_modes[split_name] = subset_mode
                write_json(output / split_name / "hamiltonian_sidecar.json", subset)

    return manifest_rows, sidecar_modes


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split QuantumDiffusionNAG hybrid graph files into balanced train, "
            "validation, and test folders."
        )
    )
    parser.add_argument("--source", required=True, type=Path, help="Folder containing graph files.")
    parser.add_argument("--output", required=True, type=Path, help="Destination split folder.")
    parser.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        metavar=("TRAIN", "VALIDATION", "TEST"),
        default=DEFAULT_RATIOS,
        help="Split ratios. Default: 0.70 0.10 0.20",
    )
    parser.add_argument(
        "--pattern",
        action="append",
        default=None,
        help=(
            "Recursive graph filename pattern. May be repeated. Defaults to "
            "graph_*.gpickle, graph_*.pickle, and graph_*.pkl."
        ),
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=100,
        help="Number of randomized candidate splits to evaluate. Default: 100",
    )
    parser.add_argument(
        "--swap-steps",
        type=int,
        default=20000,
        help=(
            "Random pairwise refinement attempts after candidate search. "
            "Split sizes remain exact. Default: 20000"
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed. Default: 42")
    parser.add_argument(
        "--quantile-bins",
        type=int,
        default=10,
        help="Bins used to balance energies, proxy scores, and gate counts. Default: 10",
    )
    parser.add_argument(
        "--stratify-metadata",
        action="append",
        default=[],
        metavar="FIELD",
        help="Additional metadata field or dotted path to balance. May be repeated.",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How graph files are placed in split folders. Default: copy",
    )
    parser.add_argument(
        "--sidecar",
        type=Path,
        default=None,
        help="Hamiltonian sidecar. Defaults to SOURCE/hamiltonian_sidecar.json when present.",
    )
    parser.add_argument(
        "--write-packed-pickle",
        action="store_true",
        help="Also write train/validation/test all_graphs.pkl files.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output folder.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and report the split without copying or linking files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    ratios = normalize_ratios(args.ratios)
    patterns = tuple(args.pattern or DEFAULT_PATTERNS)

    if source == output:
        raise ValueError("--source and --output must be different folders.")

    paths = discover_graph_paths(source, patterns, output)
    print(f"Discovered {len(paths)} graph files below: {source}", file=sys.stderr)
    samples = load_samples(source, paths, args.stratify_metadata)
    quantile_boundaries = add_numeric_bin_tokens(samples, args.quantile_bins)

    targets = exact_target_counts(len(samples), ratios)
    print(
        "Exact target counts: "
        + ", ".join(f"{name}={targets[name]}" for name in SPLIT_NAMES),
        file=sys.stderr,
    )

    assignments, score, token_totals, counters = search_best_split(
        samples=samples,
        ratios=ratios,
        targets=targets,
        seed=args.seed,
        trials=args.trials,
    )
    assignments, counters, score, accepted_swaps = refine_with_swaps(
        samples=samples,
        assignments=list(assignments),
        counters=list(counters),
        token_totals=token_totals,
        ratios=ratios,
        seed=args.seed + 9_999_991,
        swap_steps=args.swap_steps,
    )
    print(
        f"Accepted {accepted_swaps} refinement swaps; "
        f"refined balance score={score:.6f}",
        file=sys.stderr,
    )

    sidecar_path = args.sidecar
    if sidecar_path is None:
        candidate = source / "hamiltonian_sidecar.json"
        if candidate.exists():
            sidecar_path = candidate
    if sidecar_path is not None:
        sidecar_path = sidecar_path.expanduser().resolve()
        if not sidecar_path.is_file():
            raise FileNotFoundError(f"Hamiltonian sidecar does not exist: {sidecar_path}")

    if not args.dry_run:
        prepare_output(output, args.overwrite)

    manifest_rows, sidecar_modes = materialize_split(
        source=source,
        output=output,
        samples=samples,
        assignments=assignments,
        mode=args.mode,
        sidecar_path=sidecar_path,
        write_packed=args.write_packed_pickle,
        dry_run=args.dry_run,
    )

    report = build_balance_report(
        samples=samples,
        assignments=assignments,
        ratios=ratios,
        targets=targets,
        score=score,
        token_totals=token_totals,
        counters=counters,
        seed=args.seed,
        trials=args.trials,
        quantile_boundaries=quantile_boundaries,
        accepted_swaps=accepted_swaps,
    )
    report["source"] = str(source)
    report["output"] = str(output)
    report["file_transfer_mode"] = args.mode
    report["sidecar_source"] = str(sidecar_path) if sidecar_path else None
    report["sidecar_split_modes"] = sidecar_modes

    if not args.dry_run:
        write_json(output / "split_manifest.json", manifest_rows)
        write_assignments_csv(output / "split_assignments.csv", manifest_rows)
        write_json(output / "balance_report.json", report)
        write_balance_csv(output / "balance_report.csv", report)
        write_json(
            output / "split_config.json",
            {
                "source": str(source),
                "output": str(output),
                "ratios": dict(zip(SPLIT_NAMES, ratios)),
                "target_counts": targets,
                "seed": args.seed,
                "trials": args.trials,
                "swap_steps": args.swap_steps,
                "quantile_bins": args.quantile_bins,
                "patterns": patterns,
                "extra_metadata_fields": args.stratify_metadata,
                "mode": args.mode,
                "sidecar": str(sidecar_path) if sidecar_path else None,
            },
        )

    actual = Counter(SPLIT_NAMES[index] for index in assignments)
    print("\nSelected split")
    for name in SPLIT_NAMES:
        print(f"  {name:10s}: {actual[name]}")
    print(f"  balance score: {score:.6f}")
    print(f"  coverage warnings: {report['coverage_warning_count']}")
    print(f"  duplicate structural groups: {report['duplicate_structure_group_count']}")
    if args.dry_run:
        print("Dry run: no files were written.")
    else:
        print(f"Wrote split dataset to: {output}")
        print(f"Assignments: {output / 'split_assignments.csv'}")
        print(f"Balance report: {output / 'balance_report.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

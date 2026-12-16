#!/usr/bin/env python3
"""Create a Hamiltonian sidecar for the QuantumDiffusionNAG project.

Expected output schema
----------------------
{
  "graphs": {
    "default": {
      "num_qubits": 4,
      "terms": [
        {"coefficient": -2.1, "pauli": "XXII"},
        {"coefficient": 0.4, "pauli": "YYII"},
        {"coefficient": 3.0, "pauli": "ZZII"}
      ]
    }
  }
}

The script accepts:
* one NetworkX graph pickle;
* a directory containing graph pickles;
* a ZIP archive containing graph pickles; or
* all_graphs.pkl containing a NetworkX graph list.

Hamiltonian sources:
* --from-graph-metadata
* --xyz JX JY JZ
* --expression "-1.0 XXII + 0.5 IZZI"
* --hamiltonian-json hamiltonian.json

For the hybrid graphs created by tensor_to_graph_with_hamiltonian.py, metadata
may contain only coefficients such as {"J": [Jx, Jy, Jz]}. In that case use:

    --from-graph-metadata --metadata-model xyz --boundary open

This explicitly tells the program that J[0], J[1], and J[2] mean Jx, Jy, and
Jz. The program does not guess the physical model from energies.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import networkx as nx

GRAPH_SUFFIXES = {".gpickle", ".pickle", ".pkl"}
GRAPH_TYPES = (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)
VALID_PAULIS = frozenset("IXYZ")


@dataclass(frozen=True)
class GraphRecord:
    graph: nx.Graph
    source_name: str
    relative_path: str
    graph_index: int

    @property
    def metadata(self) -> dict[str, Any]:
        raw = self.graph.graph.get("metadata", self.graph.graph)
        return dict(raw) if isinstance(raw, Mapping) else {}


# ---------------------------------------------------------------------------
# Graph loading
# ---------------------------------------------------------------------------

def extract_graphs(obj: Any) -> list[nx.Graph]:
    """Extract NetworkX graphs from common pickle layouts."""
    if isinstance(obj, GRAPH_TYPES):
        return [obj]

    if isinstance(obj, (list, tuple)):
        graphs = [item for item in obj if isinstance(item, GRAPH_TYPES)]
        if graphs:
            return graphs

    if isinstance(obj, Mapping):
        for key in ("networkx_graphs", "graphs", "graph_list", "data"):
            value = obj.get(key)
            if isinstance(value, GRAPH_TYPES):
                return [value]
            if isinstance(value, (list, tuple)):
                graphs = [item for item in value if isinstance(item, GRAPH_TYPES)]
                if graphs:
                    return graphs

    raise ValueError(
        "Unsupported pickle structure. Expected a NetworkX graph, graph list, "
        "or a mapping containing networkx_graphs/graphs/graph_list/data."
    )


def records_from_bytes(payload: bytes, source_name: str, relative_path: str) -> list[GraphRecord]:
    graphs = extract_graphs(pickle.loads(payload))
    return [
        GraphRecord(
            graph=graph,
            source_name=source_name,
            relative_path=relative_path,
            graph_index=index,
        )
        for index, graph in enumerate(graphs)
    ]


def load_graph_records(source: Path) -> list[GraphRecord]:
    records: list[GraphRecord] = []

    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            members = sorted(
                name
                for name in archive.namelist()
                if not name.endswith("/")
                and PurePosixPath(name).suffix.lower() in GRAPH_SUFFIXES
            )
            if not members:
                raise FileNotFoundError(f"No graph pickle files found in {source}.")
            for member in members:
                records.extend(
                    records_from_bytes(
                        archive.read(member),
                        source_name=PurePosixPath(member).name,
                        relative_path=member,
                    )
                )

    elif source.is_dir():
        paths = sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in GRAPH_SUFFIXES
        )
        if not paths:
            raise FileNotFoundError(f"No graph pickle files found below {source}.")
        for path in paths:
            records.extend(
                records_from_bytes(
                    path.read_bytes(),
                    source_name=path.name,
                    relative_path=path.relative_to(source).as_posix(),
                )
            )

    elif source.is_file() and source.suffix.lower() in GRAPH_SUFFIXES:
        records.extend(
            records_from_bytes(
                source.read_bytes(),
                source_name=source.name,
                relative_path=source.name,
            )
        )
    else:
        raise FileNotFoundError(
            f"{source} is not a supported graph pickle, directory, or ZIP archive."
        )

    if not records:
        raise FileNotFoundError(f"No NetworkX graphs were found in {source}.")
    return records


def graph_num_qubits(record: GraphRecord) -> int:
    metadata = record.metadata
    for key in ("num_qubits", "n_qubits"):
        if key in metadata and metadata[key] is not None:
            value = int(metadata[key])
            if value > 0:
                return value

    indices: list[int] = []
    for node, attrs in record.graph.nodes(data=True):
        if attrs.get("node_type") != "qubit":
            continue
        if attrs.get("qubit_index") is not None:
            indices.append(int(attrs["qubit_index"]))
            continue
        match = re.fullmatch(r"q(\d+)", str(node))
        if match:
            indices.append(int(match.group(1)))

    if indices:
        return max(indices) + 1
    raise ValueError(
        f"Cannot determine the qubit count for {record.relative_path}"
        f"#{record.graph_index}."
    )


# ---------------------------------------------------------------------------
# Hamiltonian parsing and validation
# ---------------------------------------------------------------------------

def parse_expression(expression: str) -> list[dict[str, Any]]:
    """Parse an expression such as '-1.05 XX + 0.39 ZI - 0.18 YY'."""
    text = expression.replace("\n", " ").strip()
    if not text:
        raise ValueError("Hamiltonian expression is empty.")

    text = re.sub(r"(?<![eE])\s+-\s+", " + -", text)
    parts = [part.strip() for part in text.split("+") if part.strip()]
    pattern = re.compile(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s*\*?\s*([IXYZixyz]+)"
    )

    terms: list[dict[str, Any]] = []
    for part in parts:
        match = pattern.fullmatch(part)
        if not match:
            raise ValueError(f"Cannot parse Hamiltonian term: {part!r}.")
        terms.append(
            {
                "coefficient": float(match.group(1)),
                "pauli": match.group(2).upper(),
            }
        )
    return terms


def canonical_term(item: Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        coefficient = item.get("coefficient", item.get("coeff", item.get("weight")))
        pauli = item.get("pauli", item.get("pauli_string", item.get("operator")))
    elif isinstance(item, (list, tuple)) and len(item) == 2:
        coefficient, pauli = item
    else:
        raise ValueError(f"Unsupported Hamiltonian term: {item!r}.")

    if coefficient is None or pauli is None:
        raise ValueError(f"Hamiltonian term is missing coefficient or Pauli string: {item!r}.")

    value = float(coefficient)
    if not math.isfinite(value):
        raise ValueError(f"Hamiltonian coefficient must be finite: {coefficient!r}.")

    pauli_string = str(pauli).upper().replace(" ", "")
    if not pauli_string or not set(pauli_string).issubset(VALID_PAULIS):
        raise ValueError(f"Invalid Pauli string: {pauli_string!r}.")

    return {"coefficient": value, "pauli": pauli_string}


def normalize_hamiltonian(data: Any, expected_qubits: int | None = None) -> dict[str, Any]:
    """Normalize one Hamiltonian to QuantumDiffusionNAG's sidecar schema."""
    if isinstance(data, str):
        data = {"terms": parse_expression(data)}
    if not isinstance(data, Mapping):
        raise ValueError("Hamiltonian data must be an object or expression string.")

    # Accept a direct Hamiltonian, a wrapper under 'hamiltonian', or raw terms.
    if isinstance(data.get("hamiltonian"), Mapping):
        nested = dict(data["hamiltonian"])
        if "num_qubits" not in nested and data.get("num_qubits") is not None:
            nested["num_qubits"] = data["num_qubits"]
        data = nested

    raw_terms = data.get("terms")
    if raw_terms is None:
        raw_terms = data.get("pauli_terms", data.get("hamiltonian_terms"))
    if raw_terms is None:
        raise ValueError("Hamiltonian does not contain a terms list.")

    terms = [canonical_term(item) for item in raw_terms]
    explicit_nq = data.get("num_qubits", data.get("n_qubits"))
    inferred_nq = max((len(term["pauli"]) for term in terms), default=0)
    num_qubits = int(explicit_nq or expected_qubits or inferred_nq)

    if num_qubits <= 0:
        raise ValueError("Could not determine a positive num_qubits value.")
    if expected_qubits is not None and num_qubits != expected_qubits:
        raise ValueError(
            f"Hamiltonian has {num_qubits} qubits, but graph requires {expected_qubits}."
        )

    normalized: list[dict[str, Any]] = []
    for term in terms:
        pauli = term["pauli"]
        if len(pauli) > num_qubits:
            raise ValueError(
                f"Pauli string {pauli!r} exceeds num_qubits={num_qubits}."
            )
        normalized.append(
            {
                "coefficient": float(term["coefficient"]),
                "pauli": pauli.ljust(num_qubits, "I"),
            }
        )

    normalized = combine_terms(normalized)
    if not normalized:
        raise ValueError("Hamiltonian has no nonzero terms after normalization.")

    return {"num_qubits": num_qubits, "terms": normalized}


def combine_terms(terms: Sequence[Mapping[str, Any]], tolerance: float = 1e-15) -> list[dict[str, Any]]:
    totals: dict[str, float] = {}
    order: list[str] = []
    for term in terms:
        pauli = str(term["pauli"])
        if pauli not in totals:
            order.append(pauli)
            totals[pauli] = 0.0
        totals[pauli] += float(term["coefficient"])
    return [
        {"coefficient": totals[pauli], "pauli": pauli}
        for pauli in order
        if not math.isclose(totals[pauli], 0.0, abs_tol=tolerance)
    ]


def make_pauli_string(
    num_qubits: int,
    operators: Mapping[int, str],
    pauli_order: str,
) -> str:
    chars = ["I"] * num_qubits
    for qubit, symbol in operators.items():
        if qubit < 0 or qubit >= num_qubits:
            raise ValueError(f"Qubit index {qubit} is outside 0..{num_qubits - 1}.")
        position = qubit if pauli_order == "q0-left" else num_qubits - 1 - qubit
        chars[position] = symbol
    return "".join(chars)


def xyz_hamiltonian(
    num_qubits: int,
    jx: float,
    jy: float,
    jz: float,
    boundary: str,
    local_x: float,
    local_y: float,
    local_z: float,
    identity: float,
    pauli_order: str,
) -> dict[str, Any]:
    """Construct a nearest-neighbor XYZ Hamiltonian."""
    if boundary not in {"open", "periodic"}:
        raise ValueError("XYZ construction requires --boundary open or periodic.")

    pairs = [(q, q + 1) for q in range(num_qubits - 1)]
    if boundary == "periodic" and num_qubits > 2:
        pairs.append((num_qubits - 1, 0))

    terms: list[dict[str, Any]] = []

    def add(coefficient: float, operators: Mapping[int, str]) -> None:
        if math.isclose(float(coefficient), 0.0, abs_tol=1e-15):
            return
        terms.append(
            {
                "coefficient": float(coefficient),
                "pauli": make_pauli_string(num_qubits, operators, pauli_order),
            }
        )

    add(identity, {})
    for q0, q1 in pairs:
        add(jx, {q0: "X", q1: "X"})
        add(jy, {q0: "Y", q1: "Y"})
        add(jz, {q0: "Z", q1: "Z"})
    for q in range(num_qubits):
        add(local_x, {q: "X"})
        add(local_y, {q: "Y"})
        add(local_z, {q: "Z"})

    return normalize_hamiltonian(
        {"num_qubits": num_qubits, "terms": terms},
        expected_qubits=num_qubits,
    )


def coefficient_value(coefficients: Mapping[str, Any], *names: str) -> Any:
    lowered = {str(key).lower(): value for key, value in coefficients.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def hamiltonian_from_embedded_metadata(
    record: GraphRecord,
    metadata_model: str,
    boundary: str | None,
    local_x: float,
    local_y: float,
    local_z: float,
    identity: float,
    pauli_order: str,
) -> tuple[dict[str, Any], str]:
    """Read explicit terms or explicitly interpret embedded XYZ coefficients."""
    metadata = record.metadata
    num_qubits = graph_num_qubits(record)

    candidates = [
        metadata.get("hamiltonian"),
        metadata.get("hamiltonian_terms"),
        metadata.get("pauli_terms"),
    ]

    for value in candidates:
        if value is None:
            continue

        # First try explicit terms directly or inside the canonical wrapper.
        direct_candidates: list[Any] = [value]
        if isinstance(value, Mapping):
            if value.get("data") is not None:
                direct_candidates.append(value["data"])
            if value.get("expression"):
                direct_candidates.append(str(value["expression"]))

        for direct in direct_candidates:
            try:
                return normalize_hamiltonian(direct, num_qubits), "explicit embedded terms"
            except (TypeError, ValueError):
                pass

        if not isinstance(value, Mapping):
            continue

        coefficients = value.get("coefficients", {})
        if not isinstance(coefficients, Mapping):
            continue

        jx = coefficient_value(coefficients, "Jx", "J_x")
        jy = coefficient_value(coefficients, "Jy", "J_y")
        jz = coefficient_value(coefficients, "Jz", "J_z")

        if jx is not None and jy is not None and jz is not None:
            if boundary is None:
                raise ValueError(
                    "Embedded Jx/Jy/Jz coefficients were found, but the boundary "
                    "condition is missing. Add --boundary open or --boundary periodic."
                )
            return (
                xyz_hamiltonian(
                    num_qubits,
                    float(jx),
                    float(jy),
                    float(jz),
                    boundary,
                    local_x,
                    local_y,
                    local_z,
                    identity,
                    pauli_order,
                ),
                "embedded Jx/Jy/Jz coefficients",
            )

        vector = coefficient_value(coefficients, "J")
        if vector is not None:
            try:
                values = list(vector)
            except TypeError as exc:
                raise ValueError("Embedded coefficient J must be a three-value sequence.") from exc

            if len(values) != 3:
                raise ValueError(
                    f"Embedded J has {len(values)} values; XYZ requires exactly 3."
                )
            if metadata_model != "xyz":
                raise ValueError(
                    "The graph stores an unlabeled J=[..., ..., ...] vector. "
                    "Use --metadata-model xyz to explicitly interpret it as "
                    "[Jx, Jy, Jz]."
                )
            if boundary is None:
                raise ValueError(
                    "XYZ interpretation requires --boundary open or --boundary periodic."
                )
            return (
                xyz_hamiltonian(
                    num_qubits,
                    float(values[0]),
                    float(values[1]),
                    float(values[2]),
                    boundary,
                    local_x,
                    local_y,
                    local_z,
                    identity,
                    pauli_order,
                ),
                "embedded J vector interpreted as [Jx, Jy, Jz]",
            )

    raise ValueError(
        f"No usable Hamiltonian terms or coefficients were found in "
        f"{record.relative_path}#{record.graph_index}."
    )


def load_hamiltonian_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("Hamiltonian JSON must contain an object.")
    if "graphs" in data:
        raise ValueError(
            "--hamiltonian-json expects one Hamiltonian entry, not an existing full sidecar."
        )
    return dict(data)


# ---------------------------------------------------------------------------
# Sidecar construction
# ---------------------------------------------------------------------------

def key_for_record(record: GraphRecord, key_mode: str) -> str:
    metadata = record.metadata
    if key_mode == "default":
        return "default"
    if key_mode == "file":
        return record.source_name
    if key_mode == "stem":
        return Path(record.source_name).stem
    if key_mode == "relative":
        return record.relative_path
    if key_mode == "source-id":
        return f"{record.source_name}#{record.graph_index}"
    if key_mode == "architecture":
        value = metadata.get("architecture_name", metadata.get("architecture_id"))
        if value is None or str(value).strip() == "":
            raise ValueError(
                f"Architecture key is unavailable for {record.relative_path}."
            )
        return str(value)
    if key_mode == "family":
        value = metadata.get(
            "source_family",
            metadata.get("family", metadata.get("hamiltonian_family")),
        )
        if value is None or str(value).strip() in {"", "unknown", "None"}:
            raise ValueError(f"Family key is unavailable for {record.relative_path}.")
        return str(value)
    raise ValueError(f"Unsupported key mode: {key_mode}.")


def build_sidecar(
    records: Sequence[GraphRecord],
    key_mode: str,
    common_hamiltonian: dict[str, Any] | None,
    from_graph_metadata: bool,
    metadata_model: str,
    boundary: str | None,
    local_x: float,
    local_y: float,
    local_z: float,
    identity: float,
    pauli_order: str,
) -> tuple[dict[str, Any], list[str]]:
    if key_mode == "default":
        qubit_counts = {graph_num_qubits(record) for record in records}
        if len(qubit_counts) != 1:
            raise ValueError(
                "--key-mode default requires one shared qubit count. "
                f"Found {sorted(qubit_counts)}."
            )

    graph_map: dict[str, dict[str, Any]] = {}
    provenance: list[str] = []

    for record in records:
        num_qubits = graph_num_qubits(record)
        if from_graph_metadata:
            hamiltonian, source_description = hamiltonian_from_embedded_metadata(
                record=record,
                metadata_model=metadata_model,
                boundary=boundary,
                local_x=local_x,
                local_y=local_y,
                local_z=local_z,
                identity=identity,
                pauli_order=pauli_order,
            )
        else:
            if common_hamiltonian is None:
                raise ValueError("No Hamiltonian source was supplied.")
            hamiltonian = normalize_hamiltonian(common_hamiltonian, num_qubits)
            source_description = "command-line/common Hamiltonian"

        key = key_for_record(record, key_mode)
        existing = graph_map.get(key)
        if existing is not None and existing != hamiltonian:
            raise ValueError(
                f"Sidecar key {key!r} maps to different Hamiltonians. "
                "Use a more specific --key-mode."
            )
        graph_map[key] = hamiltonian
        provenance.append(
            f"{record.relative_path}#{record.graph_index}: {source_description}"
        )

    return {"graphs": dict(sorted(graph_map.items()))}, provenance


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a QuantumDiffusionNAG Hamiltonian sidecar JSON."
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--key-mode",
        choices=(
            "default",
            "file",
            "stem",
            "relative",
            "source-id",
            "architecture",
            "family",
        ),
        default="default",
    )

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--from-graph-metadata", action="store_true")
    source_group.add_argument("--hamiltonian-json", type=Path)
    source_group.add_argument("--expression")
    source_group.add_argument(
        "--xyz",
        nargs=3,
        type=float,
        metavar=("JX", "JY", "JZ"),
    )

    parser.add_argument(
        "--metadata-model",
        choices=("explicit", "xyz"),
        default="explicit",
        help=(
            "Use xyz only when an embedded J vector should be interpreted as "
            "[Jx, Jy, Jz]."
        ),
    )
    parser.add_argument("--boundary", choices=("open", "periodic"))
    parser.add_argument("--local-x", type=float, default=0.0)
    parser.add_argument("--local-y", type=float, default=0.0)
    parser.add_argument("--local-z", type=float, default=0.0)
    parser.add_argument("--identity", type=float, default=0.0)
    parser.add_argument(
        "--pauli-order",
        choices=("q0-left", "q0-right"),
        default="q0-left",
        help="Position of qubit 0 in each Pauli string.",
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    records = load_graph_records(args.source)
    qubit_counts = sorted({graph_num_qubits(record) for record in records})

    common_hamiltonian: dict[str, Any] | None = None
    if args.hamiltonian_json is not None:
        common_hamiltonian = load_hamiltonian_json(args.hamiltonian_json)
    elif args.expression is not None:
        common_hamiltonian = {"terms": parse_expression(args.expression)}
    elif args.xyz is not None:
        if args.boundary is None:
            raise ValueError("--xyz requires --boundary open or periodic.")
        if len(qubit_counts) != 1:
            raise ValueError(
                "--xyz requires one common qubit count; "
                f"found {qubit_counts}."
            )
        jx, jy, jz = args.xyz
        common_hamiltonian = xyz_hamiltonian(
            num_qubits=qubit_counts[0],
            jx=jx,
            jy=jy,
            jz=jz,
            boundary=args.boundary,
            local_x=args.local_x,
            local_y=args.local_y,
            local_z=args.local_z,
            identity=args.identity,
            pauli_order=args.pauli_order,
        )

    sidecar, provenance = build_sidecar(
        records=records,
        key_mode=args.key_mode,
        common_hamiltonian=common_hamiltonian,
        from_graph_metadata=args.from_graph_metadata,
        metadata_model=args.metadata_model,
        boundary=args.boundary,
        local_x=args.local_x,
        local_y=args.local_y,
        local_z=args.local_z,
        identity=args.identity,
        pauli_order=args.pauli_order,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(sidecar, indent=args.indent, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    term_counts = sorted(
        {len(hamiltonian["terms"]) for hamiltonian in sidecar["graphs"].values()}
    )
    print(f"Read {len(records)} graph(s) from: {args.source}")
    print(f"Detected qubit count(s): {qubit_counts}")
    print(f"Created {len(sidecar['graphs'])} sidecar key(s)")
    print(f"Hamiltonian term count(s): {term_counts}")
    for line in sorted(set(provenance)):
        print(f"Hamiltonian source: {line}")
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

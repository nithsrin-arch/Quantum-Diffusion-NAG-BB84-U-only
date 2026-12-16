from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .hamiltonian import Hamiltonian


REQUIRED_GUIDANCE_TERMS = (
    "predictor_guidance_scale",
    "gate_error_guidance_scale",
    "cfg_scale",
)


def hamiltonian_expression(hamiltonian: Hamiltonian) -> str:
    """Return a stable text representation suitable for prompt conditioning."""
    if not hamiltonian.terms:
        return "0"
    return " + ".join(
        f"{term.coefficient:.12g} {term.pauli}" for term in hamiltonian.terms
    ).replace(" + -", " - ")


def build_conditioning_prompt(
    hamiltonian: Hamiltonian | None,
    guidance_terms: Mapping[str, Any] | None = None,
    description: str | None = None,
) -> str:
    """Build the canonical text seen by OpenCLIP during training and inference."""
    sections = []
    if description:
        sections.append(description.strip())
    if hamiltonian is None:
        sections.append("Hamiltonian equation: unspecified")
    else:
        sections.append(f"Hamiltonian equation: {hamiltonian_expression(hamiltonian)}")
        sections.append(f"Number of qubits: {hamiltonian.num_qubits}")
    if guidance_terms:
        values = "; ".join(
            f"{name}={guidance_terms[name]}" for name in sorted(guidance_terms)
        )
        sections.append(f"Guidance terms: {values}")
    return ". ".join(section.rstrip(". ") for section in sections) + "."


@dataclass(frozen=True)
class PromptSpec:
    """Structured prompt: text conditioning plus exact numeric controls."""

    hamiltonian: Hamiltonian
    guidance_terms: dict[str, float]
    text: str
    description: str = ""

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> "PromptSpec":
        raw_hamiltonian = data.get("hamiltonian", data.get("hamiltonian_equation"))
        if raw_hamiltonian is None:
            raise ValueError(
                "Prompt requires 'hamiltonian' or 'hamiltonian_equation'."
            )
        num_qubits = data.get("num_qubits")
        hamiltonian = Hamiltonian.from_data(raw_hamiltonian, num_qubits=num_qubits)
        raw_guidance = data.get("guidance_terms")
        if not isinstance(raw_guidance, Mapping):
            raise ValueError("Prompt requires a 'guidance_terms' object.")
        missing = [name for name in REQUIRED_GUIDANCE_TERMS if name not in raw_guidance]
        if missing:
            raise ValueError(
                "Prompt guidance_terms is missing: " + ", ".join(missing)
            )
        guidance_terms = {str(key): float(value) for key, value in raw_guidance.items()}
        if not all(math.isfinite(value) for value in guidance_terms.values()):
            raise ValueError("All prompt guidance terms must be finite numbers.")
        if guidance_terms["predictor_guidance_scale"] < 0:
            raise ValueError("predictor_guidance_scale cannot be negative.")
        if guidance_terms["gate_error_guidance_scale"] < 0:
            raise ValueError("gate_error_guidance_scale cannot be negative.")
        if guidance_terms["cfg_scale"] < 0:
            raise ValueError("cfg_scale cannot be negative.")
        description = str(data.get("description", "")).strip()
        custom_text = str(data.get("text", "")).strip()
        prompt_description = ". ".join(
            value for value in (custom_text, description) if value
        )
        text = build_conditioning_prompt(
            hamiltonian, guidance_terms, prompt_description
        )
        return cls(hamiltonian, guidance_terms, text, prompt_description)

    @classmethod
    def load(cls, source: str | Path) -> "PromptSpec":
        """Load a JSON file, or parse an inline JSON object."""
        candidate = Path(source)
        try:
            is_file = candidate.is_file()
        except OSError:
            is_file = False
        if is_file:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        else:
            try:
                data = json.loads(str(source))
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Prompt must be a prompt JSON file or an inline JSON object."
                ) from error
        if not isinstance(data, Mapping):
            raise ValueError("Prompt JSON must contain an object.")
        return cls.from_data(data)


class OpenCLIPTextEncoder:
    """Frozen OpenCLIP text tower used outside the trainable denoiser checkpoint."""

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: torch.device | str,
    ) -> None:
        try:
            import open_clip
        except ImportError as error:
            raise ImportError(
                "OpenCLIP conditioning requires open-clip-torch. "
                "Install it with `pip install -r requirements.txt`."
            ) from error
        self.device = torch.device(device)
        self.model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        projection = getattr(self.model, "text_projection", None)
        if projection is None:
            raise ValueError(f"OpenCLIP model {model_name!r} has no text projection.")
        self.output_dim = int(
            projection.out_features
            if hasattr(projection, "out_features")
            else projection.shape[-1]
        )

    @torch.no_grad()
    def encode(self, prompts: Sequence[str]) -> torch.Tensor:
        if not prompts:
            raise ValueError("At least one conditioning prompt is required.")
        chunks: list[str] = []
        owners: list[int] = []
        for prompt_index, prompt in enumerate(prompts):
            words = prompt.split()
            prompt_chunks = [
                " ".join(words[start : start + 24])
                for start in range(0, max(1, len(words)), 24)
            ] or [""]
            chunks.extend(prompt_chunks)
            owners.extend([prompt_index] * len(prompt_chunks))
        tokens = self.tokenizer(chunks).to(self.device)
        chunk_embeddings = torch.nn.functional.normalize(
            self.model.encode_text(tokens).float(), dim=-1
        )
        pooled = torch.zeros(
            len(prompts), self.output_dim, device=self.device, dtype=chunk_embeddings.dtype
        )
        owner_tensor = torch.tensor(owners, device=self.device, dtype=torch.long)
        pooled.index_add_(0, owner_tensor, chunk_embeddings)
        counts = torch.bincount(owner_tensor, minlength=len(prompts)).unsqueeze(-1)
        return torch.nn.functional.normalize(pooled / counts.clamp(min=1), dim=-1)

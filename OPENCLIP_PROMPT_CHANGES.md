# OpenCLIP prompt-conditioning changes

This version was produced directly from
`Quantum-Diffusion-Nag-main-circular-diffusion.zip`.

## Prompt flow

1. `infer.py` accepts a user-authored instruction, Hamiltonian equation, and
   three guidance scales, either interactively, as CLI options, or in a JSON
   prompt file.
2. `quantum_diffusion/prompting.py` validates the values, constructs canonical
   text, and converts it to a frozen OpenCLIP embedding. Long equations are
   chunked and mean-pooled instead of being silently truncated.
3. `quantum_diffusion/models.py` projects that embedding into the denoiser and
   adds it to every circuit-slot representation.
4. `quantum_diffusion/diffusion.py` uses the text condition for training,
   condition dropout, classifier-free guidance, and every reverse step.
5. The exact numerical predictor, gate-error, and CFG scales are also passed to
   the sampler, so OpenCLIP is not used as an unreliable floating-point parser.

## Files changed

- `quantum_diffusion/prompting.py` (new)
- `quantum_diffusion/models.py`
- `quantum_diffusion/data.py`
- `quantum_diffusion/diffusion.py`
- `train_diffusion.py`
- `infer.py`
- `requirements.txt`
- `tests/test_pipeline.py`
- `examples/openclip_prompt.example.json` (new)
- `examples/hamiltonian_sidecar.example.json`
- `README.md`

Old diffusion checkpoints must be retrained because the conditioning weights
changed from a Pauli-set encoder to an OpenCLIP prompt projection.

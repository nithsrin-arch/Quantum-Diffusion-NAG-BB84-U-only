# Quantum DiffusionNAG

## BB84 U-only attack extension

This modified version also includes a BB84 individual-attack pipeline in which
only Eve's two-qubit unitary `U` is diffused. It includes an exact simulator,
dataset generator, edge-aware QBER/information GNN, U-only diffusion trainer,
and predictor-guided sampler. See [`BB84_ATTACK_GUIDE.md`](BB84_ATTACK_GUIDE.md)
for the model definition and complete training commands.

This project adapts the DiffusionNAG training/sampling pattern to quantum-circuit
generation and connects it to the supplied `quantum_circuit_gnn_plots_3`
checkpoint for predictor guidance.

## What is diffused

The learned state contains exactly four independent slot variables:

| Symbol | Tensor | Meaning |
|---|---|---|
| `Mi` | `CircuitState.active` | active/inactive gate slot |
| `Ci` | `CircuitState.gate` | H, RX, RY, RZ, CZ, or CNOT |
| `thetai` | `CircuitState.theta` | rotation angle |
| `Pi` | `CircuitState.placement` | one-qubit or ordered two-qubit placement |

The code never diffuses arity, layer, graph adjacency, gate counts, or depth.
`state_to_graph()` derives those fields and rebuilds `acts_on` and
`next_on_wire` edges. `repair_state()` enforces gate-dependent placements,
distinct control/target qubits, angle applicability, and `[-pi, pi]` wrapping.

The forward process uses absorbing masks for `M/C/P` and Gaussian DDPM noise for
`theta`. The score network has four output heads and is conditioned by a frozen
OpenCLIP text encoder. The prompt contains the Hamiltonian equation and guidance
terms; a trainable projection maps the OpenCLIP embedding into the denoiser.
Classifier-free condition dropout is used in training. In reverse diffusion,
the frozen supplied GNN adjusts soft logits and angles along the same trajectory;
it does not generate a second circuit.

## Important data note

The supplied `.gpickle` circuit files contain circuit graphs and energy labels,
but they do **not** contain Hamiltonian Pauli terms. Hamiltonian-conditioned
training therefore needs either:

1. `graph.graph["metadata"]["hamiltonian"]`, or
2. a sidecar JSON supplied with `--hamiltonians`.

Without either, training still works with a null Hamiltonian condition, but it
cannot learn Hamiltonian-specific generation. Use `--require-hamiltonian` to
fail fast instead. See `examples/hamiltonian_sidecar.example.json`.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

`train_diffusion.py` is the separate training entry point:

```bash
python train_diffusion.py \
  --train-data /path/to/quantum_circuit_gnn_plots_3/training_data/train \
  --hamiltonians examples/hamiltonian_sidecar.example.json \
  --require-hamiltonian \
  --max-qubits 8 \
  --max-slots 200 \
  --epochs 100 \
  --batch-size 8 \
  --openclip-model ViT-B-32 \
  --openclip-pretrained laion2b_s34b_b79k \
  --out-dir runs/diffusion
```

For a quick pipeline check:

```bash
python train_diffusion.py \
  --train-data /path/to/training_data/train \
  --max-qubits 8 --max-slots 32 --timesteps 10 \
  --hidden-dim 32 --layers 1 --heads 4 \
  --epochs 1 --batch-size 2 --limit 4 \
  --out-dir runs/smoke
```

Training outputs:

- `best_diffusion.pt`
- `history.csv`
- `training_graphs/initial_clean_graph.png`
- `training_graphs/final_reconstruction_epoch_XXXX.png`

The first is the initial graph requested for training; each reconstruction is
the score network's one-step `Z0` estimate from a randomly selected noisy
training time. This matches DDPM training (training does not run all reverse
steps for every batch).

## Test / inference

`test_diffusion.py` is the separate testing entry point (it delegates to the
full `infer.py` generation/evaluation pipeline):

```bash
python test_diffusion.py \
  --diffusion-checkpoint runs/diffusion/best_diffusion.pt \
  --prompt-file examples/openclip_prompt.example.json \
  --required-energy -1.85727503 \
  --num-candidates 8 \
  --angle-opt-steps 25 \
  --out-dir runs/h2_generated
```

You do not need a prompt file. To type your own values interactively, omit the
prompt-related options:

```bash
python infer.py \
  --diffusion-checkpoint runs/diffusion/best_diffusion.pt \
  --num-candidates 8 \
  --out-dir runs/my_generated_circuit
```

For a non-interactive run, enter your own prompt directly:

```bash
python infer.py \
  --diffusion-checkpoint runs/diffusion/best_diffusion.pt \
  --prompt "Generate a shallow, low-energy circuit" \
  --hamiltonian-equation "-1.05 II + 0.39 ZI - 0.18 XX" \
  --num-qubits 2 \
  --predictor-guidance-scale 0.03 \
  --gate-error-guidance-scale 0.0 \
  --cfg-scale 1.5
```

The equation is parsed deterministically for exact energy evaluation. The full
instruction, equation, qubit count, and guidance terms are also encoded by
OpenCLIP and condition every denoising step. Existing pre-OpenCLIP checkpoints
are incompatible and must be retrained.

If `--required-energy` is omitted, the code computes the exact ground energy
for Hamiltonians up to 12 qubits. Candidate ranking always uses the included
statevector evaluator, while the pretrained GNN is used for guidance and its
prediction is reported separately.

Inference outputs:

- `final_graph.gpickle`
- `final_graph.png`
- `result.json`

`result.json` contains the required energy, actual simulated circuit energy,
GNN-predicted energy, signed error, absolute error, all decoded slots, all
candidates, and the guidance trace.

## Verify

```bash
PYTHONPATH=. pytest -q
```

The tests cover derived graph construction, true energy evaluation, all four
denoising heads, and differentiable loading of the supplied frozen checkpoint.

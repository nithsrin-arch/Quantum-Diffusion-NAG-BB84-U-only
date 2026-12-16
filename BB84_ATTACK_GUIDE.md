# BB84 attack generation with U-only DiffusionNAG

This extension adapts the repository's predictor-guided diffusion pattern to a
simulated individual attack on BB84. It is intended for protocol analysis and
defensive research.

## Exact scope: only U is diffused

For each transmitted signal, Eve prepares one probe qubit in `|0>`, applies a
two-qubit unitary `U` to `(Alice signal, Eve probe)`, sends the signal to Bob,
and stores the probe until the basis is announced. The implementation keeps the
following values fixed:

- Alice's states: `|0>`, `|1>`, `|+>`, `|->`
- Eve's initial probe: `|0>`
- Bob's Z/X measurement bases and uniform bit/basis probabilities
- graph topology: the four computational basis states with all 16 directed
  matrix-element edges
- the selected physical channel type and strength during each sample

The only diffused variable is `U`. A valid `SU(2^(1+p))` matrix (`p` = number of
probe qubits) is obtained from `4^(1+p) - 1` real coordinates:

```text
U(u) = exp[-i/2 * sum_j u_j P_j]
```

where `P_j` are all `(1+p)`-qubit Pauli products except the identity. This
guarantees unitarity at training and inference; no post-hoc QR projection is
needed. With one probe (`p = 1`, the default) this is `SU(4)` with 15
coordinates; with two probes (`p = 2`) it is `SU(8)` with 63 coordinates.

The exact simulator reports **both** figures of merit used in the literature:

- sifted-key QBER at Bob;
- **Eve's Holevo information `chi`** (the *collective*-attack bound), basis-
  conditioned and averaged over Z and X;
- **Eve's Helstrom success probability `F_AE`** (the *individual*-attack
  headline, `1/2 + 1/4 ||rho_0 - rho_1||_1` per basis, averaged), which is the
  figure tabulated by the comparison paper;
- the final complex unitary.

Both figures are reported against their closed-form envelopes at the realized
QBER: `F_AE <= 1/2 + sqrt(Q(1-Q))` (saturable with a single probe) and
`chi <= h(Q)` (the collective ceiling). A single probe qubit can reach the
Helstrom envelope but **cannot** saturate `h(Q)`; adding a second probe
(`--probes 2`, `SU(8)`) is what closes that gap, and the generator reports the
achieved `chi` range so the improvement is measurable.

## Noise controls

Two different kinds of noise are deliberately separate:

1. **Physical channel noise** changes the BB84 labels and evaluation. Supported
   channels are `none`, `depolarizing`, `bit_flip`, `phase_flip`, and
   `amplitude_damping`. Amplitude damping is the non-unital relaxation channel
   `K0 = diag(1, sqrt(1-s))`, `K1 = sqrt(s) |0><1|`; like the others it acts on
   Bob's qubit *after* `U`, so it moves Bob's QBER while leaving Eve's state
   (and hence both of Eve's figures of merit) unchanged.
2. **Diffusion noise** corrupts the 15 coordinates of `U`. `gaussian` is the
   standard DDPM choice. Moment-matched `laplace` and `student_t` options are
   included for robustness experiments; their reverse process is heuristic
   because the usual DDPM posterior is derived for Gaussian noise.

Beta schedules are independently selectable as `linear`, `cosine`, or
`sigmoid`.

## Install and check

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest -q
```

## 1. Generate labeled attacks

The GNN must be trained before it can guide diffusion. Generate labels with the
exact density-matrix simulator:

```bash
python generate_bb84_dataset.py \
  --out-dir bb84_data \
  --samples 50000 \
  --probes 1 \
  --parameter-scale-min 0.0 \
  --parameter-scale-max 1.5 \
  --channel-types none,depolarizing,bit_flip,phase_flip,amplitude_damping \
  --max-channel-noise 0.08 \
  --device cpu
```

This creates `train.pt`, `validation.pt`, and `test.pt`, each carrying
`qber`, `eve_information` (Holevo `chi`), and `eve_helstrom` (`F_AE`) labels.
Start with 5,000 samples for a pipeline check; 50,000 or more is a better
starting point for a useful predictor. The generated split is deterministic for
a fixed `--seed`.

Pass `--probes 2` to generate `SU(8)` (two-probe) attacks instead; the whole
pipeline — dataset, GNN, diffusion, sampler — then adapts automatically because
the attack group is inferred from the coordinate count stored in the dataset
and travels inside each checkpoint's config. (Changing the probe count or the
channel set changes the tensor shapes, so train a fresh GNN and denoiser for
each configuration rather than reusing old checkpoints.)

## 2. Train the GNN predictor

```bash
python train_bb84_gnn.py \
  --data-dir bb84_data \
  --out-dir runs/bb84_gnn \
  --hidden-dim 128 \
  --layers 4 \
  --epochs 100 \
  --batch-size 128 \
  --learning-rate 0.0002 \
  --device cpu
```

The graph has one node per computational basis state (four for `SU(4)`, eight
for `SU(8)`; inferred from the dataset). Each edge holds the real part,
imaginary part, magnitude, and phase of one `U[target, source]` element.
Physical channel identity/strength are global features. The two sigmoid outputs
predict QBER and Eve information and are trained jointly with MSE.

Training outputs:

- `runs/bb84_gnn/best_bb84_gnn.pt`
- `runs/bb84_gnn/history.csv`

Monitor both validation MAEs. A practical checkpoint should have low error in
the low-QBER region, not merely low average error. If that region is weak,
generate more examples with smaller `--parameter-scale-max`, or merge an
extra low-scale dataset before training. Do not guide diffusion with a GNN that
has not been validated against the exact simulator.

## 3. Train U-only diffusion

Gaussian/cosine baseline:

```bash
python train_bb84_diffusion.py \
  --data-dir bb84_data \
  --out-dir runs/bb84_diffusion_gaussian \
  --timesteps 200 \
  --beta-schedule cosine \
  --noise-type gaussian \
  --hidden-dim 128 \
  --layers 4 \
  --heads 4 \
  --epochs 200 \
  --batch-size 128 \
  --device cpu
```

Example heavy-tailed experiment:

```bash
python train_bb84_diffusion.py \
  --data-dir bb84_data \
  --out-dir runs/bb84_diffusion_student_t \
  --beta-schedule sigmoid \
  --noise-type student_t \
  --epochs 200 \
  --device cpu
```

The denoiser is conditioned on exact QBER, Eve information, physical channel
type, and physical channel strength. Classifier-free condition dropout is used
as in the original code. A checkpoint must be sampled with the same schedule
and noise type with which it was trained; this configuration is stored in the
checkpoint.

## 4. Generate predictor-guided attacks

```bash
python sample_bb84_attack.py \
  --diffusion-checkpoint runs/bb84_diffusion_gaussian/best_bb84_diffusion.pt \
  --gnn-checkpoint runs/bb84_gnn/best_bb84_gnn.pt \
  --num-candidates 32 \
  --target-qber 0.08 \
  --target-eve-information 0.70 \
  --max-qber 0.11 \
  --qber-penalty 20 \
  --channel-type depolarizing \
  --channel-strength 0.02 \
  --cfg-scale 1.5 \
  --predictor-guidance-scale 0.03 \
  --out-dir runs/bb84_attack \
  --device cpu
```

The GNN is frozen and differentiably guides the same reverse trajectory; it
does not generate a second `U`. Candidate selection is always done with the
exact simulator, not the GNN. `result.json` contains the attack group
(`SU(4)`/`SU(8)`), the selected coordinates, the complex unitary, exact metrics
(`exact_qber`, `exact_eve_information` = Holevo `chi`, `exact_eve_helstrom` =
`F_AE`), the closed-form Helstrom and Holevo envelopes at the realized QBER, the
predicted metrics, all candidate scores, and the guidance trace.
`selected_u_params.pt` contains the selected coordinates.

The objective used during guidance and exact ranking is:

```text
Eve_information - qber_penalty * relu(QBER - max_qber)^2
```

For BB84, 11% is a commonly studied one-way post-processing threshold, but this
code treats `--max-qber` only as an experiment parameter; choose the security
criterion appropriate for your proof and reconciliation model.

## Recommended validation

1. Confirm the identity attack has QBER 0, Holevo `chi` 0, and Helstrom `F_AE`
   1/2 without physical channel noise (`pytest` covers this).
2. Report exact metrics, never only GNN predictions. Report both `F_AE` and
   `chi`, and compare at matched QBER against the closed-form envelopes rather
   than reporting a raw figure (raw `F_AE` is gameable by driving QBER up).
3. Hold out random seeds and parameter scales when testing the GNN.
4. Sweep `--predictor-guidance-scale` and `--qber-penalty`; excessive guidance
   can exploit predictor error.
5. Compare Gaussian, Laplace, and Student-t runs using identical datasets and
   seeds. Retrain for each diffusion-noise choice.

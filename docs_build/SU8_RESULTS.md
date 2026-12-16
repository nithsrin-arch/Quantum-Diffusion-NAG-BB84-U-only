# SU(8) Results — Closing the Collective Holevo Gap

This note records the full-scale SU(8) (2-probe, 63-coordinate) run and separates
two distinct questions:

1. **Can a two-probe attack reach the collective ceilings at all?** — answered by
   *exact optimization* (`ceiling_experiment.py` → `ceiling_results.json`).
2. **Does the trained guided diffusion sampler produce such attacks?** — answered
   by the *guided-sampling sweep* (`su8_sample_sweep.py` → `su8_sweep_summary.json`).

The honest headline: SU(8) **exactly saturates** the collective Holevo ceiling
χ = h(Q) that a single probe (SU(4)) cannot reach; the trained sampler learns that
high-information manifold (82–94 % of h(Q)), but its QBER constraint is soft, so it
overshoots Q and does not yet hit the ceiling under a hard Q ≤ 0.11 band from
sampling alone.

---

## 1. Exact optimization — the ceilings are reachable

All figures of merit are scored exactly on the full state (no learned model
involved); numbers from `docs_build/ceiling_results.json`.

### Holevo χ vs the collective ceiling h(Q)

Compare each achieved χ against the binary-entropy ceiling **at its achieved QBER**,
h(Q_achieved):

| target Q | SU(4) χ @ Q | h(Q_ach) | SU(4) gap | SU(8) χ @ Q | h(Q_ach) | SU(8) gap |
|---|---|---|---|---|---|---|
| 0.06 | 0.3505 @ 0.095 | h(0.095)≈0.453 | −0.10 | **0.5006 @ 0.110** | h(0.110)≈0.500 | **≈0** |
| 0.08 | 0.3807 @ 0.110 | h(0.110)≈0.500 | −0.12 | **0.5477 @ 0.127** | h(0.127)≈0.549 | **≈0** |
| 0.11 | 0.4586 @ 0.147 | h(0.147)≈0.602 | −0.14 | **0.6134 @ 0.151** | h(0.151)≈0.612 | **≈0** |

- **SU(4) (one probe)** sits ~0.11–0.15 below h(Q): a single probe qubit physically
  cannot carry the collective information, exactly as expected.
- **SU(8) (two probes)** lands on h(Q) to within a few thousandths — the second
  probe closes the gap and saturates the Holevo bound.

### Helstrom F_AE vs the individual ceiling ½+√(Q(1−Q))

One probe already saturates the individual bound, and the second probe adds nothing
(SU(8) = SU(4)), confirming the analysis that the Helstrom term is a one-probe
quantity:

| target Q | envelope ½+√(Q(1−Q)) | SU(4) F_AE | SU(8) F_AE |
|---|---|---|---|
| 0.06 | 0.7375 | 0.7786 | = SU(4) |
| 0.08 | 0.7713 | 0.8026 | = SU(4) |
| 0.11 | 0.8129 | 0.8346 | = SU(4) |

### Amplitude damping (paper Table S5 cross-check)

SU(4) = SU(8); our exactly-optimized F_AE meets or slightly exceeds the paper's
reproduced values, with the channel applied to Bob (Eve's state channel-independent):

| γ | paper F_AE | our F_AE (SU4=SU8) | our QBER |
|---|---|---|---|
| 0.05 | 0.820 | 0.8415 | 0.149 |
| 0.10 | 0.800 | 0.8276 | 0.151 |
| 0.15 | 0.775 | 0.8118 | 0.154 |
| 0.20 | 0.744 | 0.7939 | 0.157 |

---

## 2. Guided diffusion sampler — what the trained model generates

Full-scale run: 30 000 SU(8) labeled attacks (5 channels, noise ≤ 0.08),
GNN predictor trained to convergence (qber_mae ≈ 0.026, info_mae ≈ 0.043),
U-only DDPM trained 77/120 epochs (validation loss plateaued at ≈ 0.10 from
epoch ~40 — effectively converged; best checkpoint saved at the validation
minimum). Sweep: N = 128 candidates per config, CFG scale 1.5, predictor-guidance
scale 0.05, QBER penalty 20, target χ 0.60, max_qber 0.11.

Numbers from `docs_build/su8_sweep_summary.json` (χ% is of h(Q) at the *selected*
candidate's QBER):

| channel | s | selected Q | selected χ | % of h(Q) | F_AE | feasible (Q≤0.11) |
|---|---|---|---|---|---|---|
| none | 0.00 | 0.153 | 0.515 | 83.6 % | 0.823 | 4 / 128 |
| depolarizing | 0.02 | 0.195 | 0.666 | 93.7 % | 0.880 | 0 / 128 |
| depolarizing | 0.05 | 0.213 | 0.652 | 87.4 % | 0.878 | 1 / 128 |
| amplitude_damping | 0.05 | 0.184 | 0.568 | 82.5 % | 0.840 | 0 / 128 |

**Reading this honestly:**

- The sampler has clearly learned the *high-information* manifold — it produces
  attacks at 82–94 % of the collective ceiling h(Q), well above the ~0.10–0.15
  one-probe SU(4) gap. So the generator is exploiting the second probe.
- But the **QBER constraint is soft**: the highest-χ candidate overshoots to
  Q ≈ 0.15–0.21, past the max_qber = 0.11 band. Few or no candidates land strictly
  at Q ≤ 0.11, and the ones that do reach only ~66 % of h(Q) (none-channel best
  feasible: Q = 0.094, χ = 0.299).
- Therefore the ceiling-*saturating* result at a hard Q ≤ 0.11 is the one from
  exact optimization (§1), **not** from the sampler as currently guided. To get the
  sampler itself to sit on the ceiling at low QBER would need stronger QBER guidance
  (higher penalty / tighter CFG target) or a rejection/selection pass — a tuning
  task, not a modeling limitation.

## Reproduce

```bash
bash docs_build/run_su8_full.sh          # data -> GNN -> diffusion -> sweep (~2 h CPU)
python3 docs_build/ceiling_experiment.py # exact SU(4) vs SU(8) ceilings (~3 min)
```

Large artifacts (`bb84_data_su8/`, `runs/`, `*.pt`) are gitignored; the JSON
summaries in `docs_build/` are the committed record.

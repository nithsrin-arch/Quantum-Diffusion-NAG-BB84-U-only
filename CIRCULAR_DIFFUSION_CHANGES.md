# Circular theta + categorical topology diffusion changes

This project has been updated so rotation parameters are represented as
`(cos(theta), sin(theta))` instead of raw scalar theta in `[-pi, pi]`.

## Modified files

- `quantum_diffusion/representation.py`
  - angle <-> circular conversion helpers
  - theta tensor shape changes from `[S]` to `[S, 2]`
  - generated circular vectors are normalized to the unit circle
- `quantum_diffusion/models.py`
  - theta projection changes `Linear(1, hidden)` -> `Linear(2, hidden)`
  - theta output head changes `Linear(hidden, 1)` -> `Linear(hidden, 2)`
- `quantum_diffusion/diffusion.py`
  - continuous DDPM runs on 2-D circular theta coordinates
  - topology uses a separate absorbing categorical diffusion schedule
  - reverse categorical sampling no longer re-masks revealed tokens
- `quantum_diffusion/predictor.py`
  - circular theta is decoded with `atan2` before the existing energy predictor
- `quantum_diffusion/simulator.py`
  - parameter-shift angle optimization operates in scalar angle space and converts back to circular coordinates
- `train_diffusion.py`
  - categorical beta schedule arguments
  - checkpoint metadata for circular theta
- `infer.py`
  - circular-theta checkpoint validation
  - categorical schedule reload
- `tests/test_pipeline.py`
  - updated tests for `[cos(theta), sin(theta)]` representation

## Important

Old diffusion checkpoints trained with scalar theta are not shape-compatible with this model.
Retrain the diffusion model after this change.

The existing frozen GNN energy-predictor checkpoint can still be reused because circular theta is decoded back to a scalar angle before predictor evaluation.

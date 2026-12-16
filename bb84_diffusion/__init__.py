"""BB84 eavesdropping-unitary generation with predictor-guided diffusion."""

from .simulator import (
    CHANNEL_TYPES,
    PARAM_DIM,
    bb84_metrics,
    params_to_unitary,
)

__all__ = ["CHANNEL_TYPES", "PARAM_DIM", "bb84_metrics", "params_to_unitary"]

"""Exact 1D convex dual solver and cached congruence transform for Stage 1 PD-BCD."""

from .data_prep import (
    compute_autocovariances,
    compute_predictability_matrix,
    predictability_gradient,
    predictability_objective,
    spectral_normalize,
)
from .dual1d import (
    Dual1DFactor,
    PxSolution,
    prepare_dual1d_factor,
    solve_px_dual1d,
    solve_px_sdp,
)
from .pd_bcd import (
    PDBCDResult,
    hard_threshold_normalize,
    solve_pd_bcd,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Dual1DFactor",
    "PxSolution",
    "prepare_dual1d_factor",
    "solve_px_dual1d",
    "solve_px_sdp",
    "PDBCDResult",
    "hard_threshold_normalize",
    "solve_pd_bcd",
    "compute_autocovariances",
    "compute_predictability_matrix",
    "spectral_normalize",
    "predictability_objective",
    "predictability_gradient",
]

"""Internal numerical helpers shared across pdbcd_dual1d modules."""

from __future__ import annotations

import numpy as np


def symmetrize(M: np.ndarray) -> np.ndarray:
    """Return the exact symmetric part 0.5 * (M + M^T)."""
    return 0.5 * (M + M.T)

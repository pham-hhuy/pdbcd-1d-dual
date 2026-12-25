"""Minimal autocovariance, predictability matrix, and spectral normalization helpers."""

from __future__ import annotations

import numpy as np
from scipy import linalg

from ._utils import symmetrize


def compute_autocovariances(Y: np.ndarray, max_lag: int = 1) -> list[np.ndarray]:
    """Compute centered and symmetrized lag-s sample autocovariances A_0, ..., A_max_lag."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2:
        raise ValueError(f"Expected 2D array (T, n), got shape {Y_arr.shape}")
    T, _ = Y_arr.shape
    if max_lag < 0 or max_lag >= T - 1:
        raise ValueError(f"max_lag={max_lag} invalid for T={T}")

    Yc = Y_arr - Y_arr.mean(axis=0, keepdims=True)
    A0 = symmetrize((Yc.T @ Yc) / float(max(1, T - 1)))
    mats: list[np.ndarray] = [A0]
    for s in range(1, max_lag + 1):
        Cs = symmetrize((Yc[:-s].T @ Yc[s:]) / float(max(1, T - s - 1)))
        mats.append(Cs)
    return mats


def compute_predictability_matrix(
    A0: np.ndarray,
    A1: np.ndarray,
    reg: float = 1e-12,
) -> np.ndarray:
    """Compute M = A_1 A_0^+ A_1^T (using symmetrized A_1) via Cholesky with spectral pinv fallback.

    When A_0 is singular, eigenvalues <= reg * max(1, lambda_max(A_0)) (default reg=1e-12)
    are zeroed in the pseudoinverse.
    """
    A0_s = symmetrize(np.asarray(A0, dtype=np.float64))
    A1_a = np.asarray(A1, dtype=np.float64)

    try:
        c_fac, lower = linalg.cho_factor(A0_s, lower=True, check_finite=False)
        X = linalg.cho_solve((c_fac, lower), A1_a.T, check_finite=False)
        return symmetrize(A1_a @ X)
    except linalg.LinAlgError:
        pass

    evals, evecs = linalg.eigh(A0_s, check_finite=False)
    scale = max(1.0, float(np.max(evals)))
    cutoff = reg * scale
    inv_evals = np.where(evals > cutoff, 1.0 / np.maximum(evals, cutoff), 0.0)
    A0_pinv = (evecs * inv_evals) @ evecs.T
    return symmetrize(A1_a @ A0_pinv @ A1_a.T)


def spectral_normalize(
    A0: np.ndarray, M: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Scale (A0, M) by s = lambda_max(A0) so lambda_max(A0_norm) = 1, clipping tiny negative eigenvalues.

    Preserves kappa(A0), the predictability ratio, and the KKT system (exact bijection up to s).
    Returns (A0_norm, M_norm, scale, cond_A0).
    """
    A0_s = symmetrize(np.asarray(A0, dtype=np.float64))
    M_s = symmetrize(np.asarray(M, dtype=np.float64))
    evals = linalg.eigh(A0_s, eigvals_only=True, check_finite=False)
    lmax = float(np.max(evals))
    lmin = float(np.min(evals))
    eps = 1e-14
    cond_A0 = float(lmax / max(lmin, eps * max(1.0, lmax))) if lmax > 0.0 else float("inf")
    s = max(lmax, 1e-12)
    A0_norm = A0_s / s
    M_norm = M_s / s

    ev_n, V_n = linalg.eigh(A0_norm, check_finite=False)
    if float(np.min(ev_n)) < 0.0:
        A0_norm = symmetrize((V_n * np.maximum(ev_n, 0.0)) @ V_n.T)
    return A0_norm, M_norm, s, cond_A0


def predictability_objective(x: np.ndarray, M: np.ndarray) -> float:
    """Evaluate f(x) = x^T M x."""
    xv = np.asarray(x, dtype=np.float64)
    return float(xv @ (M @ xv))


def predictability_gradient(x: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Evaluate grad f(x) = 2 M x."""
    xv = np.asarray(x, dtype=np.float64)
    return 2.0 * (M @ xv)

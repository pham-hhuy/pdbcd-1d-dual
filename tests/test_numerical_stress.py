"""Numerical stress tests: singular/rank-deficient A0 and severe ill-conditioning."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from pdbcd_dual1d import prepare_dual1d_factor, solve_pd_bcd, solve_px_dual1d


def _random_spd(
    rng: np.random.Generator, n: int, low: float = 0.5, high: float = 4.0
) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    evals = rng.uniform(low, high, size=n)
    return (Q * evals) @ Q.T


@pytest.mark.parametrize("rank", [1, 2, 5])
@pytest.mark.parametrize("regime", ["inactive", "regular", "hard_case"])
def test_singular_rank_deficient_A0_never_inverted(rank: int, regime: str):
    rng = np.random.default_rng(700 + 17 * rank)
    n = 10
    H = _random_spd(rng, n, 0.8, 3.5)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    evals_A = np.zeros(n, dtype=np.float64)
    evals_A[:rank] = np.linspace(3.0, 0.5, rank)
    A0 = (U * evals_A) @ U.T
    assert np.linalg.matrix_rank(A0) == rank

    fac = prepare_dual1d_factor(H, A0)
    # Null-space modes must map to ~0 without blowup or NaN
    assert np.all(np.isfinite(fac.T_mat))
    assert np.all(np.isfinite(fac.mu))
    assert np.all(np.abs(fac.mu[rank:]) < 1e-13)

    if regime == "inactive":
        b = rng.normal(size=n) * 2.0
        x_unc = np.linalg.solve(H, b)
        g0 = float(x_unc @ (A0 @ x_unc))
        if g0 <= 1e-6:
            b = b + 3.0 * (H @ U[:, 0])
            x_unc = np.linalg.solve(H, b)
            g0 = float(x_unc @ (A0 @ x_unc))
        phi = 0.4 * g0
    elif regime == "regular":
        c = rng.normal(size=n)
        c[0] = 1.0  # guarantee nonzero projection onto leading mode
        b = linalg.solve(fac.T_mat.T, c)
        x_unc = np.linalg.solve(H, b)
        phi = float(x_unc @ (A0 @ x_unc)) + 1.5
    else:
        # Hard case: zero projection onto top eigenspace of A_tilde, phi > g_rem
        c = rng.normal(size=n) * 0.2
        c[0] = 0.0
        b = linalg.solve(fac.T_mat.T, c)
        phi = 5.0

    sol = solve_px_dual1d(H, b, A0, phi, factor=fac)
    min_hess_ev = float(np.min(linalg.eigh(H - sol.lam * A0, eigvals_only=True)))

    assert sol.converged
    assert sol.case == regime
    assert np.all(np.isfinite(sol.x))
    assert min_hess_ev >= -1e-11
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-12
    assert float(sol.x @ (A0 @ sol.x)) >= phi - 1e-12


@pytest.mark.parametrize("kappa", [1e4, 1e5, 1e7])
def test_severe_ill_conditioning_convergence_and_precision(kappa: float):
    rng = np.random.default_rng(int(np.log10(kappa)) + 900)
    n = 12
    H = _random_spd(rng, n, 0.5, 3.0)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    evals_A = np.geomspace(1.0, 1.0 / kappa, n)
    A0 = (Q * evals_A) @ Q.T
    assert np.isclose(np.linalg.cond(A0), kappa, rtol=1e-3)

    b = rng.normal(size=n)
    x_unc = np.linalg.solve(H, b)
    phi = float(x_unc @ (A0 @ x_unc)) + 2.0

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.status == "optimal"
    assert sol.case == "regular"
    assert sol.n_iter <= 20
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-11
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) < 1e-11 * max(1.0, phi)


@pytest.mark.parametrize("kappa", [1e4, 1e6])
def test_ill_conditioned_near_pole_cancellation_safety(kappa: float):
    """Push lambda* within ~1e-6 of pole lam_bar under kappa(A0) >= 1e4."""
    rng = np.random.default_rng(int(np.log10(kappa)) + 1200)
    n = 10
    H = _random_spd(rng, n, 1.0, 2.0)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A0 = (Q * np.geomspace(1.0, 1.0 / kappa, n)) @ Q.T

    fac = prepare_dual1d_factor(H, A0)
    c = np.zeros(n, dtype=np.float64)
    c[0] = 1e-6  # tiny leading component forces lambda* very close to 1/mu_1
    c[1:] = rng.normal(size=n - 1) * 0.2
    b = linalg.solve(fac.T_mat.T, c)
    phi = 2.0

    sol = solve_px_dual1d(H, b, A0, phi, factor=fac)
    lam_bar = 1.0 / float(fac.mu[0])

    assert sol.converged
    assert sol.case == "regular"
    assert 0.0 < (lam_bar - sol.lam) / lam_bar < 1e-4
    assert sol.n_iter <= 20
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-11
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) < 1e-11 * max(1.0, phi)


def test_pd_bcd_handles_singular_M_and_rank_deficient_A0():
    rng = np.random.default_rng(1400)
    n = 8
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A0 = (U * np.array([1.0, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0])) @ U.T
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    M = (V * np.array([0.8, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])) @ V.T

    res = solve_pd_bcd(
        A0, M, phi=0.05, k=3, px_backend="dual1d", max_outer=6, max_inner=12, polish=True
    )

    assert res.feasible
    assert abs(res.norm2 - 1.0) < 1e-7
    assert res.cardinality <= 3
    assert res.variance >= 0.05 - 1e-7
    assert np.all(np.isfinite(res.x))

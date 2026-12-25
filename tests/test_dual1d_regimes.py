"""Unit tests covering all three KKT regimes of the exact 1D convex dual solver."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from pdbcd_dual1d import prepare_dual1d_factor, solve_px_dual1d


def _random_spd(
    rng: np.random.Generator, n: int, low: float = 0.5, high: float = 5.0
) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    evals = rng.uniform(low, high, size=n)
    return (Q * evals) @ Q.T


def test_inactive_regime():
    rng = np.random.default_rng(101)
    n = 10
    H = _random_spd(rng, n, 1.0, 4.0)
    A0 = _random_spd(rng, n, 0.5, 3.0)
    b = rng.normal(size=n) * 3.0
    x_unc = np.linalg.solve(H, b)
    phi = 0.5 * float(x_unc @ (A0 @ x_unc))

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.status == "optimal"
    assert sol.case == "inactive"
    assert sol.lam == 0.0
    assert sol.n_iter == 0
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-12
    assert float(sol.x @ (A0 @ sol.x)) >= phi - 1e-12
    assert np.allclose(sol.x, x_unc, atol=1e-12)


@pytest.mark.parametrize("n", [5, 11, 25])
def test_regular_interior_regime_spd(n: int):
    rng = np.random.default_rng(202 + n)
    H = _random_spd(rng, n, 0.5, 5.0)
    A0 = _random_spd(rng, n, 0.2, 4.0)
    b = rng.normal(size=n)
    x_unc = np.linalg.solve(H, b)
    phi = float(x_unc @ (A0 @ x_unc)) + 2.5

    sol = solve_px_dual1d(H, b, A0, phi)
    fac = prepare_dual1d_factor(H, A0)
    lam_bar = 1.0 / float(fac.mu[0])
    min_hess_ev = float(np.min(linalg.eigh(H - sol.lam * A0, eigvals_only=True)))

    assert sol.converged
    assert sol.status == "optimal"
    assert sol.case == "regular"
    assert 0.0 < sol.lam < lam_bar
    assert min_hess_ev > 0.0
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-12
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) < 1e-12


def test_regular_interior_regime_indefinite_A0():
    rng = np.random.default_rng(303)
    n = 15
    H = _random_spd(rng, n, 1.0, 6.0)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A0 = (Q * np.linspace(-3.0, 4.0, n)) @ Q.T
    b = rng.normal(size=n) * 2.0
    x_unc = np.linalg.solve(H, b)
    phi = max(0.5, float(x_unc @ (A0 @ x_unc)) + 1.5)

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.case == "indefinite_regular"
    assert sol.lam > 0.0
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-12
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) < 1e-12


def test_one_mode_inverse_sqrt_newton_exactness():
    # 1-mode flattened psi(lam) = (1 - 4*lam) - phi^{-1/2} is exact in 1 Newton step
    # when the root is strictly interior to the initial bracket.
    H = np.array([[1.0]])
    A0 = np.array([[4.0]])
    b = np.array([0.5])

    # Strictly interior root: phi = 3.0 => lam* = (1 - 1/sqrt(3)) / 4
    sol = solve_px_dual1d(H, b, A0, phi=3.0)
    lam_exact = (1.0 - 1.0 / np.sqrt(3.0)) / 4.0
    assert sol.converged
    assert sol.case == "regular"
    assert sol.n_iter <= 2
    assert np.isclose(sol.lam, lam_exact, atol=1e-14)
    assert sol.duality_gap < 1e-14
    assert sol.kkt_residual < 1e-14

    # Boundary-aligned 1-mode example: phi = 4.0 => lam* = 1/8
    sol_rep = solve_px_dual1d(H, b, A0, phi=4.0)
    assert sol_rep.converged
    assert sol_rep.case == "regular"
    assert sol_rep.n_iter <= 2
    assert np.isclose(sol_rep.lam, 0.125, atol=1e-14)
    assert sol_rep.duality_gap < 1e-14
    assert sol_rep.kkt_residual < 1e-14


def test_hard_case_multiplicity_one():
    H = np.eye(4)
    A0 = np.diag([5.0, 2.0, 1.0, 0.5])
    # c_0 = 0, remaining modes give g_rem < phi
    b = np.array([0.0, 0.3, -0.2, 0.1])
    phi = 2.0

    sol = solve_px_dual1d(H, b, A0, phi)
    min_hess_ev = float(np.min(linalg.eigh(H - sol.lam * A0, eigvals_only=True)))

    assert sol.converged
    assert sol.case == "hard_case"
    assert sol.n_iter == 0
    assert np.isclose(sol.lam, 0.2, atol=1e-14)
    assert min_hess_ev >= -1e-14
    assert sol.duality_gap < 1e-13
    assert sol.kkt_residual < 1e-13
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) < 1e-13


def test_hard_case_multiplicity_two():
    rng = np.random.default_rng(404)
    n = 10
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    H = np.eye(n)
    mu = np.array([5.0, 5.0, 2.5, 1.5, 1.0, 0.5, 0.3, 0.1, -0.5, -1.0])
    A0 = (Q * mu) @ Q.T
    b_coeffs = np.array([0.0, 0.0, 0.4, -0.3, 0.2, 0.1, -0.1, 0.05, 0.2, -0.15])
    b = Q @ b_coeffs
    phi = 3.0

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.case == "hard_case"
    assert np.isclose(sol.lam, 0.2, atol=1e-12)
    assert sol.duality_gap < 1e-12
    assert sol.kkt_residual < 1e-12
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) < 1e-12


def test_hard_case_boundary_exact_g_rem_equals_phi():
    H = np.eye(3)
    mu = np.array([4.0, 2.0, 1.0])
    A0 = np.diag(mu)
    # At lam_bar = 1/4: 1 - lam_bar * mu_2 = 1/2, 1 - lam_bar * mu_3 = 3/4
    c = np.array([0.0, 0.5, 0.75])
    g_rem = 2.0 * (0.5 / 0.5) ** 2 + 1.0 * (0.75 / 0.75) ** 2  # = 3.0

    sol = solve_px_dual1d(H, c, A0, phi=g_rem)

    assert sol.converged
    assert sol.case == "hard_case"
    assert np.isclose(sol.lam, 0.25, atol=1e-14)
    assert sol.duality_gap < 1e-13
    assert sol.kkt_residual < 1e-13
    assert abs(float(sol.x @ (A0 @ sol.x)) - g_rem) < 1e-13


@pytest.mark.parametrize(
    ("c1", "expected_case"),
    [(2e-13, "regular"), (1e-12, "regular"), (1e-10, "regular"), (1e-25, "hard_case")],
)
def test_near_hard_case_pole_shifted_precision(c1: float, expected_case: str):
    H = np.eye(2)
    A0 = np.diag([4.0, 1.0])
    b = np.array([c1, 0.5])
    phi = 4.0

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.status == "optimal"
    assert sol.case == expected_case
    assert sol.n_iter < 15
    assert sol.duality_gap <= 1e-12
    assert sol.kkt_residual <= 1e-12
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) <= 1e-12


def test_near_degenerate_clustering_no_nan():
    H = np.eye(2)
    A0 = np.diag([1.0, 1.0 - 5e-12])
    b = np.array([0.0, 1e-12])
    phi = 4.0

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.case == "hard_case"
    assert np.all(np.isfinite(sol.x))
    assert np.isfinite(sol.lam)
    assert sol.duality_gap <= 1e-12
    assert sol.kkt_residual <= 1e-11
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) <= 1e-12


def test_stiff_rho_tiny_mu1_pure_relative_clustering():
    H = np.eye(2)
    A0 = np.diag([1e-12, 0.5e-12])
    b = np.array([0.0, 1.0])
    phi = 1e-12

    sol = solve_px_dual1d(H, b, A0, phi)

    assert sol.converged
    assert sol.case == "regular"
    assert 0.0 < sol.lam < 1.0 / 1e-12
    assert sol.duality_gap <= 1e-12
    assert sol.kkt_residual <= 1e-12
    assert abs(float(sol.x @ (A0 @ sol.x)) - phi) <= 1e-24


def test_infeasible_negative_definite_raises():
    H = np.eye(4)
    A0 = -np.eye(4)
    b = np.ones(4)
    with pytest.raises(ValueError, match="infeasible"):
        solve_px_dual1d(H, b, A0, phi=1.0)


def test_cached_factor_matches_cold_start():
    rng = np.random.default_rng(505)
    n = 11
    H = _random_spd(rng, n, 0.5, 4.0)
    A0 = _random_spd(rng, n, 0.1, 3.0)
    fac = prepare_dual1d_factor(H, A0)

    for _ in range(5):
        b = rng.normal(size=n)
        x_unc = np.linalg.solve(H, b)
        phi = float(x_unc @ (A0 @ x_unc)) + 1.2
        sol_cold = solve_px_dual1d(H, b, A0, phi)
        sol_cached = solve_px_dual1d(H, b, A0, phi, factor=fac)
        assert np.allclose(sol_cold.x, sol_cached.x, atol=1e-14)
        assert abs(sol_cold.lam - sol_cached.lam) <= 1e-14
        assert abs(sol_cold.primal_obj - sol_cached.primal_obj) <= 1e-14

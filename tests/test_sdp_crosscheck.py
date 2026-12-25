"""Direct primal/dual/KKT cross-check against CVXPY/CLARABEL SDP baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import linalg

cvxpy = pytest.importorskip("cvxpy")
clarabel = pytest.importorskip("clarabel")

from pdbcd_dual1d import (  # noqa: E402
    compute_autocovariances,
    compute_predictability_matrix,
    solve_pd_bcd,
    solve_px_dual1d,
    solve_px_sdp,
    spectral_normalize,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _random_spd(
    rng: np.random.Generator, n: int, low: float = 0.5, high: float = 5.0
) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    evals = rng.uniform(low, high, size=n)
    return (Q * evals) @ Q.T


def test_sdp_crosscheck_synthetic_all_regimes():
    rng = np.random.default_rng(2026)
    n = 10

    # 1) Inactive
    H = _random_spd(rng, n, 1.0, 4.0)
    A0 = _random_spd(rng, n, 0.5, 3.0)
    b = rng.normal(size=n) * 2.5
    x_unc = np.linalg.solve(H, b)
    phi_inact = 0.5 * float(x_unc @ (A0 @ x_unc))
    sol = solve_px_dual1d(H, b, A0, phi_inact)
    sdp = solve_px_sdp(H, b, A0, phi_inact)
    assert sol.case == "inactive"
    assert abs(sol.primal_obj - sdp.primal_obj) < 1e-6
    assert abs(sol.dual_obj - sdp.dual_obj) < 1e-6

    # 2) Regular SPD
    phi_reg = float(x_unc @ (A0 @ x_unc)) + 2.0
    sol = solve_px_dual1d(H, b, A0, phi_reg)
    sdp = solve_px_sdp(H, b, A0, phi_reg)
    assert sol.case == "regular"
    assert sol.duality_gap < 1e-11
    assert sol.kkt_residual < 1e-11
    assert abs(sol.primal_obj - sdp.primal_obj) < 1e-6
    assert abs(sol.dual_obj - sdp.dual_obj) < 1e-6
    assert abs(sol.lam - sdp.lam) < 1e-5

    # 3) Indefinite A0
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A0_indef = (Q * np.linspace(-2.5, 3.5, n)) @ Q.T
    phi_indef = max(0.5, float(x_unc @ (A0_indef @ x_unc)) + 1.5)
    sol = solve_px_dual1d(H, b, A0_indef, phi_indef)
    sdp = solve_px_sdp(H, b, A0_indef, phi_indef)
    assert sol.case == "indefinite_regular"
    assert sol.duality_gap < 1e-11
    assert abs(sol.primal_obj - sdp.primal_obj) < 1e-6

    # 4) Rank-deficient PSD A0
    evals_sing = np.array([3.0, 1.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    A0_sing = (Q * evals_sing) @ Q.T
    phi_sing = float(x_unc @ (A0_sing @ x_unc)) + 1.5
    sol = solve_px_dual1d(H, b, A0_sing, phi_sing)
    sdp = solve_px_sdp(H, b, A0_sing, phi_sing)
    assert sol.duality_gap < 1e-11
    assert sol.kkt_residual < 1e-11
    assert abs(sol.primal_obj - sdp.primal_obj) < 1e-6

    # 5) Multiplicity-2 hard case (optimal value matches exact SDP value; rank-1 extraction has small IPM drift)
    mu_hc = np.array([5.0, 5.0, 2.0, 1.5, 1.0, 0.5, 0.3, 0.1, 0.05, 0.0])
    A0_hc = (Q * mu_hc) @ Q.T
    b_hc = Q @ np.array([0.0, 0.0, 0.3, -0.2, 0.15, 0.1, -0.05, 0.05, 0.02, 0.01])
    sol = solve_px_dual1d(np.eye(n), b_hc, A0_hc, phi=3.0)
    sdp = solve_px_sdp(np.eye(n), b_hc, A0_hc, phi=3.0)
    assert sol.case == "hard_case"
    assert sol.duality_gap < 1e-11
    assert sol.kkt_residual < 1e-11
    assert abs(sol.primal_obj - sdp.dual_obj) < 1e-6
    assert abs(sol.dual_obj - sdp.dual_obj) < 1e-6
    assert abs(sol.primal_obj - sdp.primal_obj) < 1e-3

    # 6) Ill-conditioned kappa(A0) = 1e5
    A0_ill = (Q * np.geomspace(1.0, 1e-5, n)) @ Q.T
    phi_ill = float(x_unc @ (A0_ill @ x_unc)) + 1.5
    sol = solve_px_dual1d(H, b, A0_ill, phi_ill)
    sdp = solve_px_sdp(H, b, A0_ill, phi_ill)
    assert sol.duality_gap < 1e-11
    assert sol.kkt_residual < 1e-11
    assert abs(sol.primal_obj - sdp.primal_obj) < 1e-6


@pytest.mark.parametrize(
    ("csv_name", "k", "phi_fixed"),
    [
        ("rates_ust_yields.csv", 3, 0.002),
        ("commodities_term.csv", 4, 0.0025),
        ("crypto_basket.csv", 4, None),
    ],
)
def test_sdp_crosscheck_bundled_domains(csv_name: str, k: int, phi_fixed: float | None):
    df = pd.read_csv(DATA_DIR / csv_name, index_col=0, parse_dates=True).sort_index()
    Y = df.to_numpy(dtype=np.float64)
    T, n = Y.shape
    Y_train = Y[: int(round(0.70 * T))]

    A0_raw, A1_raw = compute_autocovariances(Y_train, max_lag=1)
    M_raw = compute_predictability_matrix(A0_raw, A1_raw)
    A0_p, M_p, _, _ = spectral_normalize(A0_raw, M_raw)

    if phi_fixed is None:
        ev_A0p = np.sort(linalg.eigh(A0_p, eigvals_only=True, check_finite=False))
        phi_bcd = float(np.clip(np.quantile(ev_A0p, 0.55), 0.01, 0.12))
    else:
        phi_bcd = phi_fixed

    y_anchor = solve_pd_bcd(A0_p, M_p, phi_bcd, k=k, px_backend="dual1d", polish=False).y
    lmax_M = float(np.max(linalg.eigh(M_p, eigvals_only=True, check_finite=False)))

    rho_act = float(max(0.05, 0.25 * lmax_M))
    H_act = 2.0 * (M_p + rho_act * np.eye(n))
    b_act = 2.0 * rho_act * y_anchor
    x_act = linalg.solve(H_act, b_act, assume_a="pos")
    g0_act = float(x_act @ (A0_p @ x_act))

    cases = [
        (H_act, b_act, A0_p, float(max(2.5 * g0_act, g0_act + 0.08))),  # active
        (H_act, b_act, A0_p, float(max(1e-5, 0.5 * g0_act))),  # inactive
    ]
    for H_c, b_c, A0_c, phi_c in cases:
        sol = solve_px_dual1d(H_c, b_c, A0_c, phi_c)
        sdp = solve_px_sdp(H_c, b_c, A0_c, phi_c)
        assert sol.converged
        assert sol.duality_gap < 1e-12
        assert sol.kkt_residual < 1e-12
        assert abs(sol.primal_obj - sdp.primal_obj) < 1e-7

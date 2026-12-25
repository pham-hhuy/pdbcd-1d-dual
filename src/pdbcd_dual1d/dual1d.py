"""Exact 1D convex dual solver and CLARABEL SDP baseline for the P_x subproblem.

Solves:
    min_{x in R^n}  (1/2) x^T H x - b^T x
    s.t.            x^T A0 x >= phi

where H is symmetric positive definite (with eigendecomposition guard) and A0 is
symmetric (SPD, PSD, or indefinite with max generalized eigenvalue mu_1 > 0 when phi > 0).

KKT system:
    (H - lam * A0) x* = b
    lam >= 0,   x*^T A0 x* >= phi,   lam * (x*^T A0 x* - phi) = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from ._utils import symmetrize


@dataclass
class Dual1DFactor:
    """Cached congruence transform T and eigenvalues mu for repeated P_x solves."""

    T_mat: np.ndarray
    mu: np.ndarray


@dataclass
class PxSolution:
    """Result container for the P_x subproblem."""

    x: np.ndarray
    lam: float
    primal_obj: float
    dual_obj: float
    duality_gap: float
    kkt_residual: float
    stationarity_residual: float
    primal_violation: float
    complementarity: float
    case: str
    n_iter: int
    converged: bool
    status: str


def _compute_kkt_metrics(
    x: np.ndarray,
    lam: float,
    H: np.ndarray,
    b: np.ndarray,
    A0: np.ndarray,
    phi: float,
    dual_obj: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute primal objective, certified gap, and KKT residuals."""
    Hx = H @ x
    A0x = A0 @ x
    primal_obj = 0.5 * float(x @ Hx) - float(b @ x)
    q_val = float(x @ A0x)
    grad_L = Hx - lam * A0x - b
    stat_res = float(linalg.norm(grad_L))
    primal_viol = float(max(0.0, phi - q_val))
    dual_viol = float(max(0.0, -lam))
    comp = float(abs(lam * (q_val - phi)))
    kkt_res = max(stat_res, primal_viol, dual_viol, comp)
    gap = float(abs(primal_obj - dual_obj))
    return primal_obj, gap, kkt_res, stat_res, primal_viol, comp


def _precondition_H(H: np.ndarray, tol_pd: float = 1e-13) -> tuple[np.ndarray, np.ndarray]:
    """Return L_inv_T and L_inv such that L_inv @ H @ L_inv^T = I.

    Uses lower Cholesky first, falling back to symmetric eigendecomposition that
    rejects min_eval <= -tol_pd * scale and clips tiny eigenvalues at tol_pd * scale.
    """
    n = H.shape[0]
    try:
        L = linalg.cholesky(H, lower=True, check_finite=False)
        I_n = np.eye(n, dtype=np.float64)
        L_inv = linalg.solve_triangular(L, I_n, lower=True, check_finite=False)
        return L_inv.T, L_inv
    except linalg.LinAlgError:
        pass

    evals, evecs = linalg.eigh(H, check_finite=False)
    scale = max(1.0, float(np.max(np.abs(evals))))
    min_eval = float(np.min(evals))
    if min_eval <= -tol_pd * scale:
        raise ValueError(
            f"Matrix H must be positive definite for boundedness; min eigenvalue = {min_eval:.3e}"
        )
    clipped = np.maximum(evals, tol_pd * scale)
    inv_sqrt = 1.0 / np.sqrt(clipped)
    L_inv = (evecs * inv_sqrt).T
    return L_inv.T, L_inv


def prepare_dual1d_factor(H: np.ndarray, A0: np.ndarray) -> Dual1DFactor:
    """Precompute congruence transform T = L^{-T} V and descending eigenvalues mu of A_tilde."""
    H_s = symmetrize(np.asarray(H, dtype=np.float64))
    A0_s = symmetrize(np.asarray(A0, dtype=np.float64))
    L_inv_T, L_inv = _precondition_H(H_s)
    A_tilde = symmetrize(L_inv @ A0_s @ L_inv_T)
    mu_raw, V = linalg.eigh(A_tilde, check_finite=False)
    idx = np.argsort(mu_raw)[::-1]
    mu = mu_raw[idx]
    V = V[:, idx]
    T_mat = L_inv_T @ V
    return Dual1DFactor(T_mat=T_mat, mu=mu)


def solve_px_dual1d(
    H: np.ndarray,
    b: np.ndarray,
    A0: np.ndarray,
    phi: float,
    tol: float = 1e-13,
    max_iter: int = 100,
    factor: Dual1DFactor | None = None,
) -> PxSolution:
    """Solve P_x via exact 1D convex dual and safeguarded inverse-square-root Newton.

    Handles:
      - Inactive constraint (lambda* = 0)
      - Regular interior root in (0, 1 / mu_1) for SPD, PSD, and indefinite A0
      - Hard-case boundary degeneracy at lambda* = 1 / mu_1

    Numerical safeguards:
      - Leading-eigenspace clustering: mu_1 - mu_i <= 1e-11 * mu_1 (purely relative,
        preventing scale errors when mu_1 << 1 under stiff rho).
      - Hard-case gate: ||c_{E_1}||_2 <= 1e-13 * max(1, ||c||_2) and
        g_lim <= phi + tol * max(1, |phi|).
      - Pole-distance coordinate delta = 1 / mu_1 - lam keeps
        1 - lam * mu_i = (mu_1 - mu_i) / mu_1 + delta * mu_i >= 0 without cancellation.
      - Geometric pole backoff (delta *= 0.25 from 0.5 / mu_1), immediate endpoint
        check, bisection fallback on step rejection, and linear Newton fallback if
        g <= 0 under indefinite A0.
    """
    H_s = symmetrize(np.asarray(H, dtype=np.float64))
    A0_s = symmetrize(np.asarray(A0, dtype=np.float64))
    b_v = np.asarray(b, dtype=np.float64).ravel()
    phi_f = float(phi)
    n = H_s.shape[0]

    if factor is None:
        factor = prepare_dual1d_factor(H_s, A0_s)
    mu = factor.mu
    T_mat = factor.T_mat
    c = T_mat.T @ b_v
    c_sq = c * c
    c_norm = float(linalg.norm(c))

    mu_1 = float(mu[0])
    if phi_f > 0.0 and mu_1 <= 1e-15 * max(1.0, float(np.max(np.abs(mu)))):
        raise ValueError(
            f"P_x is infeasible: phi={phi_f:.3e} > 0 while max generalized eigenvalue mu_1={mu_1:.3e} <= 0"
        )

    # 1) Inactive constraint check (lam = 0)
    w_unc = c
    g0 = float(np.sum(mu * (w_unc * w_unc)))
    if g0 >= phi_f - tol * max(1.0, abs(phi_f)):
        x_star = T_mat @ w_unc
        d0 = -0.5 * float(np.sum(c_sq))
        p_obj, gap, kkt_res, stat_res, p_viol, comp = _compute_kkt_metrics(
            x_star, 0.0, H_s, b_v, A0_s, phi_f, d0
        )
        return PxSolution(
            x=x_star,
            lam=0.0,
            primal_obj=p_obj,
            dual_obj=d0,
            duality_gap=gap,
            kkt_residual=kkt_res,
            stationarity_residual=stat_res,
            primal_violation=p_viol,
            complementarity=comp,
            case="inactive",
            n_iter=0,
            converged=True,
            status="optimal",
        )

    if mu_1 <= 0.0:
        raise ValueError(
            f"P_x requires positive max generalized eigenvalue mu_1 > 0 for active solves; got mu_1={mu_1:.3e}"
        )

    lam_max = 1.0 / mu_1
    # Purely relative clustering avoids scale errors when mu_1 << 1 under stiff rho
    deg_tol = 1e-11 * mu_1
    e_max_mask = (mu_1 - mu) <= deg_tol
    non_max_mask = ~e_max_mask
    dmu = (mu_1 - mu) / mu_1

    g_lim = 0.0

    def _build_hard_case_solution() -> PxSolution:
        w_star = np.zeros(n, dtype=np.float64)
        if np.any(non_max_mask):
            denom_non = dmu[non_max_mask]
            w_star[non_max_mask] = c[non_max_mask] / denom_non
            d_val_hc = 0.5 * lam_max * phi_f - 0.5 * float(np.sum(c_sq[non_max_mask] / denom_non))
        else:
            d_val_hc = 0.5 * lam_max * phi_f
        rem = max(0.0, phi_f - g_lim)
        i0 = int(np.flatnonzero(e_max_mask)[0])
        w_star[i0] = np.sqrt(rem / mu_1)
        x_star_hc = T_mat @ w_star
        p_obj_hc, gap_hc, kkt_res_hc, stat_res_hc, p_viol_hc, comp_hc = _compute_kkt_metrics(
            x_star_hc, lam_max, H_s, b_v, A0_s, phi_f, d_val_hc
        )
        return PxSolution(
            x=x_star_hc,
            lam=lam_max,
            primal_obj=p_obj_hc,
            dual_obj=d_val_hc,
            duality_gap=gap_hc,
            kkt_residual=kkt_res_hc,
            stationarity_residual=stat_res_hc,
            primal_violation=p_viol_hc,
            complementarity=comp_hc,
            case="hard_case",
            n_iter=0,
            converged=True,
            status="optimal",
        )

    # 2) Boundary (hard-case) degeneracy check at lam = lam_max
    c_max_norm = float(linalg.norm(c[e_max_mask]))
    if np.any(non_max_mask):
        denom_lim = dmu[non_max_mask]
        g_lim = float(np.sum(mu[non_max_mask] * c_sq[non_max_mask] / (denom_lim * denom_lim)))
    hard_c_tol = 1e-13 * max(1.0, c_norm)
    if c_max_norm <= hard_c_tol and g_lim <= phi_f + tol * max(1.0, abs(phi_f)):
        return _build_hard_case_solution()

    # 3) Regular root finding in pole-shifted coordinate delta = lam_max - lam
    phi_scale = max(1.0, abs(phi_f))

    def eval_shifted(delta: float) -> tuple[float, float]:
        denom_d = dmu + delta * mu
        denom_d = np.where(denom_d > 0.0, denom_d, 1e-300)
        g_val = float(np.sum(mu * c_sq / (denom_d * denom_d)))
        gp_val = 2.0 * float(np.sum((mu * mu) * c_sq / (denom_d * denom_d * denom_d)))
        return g_val, gp_val

    d_hi = lam_max
    delta = 0.5 * lam_max
    while eval_shifted(delta)[0] < phi_f:
        d_hi = delta
        delta *= 0.25
        if delta <= 1e-100 * lam_max:
            return _build_hard_case_solution()
    d_lo = delta
    n_iter = 0
    converged = False
    g_lo, _ = eval_shifted(d_lo)
    if abs(g_lo - phi_f) <= tol * phi_scale:
        delta = d_lo
        n_iter = 1
        converged = True
    else:
        delta = 0.5 * (d_lo + d_hi)
        for it in range(1, max_iter + 1):
            n_iter = it
            g_val, gp_val = eval_shifted(delta)
            err = g_val - phi_f
            if abs(err) <= tol * phi_scale or abs(d_hi - d_lo) <= 1e-14 * d_hi:
                converged = True
                break

            if err < 0.0:
                d_hi = min(d_hi, delta)
            else:
                d_lo = max(d_lo, delta)

            if abs(d_hi - d_lo) <= 1e-14 * d_hi:
                delta = 0.5 * (d_lo + d_hi)
                converged = True
                break

            d_next = None
            if np.isfinite(g_val) and np.isfinite(gp_val) and gp_val > 1e-30:
                if g_val > 0.0 and phi_f > 0.0:
                    d_next = delta - (2.0 * g_val / gp_val) * (1.0 - np.sqrt(g_val / phi_f))
                else:
                    d_next = delta + err / gp_val

            if d_next is None or not np.isfinite(d_next) or not (d_lo < d_next < d_hi):
                d_next = 0.5 * (d_lo + d_hi)
            delta = float(d_next)

    lam = float(lam_max - delta)
    denom = dmu + delta * mu
    if np.any(denom <= 0.0):
        denom = np.maximum(denom, 1e-300)

    w_star = c / denom
    x_star = T_mat @ w_star
    d_val = 0.5 * lam * phi_f - 0.5 * float(np.sum(c_sq / denom))
    p_obj, gap, kkt_res, stat_res, p_viol, comp = _compute_kkt_metrics(
        x_star, lam, H_s, b_v, A0_s, phi_f, d_val
    )
    case_name = (
        "indefinite_regular" if float(np.min(mu)) < -1e-12 * max(1.0, abs(mu_1)) else "regular"
    )
    ok = converged or (gap <= 1e-10 * max(1.0, abs(p_obj)))
    return PxSolution(
        x=x_star,
        lam=lam,
        primal_obj=p_obj,
        dual_obj=d_val,
        duality_gap=gap,
        kkt_residual=kkt_res,
        stationarity_residual=stat_res,
        primal_violation=p_viol,
        complementarity=comp,
        case=case_name,
        n_iter=n_iter,
        converged=ok,
        status="optimal" if ok else "max_iter",
    )


def solve_px_sdp(
    H: np.ndarray,
    b: np.ndarray,
    A0: np.ndarray,
    phi: float,
) -> PxSolution:
    """Reference CVXPY/CLARABEL (n+1)x(n+1) homogenized SDP baseline for P_x.

    Solves:
        min   Tr(C_hom X)
        s.t.  Tr(A_hom X) >= phi,   X_11 = 1,   X >> 0

    Runs CLARABEL with tol_gap_abs = tol_gap_rel = tol_feas = 1e-10 and recovers
    hard-case rank-1 feasibility via the top eigenvector of Z - x_0 x_0^T when
    x_0^T A_0 x_0 < phi - 1e-8. Dual multiplier satisfies lam_sec = 2 * lam_sdp.
    """
    import cvxpy as cp

    H_s = symmetrize(np.asarray(H, dtype=np.float64))
    A0_s = symmetrize(np.asarray(A0, dtype=np.float64))
    b_v = np.asarray(b, dtype=np.float64).ravel()
    phi_f = float(phi)
    n = H_s.shape[0]

    C_hom = np.zeros((n + 1, n + 1), dtype=np.float64)
    C_hom[0, 1:] = -0.5 * b_v
    C_hom[1:, 0] = -0.5 * b_v
    C_hom[1:, 1:] = 0.5 * H_s

    A_hom = np.zeros((n + 1, n + 1), dtype=np.float64)
    A_hom[1:, 1:] = A0_s

    X = cp.Variable((n + 1, n + 1), symmetric=True)
    c_var = cp.trace(A_hom @ X) >= phi_f
    c_one = X[0, 0] == 1.0
    prob = cp.Problem(cp.Minimize(cp.trace(C_hom @ X)), [X >> 0, c_var, c_one])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)

    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or X.value is None:
        raise RuntimeError(f"CLARABEL SDP failed to solve P_x (status={prob.status})")

    X_val = symmetrize(np.asarray(X.value, dtype=np.float64))
    x_first_col = X_val[1:, 0].copy()
    Z_val = X_val[1:, 1:]

    q_first = float(x_first_col @ (A0_s @ x_first_col))
    if q_first < phi_f - 1e-8:
        # Hard-case rank-1 recovery: add top eigenvector of residual covariance Z - x0 x0^T
        Cov_res = symmetrize(Z_val - np.outer(x_first_col, x_first_col))
        _, evecs = linalg.eigh(Cov_res, check_finite=False)
        top_u = evecs[:, -1]
        denom_u = float(top_u @ (A0_s @ top_u))
        if denom_u > 1e-14:
            step = np.sqrt(max(0.0, (phi_f - q_first) / denom_u))
            x_star = x_first_col + step * top_u
        else:
            x_star = x_first_col
    else:
        x_star = x_first_col

    # Dual LMI block is 0.5*H - lam_sdp*A0 = 0.5*(H - 2*lam_sdp*A0), so lam_sec = 2*lam_sdp
    lam_val = 2.0 * max(0.0, float(c_var.dual_value)) if c_var.dual_value is not None else 0.0
    sdp_val = float(prob.value)
    p_obj, gap, kkt_res, stat_res, p_viol, comp = _compute_kkt_metrics(
        x_star, lam_val, H_s, b_v, A0_s, phi_f, sdp_val
    )
    return PxSolution(
        x=x_star,
        lam=lam_val,
        primal_obj=p_obj,
        dual_obj=sdp_val,
        duality_gap=gap,
        kkt_residual=kkt_res,
        stationarity_residual=stat_res,
        primal_violation=p_viol,
        complementarity=comp,
        case="sdp_clarabel",
        n_iter=1,
        converged=(prob.status == cp.OPTIMAL),
        status=str(prob.status),
    )

"""Stage 1 2-block Predictability PD-BCD solver with cached 1D dual or SDP backend."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import linalg

from ._utils import symmetrize
from .data_prep import predictability_gradient, predictability_objective
from .dual1d import prepare_dual1d_factor, solve_px_dual1d, solve_px_sdp


@dataclass
class PDBCDResult:
    """Result container and timing telemetry for Stage 1 PD-BCD."""

    x: np.ndarray
    y: np.ndarray
    objective: float
    variance: float
    feasible: bool
    cardinality: int
    norm2: float
    kkt_residual: float
    consensus_error: float
    outer_iters: int
    total_inner_iters: int
    total_px_calls: int
    px_time_sec: float
    total_time_sec: float
    px_backend: str


def hard_threshold_normalize(x: np.ndarray, k: int, A0: np.ndarray | None = None) -> np.ndarray:
    """Exact global minimizer T_k(x) of ||y - x||_2^2 s.t. ||y||_2 = 1, ||y||_0 <= k."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    n = xv.shape[0]
    k_eff = min(max(1, int(k)), n)
    if k_eff == n:
        y = xv.copy()
    else:
        idx = np.argpartition(np.abs(xv), n - k_eff)[n - k_eff :]
        y = np.zeros(n, dtype=np.float64)
        y[idx] = xv[idx]
    nrm = float(linalg.norm(y))
    if nrm <= 1e-15:
        y = np.zeros(n, dtype=np.float64)
        j0 = int(np.argmax(np.diag(A0))) if A0 is not None else 0
        y[j0] = 1.0
        return y
    return y / nrm


def _polish_quadratic_on_support(
    support: np.ndarray,
    M: np.ndarray,
    A0: np.ndarray,
    phi: float,
    ftol: float = 1e-13,
) -> np.ndarray | None:
    """Exact restricted quadratic solve on fixed support S over {||u||_2 = 1, u^T A0_S u >= phi}."""
    n = A0.shape[0]
    S = np.asarray(support, dtype=int)
    if len(S) == 0:
        return None
    A0_S = symmetrize(A0[np.ix_(S, S)])
    ev, V = linalg.eigh(A0_S, check_finite=False)
    if float(np.max(ev)) < phi - 1e-9:
        return None

    H_S = symmetrize(M[np.ix_(S, S)])
    _, evecs_H = linalg.eigh(H_S, check_finite=False)
    u0 = evecs_H[:, 0]
    if float(u0 @ (A0_S @ u0)) >= phi:
        u = u0
    else:
        lam_lo, lam_hi = 0.0, 1.0
        for _ in range(60):
            _, evec = linalg.eigh(H_S - lam_hi * A0_S, check_finite=False)
            if float(evec[:, 0] @ (A0_S @ evec[:, 0])) >= phi:
                break
            lam_hi *= 2.0
        u = V[:, -1]
        for _ in range(60):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            _, evec = linalg.eigh(H_S - lam_mid * A0_S, check_finite=False)
            if float(evec[:, 0] @ (A0_S @ evec[:, 0])) >= phi:
                u = evec[:, 0]
                lam_hi = lam_mid
            else:
                lam_lo = lam_mid
            if (lam_hi - lam_lo) <= ftol * max(1.0, lam_hi):
                break

    u = u / max(1e-15, float(linalg.norm(u)))
    x_full = np.zeros(n, dtype=np.float64)
    x_full[S] = u
    return x_full


def _estimate_manifold_kkt_residual(
    x: np.ndarray,
    grad_f: np.ndarray,
    A0: np.ndarray,
    phi: float,
) -> float:
    """Compute projected KKT stationarity on active support S and unit sphere."""
    S = np.flatnonzero(np.abs(x) > 1e-12)
    if len(S) == 0:
        return float("inf")
    xS = x[S]
    gS = grad_f[S]
    aS = (A0 @ x)[S]
    q_val = float(x @ (A0 @ x))
    primal_viol = max(0.0, phi - q_val)

    g_tan = gS - float(xS @ gS) * xS
    a_tan = aS - float(xS @ aS) * xS
    if q_val > phi + 1e-8:
        lam = 0.0
    else:
        denom = float(a_tan @ a_tan)
        lam = max(0.0, float(g_tan @ a_tan) / (2.0 * denom)) if denom > 1e-20 else 0.0
    stat = float(linalg.norm(g_tan - 2.0 * lam * a_tan))
    comp = abs(lam * (q_val - phi))
    return max(stat, primal_viol, comp)


def solve_pd_bcd(
    A0: np.ndarray,
    M: np.ndarray,
    phi: float,
    k: int,
    px_backend: Literal["dual1d", "sdp"] = "dual1d",
    rho_init: float | None = None,
    rho_mult: float = 2.0,
    rho_max: float = 1e10,
    max_outer: int = 40,
    max_inner: int = 80,
    inner_tol: float = 1e-6,
    consensus_tol: float = 1e-6,
    polish: bool = True,
    x_init: np.ndarray | None = None,
) -> PDBCDResult:
    """Solve Stage 1 2-block Predictability PD-BCD: min x^T M x + rho ||x - y||_2^2."""
    t_start = time.perf_counter()
    A0_s = symmetrize(np.asarray(A0, dtype=np.float64))
    M_s = symmetrize(np.asarray(M, dtype=np.float64))
    n = A0_s.shape[0]
    phi_f = float(phi)

    def call_px(H: np.ndarray, b: np.ndarray, factor=None):
        if px_backend == "dual1d":
            return solve_px_dual1d(H, b, A0_s, phi_f, factor=factor)
        if px_backend == "sdp":
            return solve_px_sdp(H, b, A0_s, phi_f)
        raise ValueError(f"Unknown px_backend: {px_backend}")

    if x_init is not None:
        x = np.asarray(x_init, dtype=np.float64).ravel().copy()
        if float(linalg.norm(x)) > 1e-15:
            x /= float(linalg.norm(x))
    else:
        _, evecs_0 = linalg.eigh(A0_s, check_finite=False)
        x = evecs_0[:, -1].copy()
    y = hard_threshold_normalize(x, k, A0_s)

    evM = linalg.eigh(M_s, eigvals_only=True, check_finite=False)
    min_safe_rho = max(1e-2, 0.1 * float(np.max(evM)))
    rho = max(float(rho_init), min_safe_rho) if rho_init is not None else min_safe_rho

    I_n = np.eye(n, dtype=np.float64)
    total_inner = 0
    total_px_calls = 0
    px_time = 0.0
    outer_iters = 0
    cons_err = float("inf")

    for outer in range(1, max_outer + 1):
        outer_iters = outer
        prev_pen = float("inf")
        H_outer = 2.0 * (M_s + rho * I_n)
        factor_outer = prepare_dual1d_factor(H_outer, A0_s) if px_backend == "dual1d" else None

        for inner in range(1, max_inner + 1):
            total_inner += 1
            x_prev = x.copy()

            b_vec = 2.0 * rho * y
            t0 = time.perf_counter()
            px_res = call_px(H_outer, b_vec, factor=factor_outer)
            px_time += time.perf_counter() - t0
            total_px_calls += 1
            x = px_res.x

            y = hard_threshold_normalize(x, k, A0_s)

            pen_val = predictability_objective(x, M_s) + rho * float(np.sum((x - y) ** 2))
            cons_err = float(linalg.norm(x - y))
            rel_obj = (
                abs(prev_pen - pen_val) / max(1.0, abs(prev_pen))
                if np.isfinite(prev_pen)
                else float("inf")
            )
            rel_x = float(linalg.norm(x - x_prev)) / max(1.0, float(linalg.norm(x_prev)))
            prev_pen = pen_val
            if inner >= 2 and max(rel_obj, rel_x) <= inner_tol:
                break

        y_var = float(y @ (A0_s @ y))
        if cons_err <= consensus_tol and y_var >= phi_f - 1e-7:
            break
        if rho >= rho_max:
            break
        rho = min(rho_max, rho * rho_mult)

    x_final = y.copy()
    if polish or float(x_final @ (A0_s @ x_final)) < phi_f - 1e-8:
        supp = np.flatnonzero(np.abs(x_final) > 1e-12)
        polished = _polish_quadratic_on_support(supp, M_s, A0_s, phi_f)
        if polished is not None and float(polished @ (A0_s @ polished)) >= phi_f - 1e-8:
            needs_repair = float(x_final @ (A0_s @ x_final)) < phi_f - 1e-8
            if needs_repair or (
                polish
                and predictability_objective(polished, M_s)
                <= predictability_objective(x_final, M_s) + 1e-9
            ):
                x_final = polished

    var_final = float(x_final @ (A0_s @ x_final))
    norm2_final = float(linalg.norm(x_final))
    card_final = int(np.sum(np.abs(x_final) > 1e-10))
    feasible = bool(
        abs(norm2_final - 1.0) <= 1e-7 and card_final <= k and var_final >= phi_f - 1e-7
    )
    kkt_res = _estimate_manifold_kkt_residual(
        x_final, predictability_gradient(x_final, M_s), A0_s, phi_f
    )
    total_time = time.perf_counter() - t_start

    return PDBCDResult(
        x=x_final,
        y=y,
        objective=predictability_objective(x_final, M_s),
        variance=var_final,
        feasible=feasible,
        cardinality=card_final,
        norm2=norm2_final,
        kkt_residual=kkt_res,
        consensus_error=cons_err if np.isfinite(cons_err) else 0.0,
        outer_iters=outer_iters,
        total_inner_iters=total_inner,
        total_px_calls=total_px_calls,
        px_time_sec=px_time,
        total_time_sec=total_time,
        px_backend=px_backend,
    )

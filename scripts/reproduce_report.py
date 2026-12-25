"""Reproduce Table 1 (Stage 1 PD-BCD timing) and Table 2 (12 cold-start P_x certifications).

Runs strictly offline against the bundled CSVs in data/:
  - rates_ust_yields.csv
  - commodities_term.csv
  - crypto_basket.csv

Writes (unless --no-save is passed):
  - results/benchmark_results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import clarabel
import cvxpy as cp
import numpy as np
import pandas as pd
import scipy
from scipy import linalg

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdbcd_dual1d import (  # noqa: E402
    compute_autocovariances,
    compute_predictability_matrix,
    prepare_dual1d_factor,
    solve_pd_bcd,
    solve_px_dual1d,
    solve_px_sdp,
    spectral_normalize,
)
from pdbcd_dual1d._utils import symmetrize  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
DEFAULT_RESULTS_PATH = REPO_ROOT / "results" / "benchmark_results.json"

DOMAIN_SPECS: dict[str, tuple[Path, int, float | None]] = {
    "rates": (DATA_DIR / "rates_ust_yields.csv", 3, 0.002),
    "commodities": (DATA_DIR / "commodities_term.csv", 4, 0.0025),
    "crypto": (DATA_DIR / "crypto_basket.csv", 4, None),
}

TRAIN_FRAC = 0.70
DUAL_TOL = 1e-13
SDP_TOL = 1e-10


def _certify_cold_start(
    H: np.ndarray,
    b: np.ndarray,
    A0: np.ndarray,
    phi: float,
    label: str,
) -> dict[str, Any]:
    """Compare cold-start 1D dual solver against CLARABEL homogenized SDP."""
    H_s = symmetrize(H)
    A0_s = symmetrize(A0)

    t0 = time.perf_counter()
    sol_dual = solve_px_dual1d(H_s, b, A0_s, phi, tol=DUAL_TOL)
    dual_ms = 1e3 * (time.perf_counter() - t0)
    if not sol_dual.converged:
        raise RuntimeError(f"1D dual failed on {label}: {sol_dual.status}")

    fac = prepare_dual1d_factor(H_s, A0_s)
    lam_bar = float(1.0 / fac.mu[0]) if float(fac.mu[0]) > 0.0 else float("inf")

    t0 = time.perf_counter()
    sol_sdp = solve_px_sdp(H_s, b, A0_s, phi)
    sdp_ms = 1e3 * (time.perf_counter() - t0)

    return {
        "label": label,
        "case": sol_dual.case,
        "n_iter": int(sol_dual.n_iter),
        "phi": float(phi),
        "lam_star": float(sol_dual.lam),
        "lam_bar": lam_bar,
        "duality_gap": float(sol_dual.duality_gap),
        "kkt_residual": float(sol_dual.kkt_residual),
        "abs_delta_J_vs_sdp": float(abs(sol_dual.primal_obj - sol_sdp.primal_obj)),
        "sdp_status": sol_sdp.status,
        "sdp_converged": bool(sol_sdp.converged),
        "dual_ms": float(dual_ms),
        "sdp_ms": float(sdp_ms),
        "single_shot_speedup": float(sdp_ms / max(dual_ms, 1e-9)),
    }


def _run_domain(name: str, csv_path: Path, k: int, phi_fixed: float | None) -> dict[str, Any]:
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    if df.isna().any().any():
        raise ValueError(f"NaNs detected in {csv_path}")
    Y = df.to_numpy(dtype=np.float64)
    T, n = Y.shape
    T_train = int(round(TRAIN_FRAC * T))
    Y_train = Y[:T_train]

    A0_raw, A1_raw = compute_autocovariances(Y_train, max_lag=1)
    M_raw = compute_predictability_matrix(A0_raw, A1_raw)
    A0_p, M_p, _, cond_A0 = spectral_normalize(A0_raw, M_raw)

    if phi_fixed is not None:
        phi_bcd = float(phi_fixed)
    else:
        ev_A0p = np.sort(linalg.eigh(A0_p, eigvals_only=True, check_finite=False))
        phi_bcd = float(np.clip(np.quantile(ev_A0p, 0.55), 0.01, 0.12))

    # Canonical sparse anchor y_anchor from unpolished Stage 1 PD-BCD
    anchor_res = solve_pd_bcd(A0_p, M_p, phi_bcd, k=k, px_backend="dual1d", polish=False)
    y_anchor = anchor_res.y.copy()

    # Table 1: End-to-end Stage 1 PD-BCD timing (6 outer x 12 inner = 72 calls)
    t0 = time.perf_counter()
    bcd_dual = solve_pd_bcd(
        A0_p, M_p, phi_bcd, k=k, px_backend="dual1d", max_outer=6, max_inner=12, polish=True
    )
    dual_total_ms = 1e3 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    bcd_sdp = solve_pd_bcd(
        A0_p, M_p, phi_bcd, k=k, px_backend="sdp", max_outer=6, max_inner=12, polish=True
    )
    sdp_total_ms = 1e3 * (time.perf_counter() - t0)

    table1 = {
        "k": int(k),
        "phi_norm": float(phi_bcd),
        "calls": int(bcd_dual.total_px_calls),
        "dual_objective": float(bcd_dual.objective),
        "sdp_objective": float(bcd_sdp.objective),
        "sdp_total_ms": float(sdp_total_ms),
        "dual_total_ms": float(dual_total_ms),
        "total_speedup": float(sdp_total_ms / max(dual_total_ms, 1e-9)),
        "px_speedup": float(bcd_sdp.px_time_sec / max(bcd_dual.px_time_sec, 1e-12)),
        "abs_obj_diff": float(abs(bcd_dual.objective - bcd_sdp.objective)),
    }

    # Table 2: Four cold-start (P_x) operating points per domain
    ev_M = linalg.eigh(M_p, eigvals_only=True, check_finite=False)
    lmax_M = float(np.max(ev_M))

    rho_act = float(max(0.05, 0.25 * lmax_M))
    H_act = 2.0 * (M_p + rho_act * np.eye(n, dtype=np.float64))
    b_act = 2.0 * rho_act * y_anchor
    x_act = linalg.solve(H_act, b_act, assume_a="pos")
    g0_act = float(x_act @ (A0_p @ x_act))
    phi_act = float(max(2.5 * g0_act, g0_act + 0.08))
    c_active = _certify_cold_start(H_act, b_act, A0_p, phi_act, f"{name}_active")

    rho_stiff = float(max(0.5, 2.0 * lmax_M))
    H_stiff = 2.0 * (M_p + rho_stiff * np.eye(n, dtype=np.float64))
    b_stiff = 2.0 * rho_stiff * y_anchor
    x_stiff = linalg.solve(H_stiff, b_stiff, assume_a="pos")
    g0_stiff = float(x_stiff @ (A0_p @ x_stiff))
    phi_stiff = float(max(1.6 * g0_stiff, g0_stiff + 0.04))
    c_stiff = _certify_cold_start(H_stiff, b_stiff, A0_p, phi_stiff, f"{name}_stiff_rho")

    phi_inact = float(max(1e-5, 0.5 * g0_act))
    c_inactive = _certify_cold_start(H_act, b_act, A0_p, phi_inact, f"{name}_inactive")

    sub_len = min(252, T_train)
    A0_sub_raw, A1_sub_raw = compute_autocovariances(Y_train[-sub_len:], max_lag=1)
    M_sub_raw = compute_predictability_matrix(A0_sub_raw, A1_sub_raw)
    A0_sub_p, M_sub_p, _, _ = spectral_normalize(A0_sub_raw, M_sub_raw)
    lmax_M_sub = float(np.max(linalg.eigh(M_sub_p, eigvals_only=True, check_finite=False)))
    rho_sub = float(max(0.05, 0.25 * lmax_M_sub))
    H_sub = 2.0 * (M_sub_p + rho_sub * np.eye(n, dtype=np.float64))
    b_sub = 2.0 * rho_sub * y_anchor
    x_sub = linalg.solve(H_sub, b_sub, assume_a="pos")
    g0_sub = float(x_sub @ (A0_sub_p @ x_sub))
    phi_sub = float(max(2.5 * g0_sub, g0_sub + 0.08))
    c_subwin = _certify_cold_start(H_sub, b_sub, A0_sub_p, phi_sub, f"{name}_subwin_252d")

    cases = {
        "active": c_active,
        "stiff_rho": c_stiff,
        "inactive": c_inactive,
        "subwin_252d": c_subwin,
    }
    active_iters = [v["n_iter"] for k_c, v in cases.items() if k_c != "inactive"]
    speedups = [v["single_shot_speedup"] for v in cases.values()]
    summary = {
        "n": int(n),
        "cond_A0": float(cond_A0),
        "active_iter_min": int(min(active_iters)),
        "active_iter_max": int(max(active_iters)),
        "inactive_iters": int(c_inactive["n_iter"]),
        "max_gap": float(max(v["duality_gap"] for v in cases.values())),
        "max_kkt": float(max(v["kkt_residual"] for v in cases.values())),
        "max_delta_J_sdp": float(max(v["abs_delta_J_vs_sdp"] for v in cases.values())),
        "min_speedup": float(min(speedups)),
        "max_speedup": float(max(speedups)),
        "any_sdp_inaccurate": bool(any(not v["sdp_converged"] for v in cases.values())),
    }

    return {
        "domain": name,
        "table1_pdbcd_timing": table1,
        "table2_summary": summary,
        "table2_cases": cases,
    }


def _warmup_clarabel(seed: int) -> None:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    Hw = (Q * rng.uniform(0.5, 3.0, 8)) @ Q.T
    Aw = (Q * rng.uniform(0.1, 2.0, 8)) @ Q.T
    bw = rng.normal(size=8)
    xu = np.linalg.solve(Hw, bw)
    _ = solve_px_sdp(Hw, bw, Aw, float(xu @ (Aw @ xu)) + 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 1 and Table 2 report benchmarks.")
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=list(DOMAIN_SPECS.keys()),
        default=list(DOMAIN_SPECS.keys()),
        help="Subset of bundled domains to evaluate (default: all three).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Fixed RNG seed for CLARABEL warmup (default: 7).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Output JSON path (default: results/benchmark_results.json).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print benchmark tables without writing JSON output.",
    )
    args = parser.parse_args()

    _warmup_clarabel(args.seed)

    results: dict[str, dict[str, Any]] = {}
    for name in args.domains:
        csv_path, k, phi_fixed = DOMAIN_SPECS[name]
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing bundled CSV: {csv_path}")
        results[name] = _run_domain(name, csv_path, k, phi_fixed)

    print("\nTable 1: End-to-End Stage 1 PD-BCD Timing (6 outer x 12 inner = 72 calls)")
    print(
        f"{'Domain':<13} {'Calls':>5} {'SDP (ms)':>9} {'1D (ms)':>9} {'Total x':>8} {'(P_x) x':>8} {'|dObj|':>9}"
    )
    for name, d in results.items():
        t1 = d["table1_pdbcd_timing"]
        print(
            f"{name:<13} {t1['calls']:>5d} {t1['sdp_total_ms']:>9.1f} {t1['dual_total_ms']:>9.1f} "
            f"{t1['total_speedup']:>7.1f}x {t1['px_speedup']:>7.1f}x {t1['abs_obj_diff']:>9.2e}"
        )

    print("\nTable 2: Cold-Start (P_x) Certification Summary (12 operating points)")
    print(
        f"{'Domain':<13} {'kappa(A0)':>10} {'Act It':>7} {'Max Gap':>10} "
        f"{'Max KKT':>10} {'Max|dJ|':>10} {'Speedup':>13} {'SDP Warn'}"
    )
    for name, d in results.items():
        s = d["table2_summary"]
        it_str = (
            f"{s['active_iter_min']}"
            if s["active_iter_min"] == s["active_iter_max"]
            else f"{s['active_iter_min']}-{s['active_iter_max']}"
        )
        sp_str = f"{s['min_speedup']:.1f}x-{s['max_speedup']:.1f}x"
        print(
            f"{name:<13} {s['cond_A0']:>10.1f} {it_str:>7} {s['max_gap']:>10.2e} "
            f"{s['max_kkt']:>10.2e} {s['max_delta_J_sdp']:>10.2e} {sp_str:>13} {s['any_sdp_inaccurate']}"
        )

    payload = {
        "metadata": {
            "python_version": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "cvxpy_version": cp.__version__,
            "clarabel_version": clarabel.__version__,
            "seed": int(args.seed),
            "train_frac": TRAIN_FRAC,
            "dual_tol": DUAL_TOL,
            "sdp_tol": SDP_TOL,
        },
        "domains": results,
    }
    if not args.no_save:
        out_path = args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

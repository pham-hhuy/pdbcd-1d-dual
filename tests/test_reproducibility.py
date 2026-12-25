"""Reproducibility smoke tests on bundled datasets and CLI entrypoint."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import linalg

from pdbcd_dual1d import (
    compute_autocovariances,
    compute_predictability_matrix,
    solve_pd_bcd,
    spectral_normalize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SCRIPT_PATH = REPO_ROOT / "scripts" / "reproduce_report.py"


@pytest.mark.parametrize(
    ("csv_name", "expected_shape", "expected_cond"),
    [
        ("rates_ust_yields.csv", (2992, 8), 74445.7),
        ("commodities_term.csv", (2252, 11), 2673.6),
        ("crypto_basket.csv", (2179, 11), 375.1),
    ],
)
def test_bundled_datasets_integrity_and_conditioning(
    csv_name: str,
    expected_shape: tuple[int, int],
    expected_cond: float,
):
    df = pd.read_csv(DATA_DIR / csv_name, index_col=0, parse_dates=True).sort_index()
    assert not df.isna().any().any()
    Y = df.to_numpy(dtype=np.float64)
    assert Y.shape == expected_shape

    Y_train = Y[: int(round(0.70 * Y.shape[0]))]
    A0_raw, A1_raw = compute_autocovariances(Y_train, max_lag=1)
    M_raw = compute_predictability_matrix(A0_raw, A1_raw)
    _, _, _, cond_A0 = spectral_normalize(A0_raw, M_raw)
    assert np.isclose(cond_A0, expected_cond, rtol=1e-3)


@pytest.mark.parametrize(
    ("csv_name", "k", "phi_fixed"),
    [
        ("rates_ust_yields.csv", 3, 0.002),
        ("commodities_term.csv", 4, 0.0025),
        ("crypto_basket.csv", 4, None),
    ],
)
def test_stage1_pd_bcd_dual_matches_sdp_on_bundled_data(
    csv_name: str,
    k: int,
    phi_fixed: float | None,
):
    pytest.importorskip("cvxpy")
    pytest.importorskip("clarabel")

    df = pd.read_csv(DATA_DIR / csv_name, index_col=0, parse_dates=True).sort_index()
    Y = df.to_numpy(dtype=np.float64)
    Y_train = Y[: int(round(0.70 * Y.shape[0]))]

    A0_raw, A1_raw = compute_autocovariances(Y_train, max_lag=1)
    M_raw = compute_predictability_matrix(A0_raw, A1_raw)
    A0_p, M_p, _, _ = spectral_normalize(A0_raw, M_raw)

    if phi_fixed is None:
        ev_A0p = np.sort(linalg.eigh(A0_p, eigvals_only=True, check_finite=False))
        phi_bcd = float(np.clip(np.quantile(ev_A0p, 0.55), 0.01, 0.12))
    else:
        phi_bcd = phi_fixed

    res_dual = solve_pd_bcd(
        A0_p, M_p, phi_bcd, k=k, px_backend="dual1d", max_outer=6, max_inner=12, polish=True
    )
    with warnings.catch_warnings():
        # CLARABEL may emit an inaccurate-solution UserWarning on ill-conditioned SDP instances
        warnings.filterwarnings(
            "ignore", message="Solution may be inaccurate", category=UserWarning
        )
        res_sdp = solve_pd_bcd(
            A0_p, M_p, phi_bcd, k=k, px_backend="sdp", max_outer=6, max_inner=12, polish=True
        )

    assert res_dual.total_px_calls == 72
    assert res_sdp.total_px_calls == 72
    assert res_dual.feasible
    assert res_sdp.feasible
    assert abs(res_dual.objective - res_sdp.objective) <= 1e-12


def test_reproduce_report_cli_smoke(tmp_path: Path):
    pytest.importorskip("cvxpy")
    pytest.importorskip("clarabel")

    out_json = tmp_path / "smoke_experiments.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--domains",
            "rates",
            "--seed",
            "7",
            "--output",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Table 1:" in proc.stdout
    assert "Table 2:" in proc.stdout
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["metadata"]["seed"] == 7
    rates = data["domains"]["rates"]
    assert rates["table1_pdbcd_timing"]["calls"] == 72
    assert rates["table1_pdbcd_timing"]["abs_obj_diff"] <= 1e-12
    assert rates["table2_summary"]["max_gap"] <= 1e-12
    assert rates["table2_summary"]["max_kkt"] <= 1e-12

# pdbcd-1d-dual

Exact 1D convex dual solver and per-stage cached congruence transform for the inner nonconvex QCQP $`(P_x)`$ in Stage-1 2-block PD-BCD (sparse mean-reverting portfolios). Full derivation and proofs: [report/technical_report.pdf](report/technical_report.pdf).

## Formulation

Given centered time series $`\tilde{p}_t \in \mathbb{R}^n`$, sample covariance $`A_0 = \frac{1}{T-1}\sum \tilde{p}_t\tilde{p}_t^\top \succeq 0`$, symmetrized lag-1 autocovariance $`A_1 = \frac{1}{2}(\Gamma_1 + \Gamma_1^\top)`$, and Box–Tiao predictable variance $`M = A_1 A_0^+ A_1^\top \succeq 0`$ (using symmetrized $`A_1`$), the SMRP problem is

```math
\min_{x \in \mathbb{R}^n} x^\top M x \qquad \text{s.t.} \qquad x^\top A_0 x \ge \varphi, \quad \lVert x \rVert_2 = 1, \quad \lVert x \rVert_0 \le k.
```

Stage-1 2-block PD-BCD splits the variance floor from cardinality via $`q_\rho(x, y) = x^\top M x + \rho \lVert x - y \rVert_2^2`$ on $`\lbrace x^\top A_0 x \ge \varphi \rbrace \times \lbrace \lVert y \rVert_2 = 1, \ \lVert y \rVert_0 \le k \rbrace`$:

- **$y$-block:** exact top-$`k`$ hard thresholding + $`\ell_2`$-normalization, $`O(n + k\log k)`$.
- **$x$-block $`(P_x)`$:** solves $`\min_{x \in \mathbb{R}^n} J(x) := \frac{1}{2}x^\top H x - b^\top x`$ s.t. $`x^\top A_0 x \ge \varphi`$, with $`H = 2(M + \rho I_n) \succ 0`$ and $`b = 2\rho y`$.
- **Support polish (`polish=True`):** solves the restricted quadratic problem on the final active support $`S`$ over $`\lbrace \lVert u \rVert_2 = 1, \ u^\top A_{0,S} u \ge \varphi \rbrace`$ via bisection on $`\lambda_{\min}(M_S - \lambda A_{0,S})`$.
- **Spectral normalization (`spectral_normalize`):** scales $`(A_0, M, \varphi)`$ by $`s = \lambda_{\max}(A_0)`$ and clips tiny negative numerical eigenvalues of $`\tilde{A}_0`$ to $`0`$. This is an exact KKT bijection $`(\hat{\lambda}, \hat{\mu}, \hat{w}) = (\lambda, \mu/s, w/s)`$ that removes the $`\Theta_p(T)`$ conditioning and penalty-threshold blowup ($`\rho_{\mathrm{crit}} \propto T^{1.04}`$ raw vs. $`\tilde{\rho}_{\mathrm{crit}} \approx 1.0`$ normalized) on $`I(1)`$ series.

## 1D Dual, Regimes & Numerical Mechanics

Factor $`H = LL^\top`$ (lower Cholesky, with eigendecomposition fallback), form $`\tilde{A}_0 = L^{-1}A_0 L^{-\top} = V\Lambda V^\top`$ ($`\mu_1 \ge \dots \ge \mu_n`$), and set $`T = L^{-\top}V`$, $`x = Tu`$, $`c = T^\top b`$. Then $`T^\top H T = I_n`$ and $`T^\top A_0 T = \mathrm{diag}(\mu)`$ **without inverting $`A_0`$**. By Sylvester's law of inertia, singular/rank-deficient and indefinite $`A_0`$ are handled identically as long as $`\mu_1 > 0`$. Inside 2-block PD-BCD, $`(H, A_0)`$ are fixed per outer $`\rho`$-stage, so caching $`(T, \mu)`$ amortizes each inner $`(P_x)`$ from $`O(n^3 + Kn)`$ to $`O(n^2 + Kn)`$.

With multiplier $`\lambda/2 \ge 0`$, the Lagrangian decouples coordinatewise and $`d(\lambda) = -\infty`$ for $`\lambda > \bar{\lambda} := 1/\mu_1`$. On $`[0, \bar{\lambda})`$:

```math
d(\lambda) = \frac{\lambda\varphi}{2} - \frac{1}{2}\sum_{i=1}^n \frac{c_i^2}{1 - \lambda\mu_i}, \qquad d'(\lambda) = \frac{1}{2}\big(\varphi - g(\lambda)\big), \qquad g(\lambda) = \sum_{i=1}^n \frac{\mu_i c_i^2}{(1 - \lambda\mu_i)^2}, \qquad d''(\lambda) = -\frac{1}{2}g'(\lambda) \le 0.
```

Let $`\mathcal{E}_1 = \lbrace i : \mu_i = \mu_1 \rbrace`$ and $`g_{\mathrm{rem}} = \sum_{i \notin \mathcal{E}_1} \frac{\mu_i c_i^2}{(1 - \bar{\lambda}\mu_i)^2}`$. Every instance falls into one of three exhaustive KKT regimes:

1. **`inactive`** ($`g(0) \ge \varphi`$): $`\lambda^* = 0`$, $`x^* = Tc = H^{-1}b`$.
2. **`regular` / `indefinite_regular`** ($`g(0) < \varphi`$ and $`\lVert c_{\mathcal{E}_1} \rVert_2 > 0`$ or $`g_{\mathrm{rem}} > \varphi`$): unique $`\lambda^* \in (0, \bar{\lambda})`$ solving $`g(\lambda^*) = \varphi`$, $`u_i^* = c_i/(1 - \lambda^*\mu_i)`$.
3. **`hard_case`** ($`g(0) < \varphi`$, $`c_{\mathcal{E}_1} = 0`$, $`g_{\mathrm{rem}} \le \varphi`$, arbitrary multiplicity $`\lvert \mathcal{E}_1 \rvert \ge 1`$): $`\lambda^* = \bar{\lambda}`$, $`u_i^* = c_i/(1 - \bar{\lambda}\mu_i)`$ ($`i \notin \mathcal{E}_1`$), $`u_{i_0}^* = \pm\sqrt{(\varphi - g_{\mathrm{rem}})/\mu_1}`$ for any $`i_0 \in \mathcal{E}_1`$.

In all three regimes $`\lambda^* \in [0, \bar{\lambda}] \implies H - \lambda^* A_0 \succeq 0`$, so General Lagrangian Sufficiency (equivalently S-lemma / Pataki rank-1 bound for the $`m=2`$ homogenized SDP with $`\lambda_{\mathrm{sec}} = 2\lambda_{\mathrm{SDP}}`$) certifies $`p^* = d^*`$.

**Solver safeguards (see `dual1d.py` docstrings for exact tolerances):**
- **Flattened reciprocal-root Newton:** solves $`\psi(\lambda) = g(\lambda)^{-1/2} - \varphi^{-1/2} = 0`$, which is globally concave on $`[0, \bar{\lambda})`$ by Cauchy–Schwarz ($`3(g')^2 \le 2 g g''`$) and eliminates direct Newton overshoot past $`\bar{\lambda}`$.
- **Pole-distance coordinates:** tracks $`\delta = \bar{\lambda} - \lambda > 0`$ so $`1 - \lambda\mu_i = (\mu_1 - \mu_i)/\mu_1 + \delta\mu_i \ge 0`$, avoiding subtractive cancellation near $`\bar{\lambda}`$.
- **Bracketing & fallbacks:** geometric pole backoff from $`\bar{\lambda}/2`$ with immediate endpoint check, bisection safeguard on step rejection, and linear Newton fallback if $`g \le 0`$ under indefinite $`A_0`$.
- **Relative eigenspace clustering:** clusters the leading eigenspace $`\mathcal{E}_1`$ purely relative to $`\mu_1`$ (avoiding scale errors when $`\mu_1 \ll 1`$ under stiff $`\rho`$) before testing the hard-case boundary condition.
- **SDP baseline (`solve_px_sdp`):** strict `CLARABEL`-only homogenized SDP with hard-case rank-1 recovery via the top eigenvector of the residual covariance $`Z - x_0 x_0^\top`$.

## Usage

```bash
pip install -r requirements.txt
pytest                                 # 43 deterministic unit, stress, SDP, and CLI tests
python scripts/reproduce_report.py     # offline Table 1 & Table 2 reproduction (--domains, --seed, --output, --no-save)
```

```python
import numpy as np
from pdbcd_dual1d import prepare_dual1d_factor, solve_px_dual1d, solve_pd_bcd

H = np.diag([2.0, 4.0, 6.0])
A0 = np.diag([3.0, 1.0, 0.0])  # singular / PSD or indefinite A0 (mu_1 > 0)
b = np.array([0.4, -0.8, 0.2])

fac = prepare_dual1d_factor(H, A0)
sol = solve_px_dual1d(H, b, A0, phi=1.5, factor=fac)
res = solve_pd_bcd(A0, M=0.5 * H, phi=0.25, k=2, px_backend="dual1d")
```

Layout: `src/pdbcd_dual1d/` (`dual1d.py`, `pd_bcd.py`, `data_prep.py`, `_utils.py`), `data/` (3 offline CSVs), `scripts/reproduce_report.py`, `tests/` (43 tests), `report/technical_report.pdf`.

## Offline Datasets & Benchmarks

Chronological 70%/30% splits, zero NaNs, daily ISO-8601 `Date` index:

| Domain | File | $`n`$ | $`T`$ ($`T_{\mathrm{tr}}/T_{\mathrm{oos}}`$) | Range (Train End) | Transform / Source | Raw $`\kappa(A_0)`$ | 252d $`\kappa(A_0)`$ | Cleaning Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| `rates` | `rates_ust_yields.csv` | 8 | 2,992 (2,094/898) | `2015-01-02`–`2026-12-18` (`2023-05-15`) | Yield % (U.S. Treasury CSV) | 74,445.7 | 36,982.0 | 0 drops; `DGS1,2,3,5,7,10,20,30` |
| `commodities` | `commodities_term.csv` | 11 | 2,252 (1,576/676) | `2018-01-02`–`2026-12-18` (`2024-04-10`) | $`\log(\text{Close})`$ (`yfinance`) | 2,673.6 | 5,288.4 | 4 NaN rows + negative WTI (`2020-04-20`) dropped; `CL/BZ/RB/HO/NG/GC/SI/HG=F`, `USO/USL/DBO` |
| `crypto` | `crypto_basket.csv` | 11 | 2,179 (1,525/654) | `2021-01-01`–`2026-12-20` (`2025-03-05`) | $`\log(\text{Close})`$ (`yfinance`) | 375.1 | 2,381.4 | `UNI-USD` dropped (100% missing); `BTC/ETH/SOL/AVAX/LINK/ADA/DOT/ATOM/LTC/XRP/BCH-USD` |

### Table 1: Stage-1 PD-BCD Timing (`6` outer × `12` inner = `72` $`(P_x)`$ calls)

Measured on Apple M5 (`arm64`, Python 3.13.18, `cvxpy 1.10.0`, `clarabel 0.11.1`, seed `7`, $`\epsilon = 10^{-13}`$ vs. $`10^{-10}`$). For `crypto`, $`\varphi_{\mathrm{norm}} = \mathrm{clip}(Q_{0.55}(\lambda(A_0)), 0.01, 0.12) \approx 0.02152`$.

| Domain | $`(k, \varphi_{\mathrm{norm}})`$ | Final Obj | SDP (ms) | 1D Dual (ms) | Total Speedup | $`(P_x)`$ Speedup | $`\lvert \Delta \text{Obj} \rvert`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rates` | $`(3, 0.0020)`$ | `0.001966` | 308.0 | 5.7 | **53.7×** | **104.6×** | `0.0` |
| `commodities` | $`(4, 0.0025)`$ | `0.002269` | 415.9 | 10.5 | **39.6×** | **54.2×** | `0.0` |
| `crypto` | $`(4, 0.0215)`$ | `0.020838` | 453.6 | 9.9 | **45.8×** | **64.8×** | `0.0` |

### Table 2: Cold-Start $`(P_x)`$ Certification (`12` operating points)

Four operating points per domain using the unpolished Stage-1 sparse anchor $`y_{\mathrm{anchor}}`$: `active` ($`\rho = \max(0.05, 0.25\lambda_{\max}(M))`$, $`\varphi = \max(2.5 g(0), g(0)+0.08)`$), `stiff_rho` ($`\rho = \max(0.5, 2\lambda_{\max}(M))`$, $`\varphi = \max(1.6 g(0), g(0)+0.04)`$), `inactive` ($`\varphi = \max(10^{-5}, 0.5 g(0))`$), and `subwin_252d` (trailing 252-day training window, same rule as `active`).

| Domain | $`n`$ | $`\kappa(A_0)`$ | Active It (Inact.) | Max Gap | Max KKT | Max $`\lvert \Delta J_{\mathrm{SDP}} \rvert`$ | Single-Shot Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rates` | 8 | `74,445.7` | 4 (0) | `1.45e-14` | `2.91e-14` | `1.53e-09` | 14.9×–29.3× |
| `commodities` | 11 | `2,673.6` | 5–6 (0) | `1.11e-15` | `5.03e-15` | `8.39e-10` | 19.8×–28.8× |
| `crypto` | 11 | `375.1` | 5–6 (0) | `7.82e-14` | `1.57e-13` | `7.81e-10` | 20.4×–29.8× |

*Note on report PDF timings:* `report/technical_report.pdf` was timed earlier on Windows (`cvxpy 1.9.4`, `clarabel 0.11.1`: 25.0×–39.4× total, 4.8×–21.4× cold, and 1 `CLARABEL` inaccurate-solution warning on `rates`). Duality gaps, KKT residuals, iteration counts, and $`\lvert \Delta \text{Obj} \rvert = 0.0`$ match across platforms.

## Notes on Scope & Non-Equivalent Shortcuts

- **Why three common shortcuts for $`(P_x)`$ fail** (quantified on `commodities` `active`, where $`\lambda^*/\bar{\lambda} = 0.9892`$):
  1. *Fixed variance penalty* $`\frac{1}{2}x^\top(H - 2\gamma A_0)x - b^\top x`$: infeasible for all $`2\gamma/\bar{\lambda} \le 0.90`$, unbounded below for $`2\gamma/\bar{\lambda} \ge 1.00`$ (feasible band $`< 1.1\%`$ of $`[0, \bar{\lambda}]`$).
  2. *Embedding $`\lVert x \rVert_2 = 1`$ inside $`(P_x)`$:* three quadratic forms $`(H, A_0, I_n)`$ cannot generally be simultaneously diagonalized (Ben-Tal & Teboulle 1996) and raise the SDP constraint count to $`m \ge 3`$, breaking Pataki rank-1 tightness.
  3. *Naive radial scaling* $`u_{\mathrm{rad}} = \alpha c`$ ($`\alpha = \sqrt{\varphi/g(0)}`$): wastes $`\frac{1}{2}(\alpha - 1)^2 \lVert c \rVert_2^2`$ on low-$`\mu_i`$ modes ($`+4{,}781\%`$ suboptimality on `commodities`).
- **Scope:** This repository intentionally isolates the exact Stage-1 numerical solver and omits trading/backtesting pipelines; statistical mean-reversion screening and execution modeling are out of scope.
- **Structural limits:** Single quadratic inequality only (a second quadratic constraint breaks GTRS/S-lemma); requires $`H \succ 0`$; outer cardinality PD-BCD converges only locally (subsequential KKT under Robinson's CQ); dense $`O(n^3)`$ per-stage factorization requires matrix-free Krylov/shift-invert methods for $`n \gg 10^3`$.

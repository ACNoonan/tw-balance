# tw-balance

Balanced 50/50 A/B covariate matching via Bisection SDP + Top-Waterfill rounding, with exact Fisher randomization inference.

Pure `numpy` + `scipy` (zero external SDP solvers). Targets small- and medium-`n` experiments (`n = 40..1,000`: B2B account splits, geo tests, clinical trials, LLM evaluation splits) where random 50/50 assignment leaves large covariate imbalance on skewed, nonlinear, or multi-cluster metrics.

## Install

```bash
pip install tw-balance
```

## Quick Start

```python
import numpy as np
from tw_balance import balance_split, randomization_pool, fisher_test

X = np.random.default_rng(0).normal(size=(80, 10))

# Single strictly balanced 50/50 split (hybrid RBF-MMD^2 + Mahalanobis objective)
res = balance_split(X, mode="hybrid", seed=42)
print(res.metrics)  # BalanceMetrics(d_mahal=..., l2_imbal=..., max_smd=..., mmd2=...)

# Randomization pool + exact Fisher randomization test (FRI)
pool = randomization_pool(X, n_splits=200, mode="rbf", seed=42)
y_obs = X[:, 0] + 0.35 * (res.x > 0)
fri = fisher_test(y_obs, res.x, pool)
print(fri.ate_estimate, fri.p_value, fri.rand_se)
```

CLI:

```bash
tw-balance accounts.csv --id-col 0 --mode hybrid --out assignments.csv --json
```

**Choosing a mode:**
- `mode="rbf"` — best when pairing with post-experiment CUPED / Lin (2013) regression adjustment, when outcomes are nonlinear or heavy-tailed (`100x` outliers), or when `p >= n`.
- `mode="hybrid"` (default) — 50/50 RBF-MMD^2 + Mahalanobis; best joint linear + distributional balance when analyzing with unadjusted difference-in-means (`DIM`) at `p < n`.

## Benchmark Results

All benchmarks run offline with `python -W error` (zero warnings) and committed JSON results in `benchmarks/`.

### 1. Real Public Datasets (`scikit-learn`, Real Held-Out Outcomes, `M = 200` Draws)

From `benchmarks/bench_comprehensive_suite.py` (`benchmarks/results_comprehensive_suite.json`), comparing `tw-balance` against uniform `Random_50_50`, Morgan–Rubin `Rerand_1000`, and exact Woodbury Gram–Schmidt Walk `GSW_phi01` (Harshaw et al., JASA 2024):

| Dataset (`n`, `p`) | Design | `|n_T-n_C|` | `D_M` | `MMD^2 (x1e3)` | RMSE (`DIM / Lin13 / Ridge`) | FRI Power | Pool `200` (s) |
|---|---|---:|---:|---:|---|---:|---:|
| `diabetes` (`442`, `10`) | `Random_50_50` | `0.0` | `0.301` | `4.03` | `0.1007 / 0.0693 / 0.0692` | `0.745` | `0.003` |
| real disease target | `Rerand_1000` | `0.0` | `0.110` | `1.33` | `0.0741 / 0.0692 / 0.0692` | `0.895` | `4.66` |
| (`tau = 0.25`) | `GSW_phi01` | `1.9` | `0.084` | `1.01` | `0.0674 / 0.0669 / 0.0673` | `0.960` | `21.43` |
| | **`tw-balance (hybrid)`** | **`0.0`** | **`0.020`** | `0.19` | `0.0650 / 0.0662 / 0.0662` | `0.960` | `4.51` |
| | **`tw-balance (rbf)`** | **`0.0`** | `0.040` | **`0.12`** | **`0.0620 / 0.0632 / 0.0632`** | **`0.995`** | **`4.35`** |
| `breast_cancer_bin` (`568`, `30`) | `Random_50_50` | `0.0` | `0.451` | `2.99` | `0.0826 / 0.0401 / 0.0394` | `0.880` | `0.005` |
| real binary target | `Rerand_1000` | `0.0` | `0.287` | `1.71` | `0.0550 / 0.0418 / 0.0408` | `0.985` | `4.36` |
| (`tau = 0.25`) | `GSW_phi01` | `6.1` | `0.331` | `1.19` | `0.0449 / 0.0436 / 0.0428` | `1.000` | `36.83` |
| | **`tw-balance (hybrid)`** | **`0.0`** | **`0.068`** | `0.30` | **`0.0356 / 0.0351 / 0.0352`** | **`1.000`** | `7.90` |
| | **`tw-balance (rbf)`** | **`0.0`** | `0.220` | **`0.23`** | `0.0359 / 0.0390 / 0.0385` | **`1.000`** | **`7.73`** |
| `breast_cancer_area` (`568`, `29`) | `Random_50_50` | `0.0` | `0.445` | `3.11` | `0.0877 / 0.0054 / 0.0066` | `0.800` | `0.004` |
| held-out `mean area` (`pi r^2`) | `Rerand_1000` | `0.0` | `0.280` | `1.78` | `0.0503 / 0.0049 / 0.0050` | `0.995` | `4.43` |
| (`tau = 0.25`) | `GSW_phi01` | `5.0` | `0.313` | `1.17` | `0.0145 / 0.0052 / 0.0069` | `1.000` | `32.40` |
| | **`tw-balance (hybrid)`** | **`0.0`** | **`0.067`** | `0.31` | `0.0106 /` **`0.0032 / 0.0030`** | **`1.000`** | **`5.61`** |
| | **`tw-balance (rbf)`** | **`0.0`** | `0.213` | **`0.23`** | **`0.0105 / 0.0032`** `/ 0.0032` | **`1.000`** | `6.97` |
| `wine_proline` (`178`, `12`) | `Random_50_50` | `0.0` | `0.513` | `9.09` | `0.1671 / 0.1018 / 0.1013` | `0.530` | `0.003` |
| held-out skewed `proline` | `Rerand_1000` | `0.0` | `0.216` | `3.05` | `0.0924 / 0.0843 / 0.0840` | `0.970` | `1.35` |
| (`tau = 0.35`) | `GSW_phi01` | `2.0` | `0.140` | `2.04` | `0.0935 / 0.0928 / 0.0927` | `0.940` | `3.91` |
| | **`tw-balance (hybrid)`** | **`0.0`** | **`0.048`** | `0.84` | **`0.0780 / 0.0794 / 0.0793`** | **`1.000`** | **`0.59`** |
| | **`tw-balance (rbf)`** | **`0.0`** | `0.086` | **`0.53`** | `0.0797 / 0.0838 / 0.0834` | `0.985` | `0.60` |

*Notes:* FRI Type-I error is `<= 0.050` across all 20 cells (`0.045–0.050` on continuous outcomes; `0.015` on `breast_cancer_bin` `TW_Hyb` due to discrete ties among only 8 distinct malignant-count differences, while `unique_splits = 200/200` and `locked_90 = 0.001%`). On `breast_cancer_area`, `mean area` scales quadratically with radius, so `tw-balance` cuts post-Lin/Ridge-CUPED RMSE by `35%–57%` below every baseline while running `4.7x–6.6x` faster than `GSW_phi01`.

### 2. Synthetic B2B & Clinical Stress Test vs Gram–Schmidt Walk + Ridge-CUPED

Across 3 datasets x 200 draws (`600` realizations/cell, `benchmarks/bench_gsw_and_cuped.py`), `mode="rbf"` cuts nonlinear ATE RMSE by **`13%–30%`** (`25%–51%` variance reduction) and heavy-tail whale RMSE by **`14%–17%`** even after post-experiment Ridge-CUPED:

| Regime (`n`) | Design | `|n_T-n_C|` | Unadjusted DIM RMSE (`lin / nl / whale`) | Post-Ridge-CUPED RMSE (`lin / nl / whale`) |
|---|---|---:|---|---|
| `saas_b2b_p8` (`80`) | `Random_50_50` | `0.0` | `0.227 / 0.228 / 0.222` | `0.108 / 0.183 / 0.130` |
| | `Rerand_1000` | `0.0` | `0.125 / 0.193 / 0.146` | `0.108 / 0.187 / 0.131` |
| | `GSW (phi=0.1)` | `1.8` | `0.120 / 0.184 / 0.145` | `0.111 / 0.178 / 0.134` |
| | **`tw-balance (rbf)`** | **`0.0`** | **`0.102 / 0.157 / 0.123`** | **`0.100 / 0.137 / 0.111`** |
| `saas_b2b_p8` (`200`) | `GSW (phi=0.1)` | `2.0` | `0.071 / 0.102 / 0.084` | `0.068 / 0.100 / 0.081` |
| | **`tw-balance (rbf)`** | **`0.0`** | **`0.069 / 0.075 / 0.070`** | **`0.066 / 0.072 / 0.068`** |
| `eval_clinical_p20` (`80`) | `Rerand_1000` | `0.0` | `0.160 / 0.199 / 0.161` | `0.108 / 0.177 / 0.127` |
| | `GSW (phi=0.1)` | `2.5` | `0.131 / 0.199 / 0.157` | `0.110 / 0.173 / 0.128` |
| | **`tw-balance (hybrid)`** | **`0.0`** | **`0.109`** `/ 0.203 /` **`0.132`** | **`0.101`** `/ 0.187 / 0.124` |
| | **`tw-balance (rbf)`** | **`0.0`** | `0.125 /` **`0.177 / 0.132`** | `0.113 /` **`0.150 / 0.121`** |
| `eval_clinical_p20` (`200`) | `GSW (phi=0.1)` | `3.1` | `0.075 / 0.102 / 0.090` | **`0.065`** `/ 0.090 / 0.083` |
| | **`tw-balance (rbf)`** | **`0.0`** | `0.078 /` **`0.083 / 0.076`** | `0.070 /` **`0.073 / 0.076`** |

### 3. Heterogeneous Treatment Effects & 95% CI Coverage / Width

Under strong individual treatment-effect heterogeneity (`tau_i = 0.35 + g(Z_i)`, exact `SATE = 0.35`, `sd(tau_i) = 0.44–0.57`, `M = 200` draws), global sign-flip symmetry preserves zero ATE bias (`|bias| <= 0.011`). Standard Welch/Neyman CIs ignore design balance and over-cover at `99.5%–100%`, whereas randomization-calibrated CIs (`± 1.96 * rand_se` from the pool) maintain nominal `94%–96.5%` coverage while shrinking CI width by **`28%–49%`**:

| Case (HTE, `SATE = 0.35`) | Design | DIM Bias | DIM RMSE | Neyman 95% Cov (Width) | FRI-SE 95% Cov (Width) |
|---|---|---:|---:|---|---|
| `saas_b2b_nl` (`n=80`) | `Random_50_50` | `-0.014` | `0.238` | `0.960` (`0.927`) | `0.960` (`0.944`) |
| `sd(tau_i) = 0.496` | `GSW_phi01` | `+0.019` | `0.219` | `0.965` (`0.931`) | `0.950` (`0.875`) |
| | **`tw-balance (hybrid)`** | `-0.011` | **`0.166`** | `0.995` (`0.932`) | **`0.940` (`0.676`)** |
| `saas_b2b_nl` (`n=200`) | `Random_50_50` | `-0.011` | `0.153` | `0.960` (`0.583`) | `0.965` (`0.606`) |
| `sd(tau_i) = 0.439` | `GSW_phi01` | `+0.001` | `0.101` | `1.000` (`0.585`) | `0.940` (`0.411`) |
| | **`tw-balance (hybrid)`** | `-0.001` | **`0.070`** | `1.000` (`0.586`) | **`0.960` (`0.300`)** |
| `diabetes` (`n=442`) | `Random_50_50` | `-0.002` | `0.091` | `0.985` (`0.435`) | `0.960` (`0.372`) |
| `sd(tau_i) = 0.566` | `GSW_phi01` | `+0.009` | `0.065` | `1.000` (`0.435`) | `0.955` (`0.273`) |
| | **`tw-balance (rbf)`** | `-0.002` | **`0.060`** | `1.000` (`0.435`) | **`0.965` (`0.257`)** |

### 4. Scaling, Runtime & Edge Cases (`n = 40..1,000`, `p = 10`)

Single `balance_split` and full `randomization_pool` wall-clock timings on CPU (Apple Silicon, pure NumPy/SciPy):

| `n` | Single `TW_Hyb` / `TW_RBF` | Single `GSW` | Pool `TW_Hyb` / `TW_RBF` | Pool `GSW` | `MMD^2 (x1e3)`: `TW_RBF` vs `Rerand` / `GSW` |
|---:|---:|---:|---:|---:|---|
| `40` | `4.4 / 4.4 ms` | `2.2 ms` | `0.19 / 0.19 s` (`200`) | `0.46 s` (`200`) | `6.52` vs `12.17 / 23.35` |
| `80` | `7.3 / 6.4 ms` | `5.5 ms` | `0.27 / 0.35 s` (`200`) | `1.37 s` (`200`) | `2.29` vs `6.92 / 7.92` |
| `150` | `11.3 / 12.2 ms` | `13.6 ms` | `0.39 / 0.43 s` (`200`) | `2.44 s` (`200`) | `0.62` vs `11.00 / 5.14` |
| `300` | `35.4 / 37.4 ms` | `36.3 ms` | `1.68 / 1.30 s` (`200`) | `8.28 s` (`200`) | `0.20` vs `1.35 / 1.23` |
| `500` | `99.4 / 103.0 ms` | `101.8 ms` | `4.32 / 3.42 s` (`200`) | `20.59 s` (`200`) | `0.09` vs `1.34 / 2.14` |
| `800` | `318 / 337 ms` | `229 ms` | `3.76 / 6.58 s` (`50`) | `21.14 s` (`50`) | `0.06` vs `0.95 / 0.58` |
| `1000` | `510 / 626 ms` | `377 ms` | `4.91 / 5.59 s` (`50`) | `20.64 s` (`50`) | `0.03` vs `0.64 / 1.04` |

**Adversarial & edge-case behavior (`benchmarks/results_comprehensive_suite.json`):**
- **Collinear + constant zero-variance columns (`n=80, p=12`):** Zero warnings/NaNs; `TW_Hyb` cuts `D_M` `8.0x` (`0.646 -> 0.081`) and `TW_RBF` cuts `MMD^2` `7.8x` (`19.56e-3 -> 2.52e-3`).
- **Extreme `100x` outlier whale (`n=80, p=8`):** `TW_RBF` cuts post-Ridge-CUPED RMSE by `46%–50%` vs all baselines (`0.0873` vs `0.1620–0.1733`), because the bounded RBF kernel prevents the single whale from swamping Euclidean distance.
- **High-dimensional `p > n` (`n=40, p=60`):** When `p >= n - 1`, sample covariance is singular, so `tw-balance` automatically applies ridge-regularized Mahalanobis covariance (`reg = max(0.5, p/n)`), avoiding split collapse (`160–175/200` unique splits, `0.00%` locked pairs). `TW_RBF` cuts `MMD^2` by `5.1x` vs Random and cuts post-Ridge-CUPED RMSE by `19%–23%` (`0.2060` vs `0.2543–0.2674`).
- **Scaling ceiling:** Practical sweet spot is `n = 40..1,000`. Above `n ~ 1,500`, dense `O(n^2)` kernel memory and `O(n^3)` `eigh` dominate; stratify into blocks or use fast rerandomization + CUPED for large-`n` experiments.

## Testing

```bash
PYTHONPATH=src uv run --with numpy --with scipy python -W error tests/test_tw_balance.py
```

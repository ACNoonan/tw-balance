# tw-balance

Balanced 50/50 (and `2^k`-arm) A/B covariate matching via Bisection SDP + Top-Waterfill rounding, with exact covariate-adjusted Fisher randomization tests and randomization confidence intervals.

Pure `numpy` + `scipy` (zero external SDP solvers). Targets small- and medium-`n` experiments (`n = 40..1,000` unstratified, `n = 10,000+` stratified) where random 50/50 assignment leaves large covariate imbalance on skewed, nonlinear, or multi-cluster metrics.

## Install

```bash
pip install tw-balance
```

## Quick Start

```python
import numpy as np
from tw_balance import balance_split, balance_multi_arm, randomization_pool, fisher_test, fisher_ci

X = np.random.default_rng(0).normal(size=(80, 10))

# 1. Single strictly balanced split (even or odd n; optional strata, weights, median impute)
res = balance_split(X, mode="hybrid", seed=42)
print(res.metrics)  # BalanceMetrics(d_mahal=..., l2_imbal=..., max_smd=..., mmd2=...)

# 2. Randomization pool + studentized Ridge-CUPED Fisher test & 95% CI
pool = randomization_pool(X, n_splits=200, mode="rbf", seed=42)
y_obs = X[:, 0] + 0.35 * (res.x > 0)
fri = fisher_test(y_obs, res.x, pool, X=X, adjust="ridge", studentize=True)
ci = fisher_ci(y_obs, res.x, pool, method="studentized", X=X, adjust="ridge")
print(fri.ate_estimate, fri.p_value, (ci.ci_low, ci.ci_high))

# 3. Stratified large-n split (e.g. 10,000 units across 50 strata in ~0.22 s)
# res_big = balance_split(X_big, strata=region_ids, solver="swap", polish_passes=15, seed=42)

# 4. Recursive 4-arm or 8-arm balanced split
arms4 = balance_multi_arm(X, n_arms=4, mode="hybrid", seed=42)
```

CLI:

```bash
tw-balance accounts.csv --id-col 0 --strata-col 1 --impute median --weights 5,1,1,1 --mode hybrid --out assignments.csv --json
tw-balance accounts.csv --id-col 0 --arms 4 --out assign4.csv
```

**Choosing mode, solver, and CI method:**
- `mode="rbf"` — best when pairing with post-experiment CUPED / Lin (2013) regression adjustment, when outcomes are nonlinear or heavy-tailed (`100x` outliers), or when `p >= n`.
- `mode="hybrid"` (default) — 50/50 RBF-MMD^2 + Mahalanobis; best joint linear + distributional balance when analyzing with unadjusted difference-in-means (`DIM`) at `p < n`, and supports `weights=` cleanly via weighted precision `D_w^{1/2} R^{-1} D_w^{1/2}`.
- `solver="sdp"` (default) vs `solver="swap"` — `sdp` runs Bisection SDP + certified Top-Waterfill rounding + 1-swap polish (strongest on high-`p` unstratified problems); `swap` runs fast random-start balanced 1-swap polish on the exact same kernel matrix with zero `eigh` (`3x–5x` faster at `n >= 500`, `n = 10,000` across `50` strata in `218 ms`).
- `fisher_ci(..., method="studentized")` (default) — Wu & Ding (2021) studentized Fisher CI (optionally `adjust="ridge"`). Cuts CI width `25%–49%` vs Neyman while holding `>= 95%` coverage under constant TE and moderate HTE (`var_ratio <= 4` at `n=80`, `<= 10` at `n=200`). For small `n <= 80` with extreme `> 10x` heavy-tail arm variance ratio (`ci.var_ratio`), use `method="neyman"`. `method="inverted"` provides exact sharp-null bisection inversion.

## Benchmark Results

All benchmarks run offline under `python -W error` (zero warnings) with committed JSON outputs in `benchmarks/`.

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

*Notes:* FRI Type-I error is `<= 0.050` across all 20 cells (`0.045–0.050` on continuous targets; `0.015` on `breast_cancer_bin` `TW_Hyb` due to discrete ties among only 8 distinct malignant-count differences, with `unique_splits = 200/200` and `locked_90 = 0.001%`).

### 2. Referee Ablations (`benchmarks/bench_referee_ablations.py`)

Four ablations isolating where `tw-balance`'s gains come from (`benchmarks/results_referee_ablations.json`, `M = 200` draws/cell):

1. **Kernel-GSW (`RBF KPCA -> GSW`, `k=15, 30`) vs `tw-balance`:** Even when Gram–Schmidt Walk uses the exact same median-bandwidth RBF kernel, `tw-balance` still cuts `MMD^2` by **`2.3x–3.5x`** below Kernel-GSW, lowers post-Ridge-CUPED RMSE on all 5 datasets (`diabetes`: `0.0550` vs `0.0615`; `wine`: `0.0678` vs `0.0833`; `eval_clin`: `0.1012` vs `0.1473`), keeps exact `|n_T - n_C| = 0`, and runs **`5x–11x` faster** (`5.6 s` vs `44.8 s` on `diabetes`).
2. **Bisection SDP + Top-Waterfill vs random-start 1-swap polish (honest attribution):** On the exact same `W_rbf`/`W_hyb` kernel matrix, balanced 1-swap local search drives most of the final `MMD^2` reduction (`Rand1Swap_1` matches `TW_Full` on `saas_b2b_n80`, `saas_b2b_n200`, and `diabetes_n442` while running `1.6x–3.3x` faster, whereas SDP + Top-Waterfill provides the `0.87807` warm start and edges ahead on high-`p` `eval_clin_n80` `RMSE 0.1448` vs `0.1670`). `v0.2.0` exposes both as `solver="sdp"` and `solver="swap"`.
3. **Exact min-weight non-bipartite pair matching (Edmonds Blossom via `networkx`):** `tw-balance` beats exact Blossom matching (`Blossom_Mahal` & `Blossom_Euc`) by **`3x–5x` on `MMD^2`**, **`3x–6x` on `D_M`**, eliminates hard pair locking (`0.0000` vs `0.0050–0.0127` at `|r| = 1.0`), and runs **`4x–6x` faster** at `n = 178..200`.
4. **Adversarial HTE 95% CI stress test (`Var(Y(1))/Var(Y(0))` up to `16x`):** Studentized FRI CIs (`method="studentized"`, optionally `adjust="ridge"`) hold `95.5%–100%` coverage up to `4x` arm-variance ratios at `n = 80` and `10x` at `n = 200` while cutting CI width `25%–42%` vs Neyman. Under extreme `16x` heavy-tail nonlinear HTE at small `n = 80`, sharp-null imputation under-covers (`0.65–0.81` vs Neyman `0.91–0.95`), so `fisher_ci` reports `var_ratio` and offers `method="neyman"`.

### 3. Synthetic B2B & Clinical Stress Test vs Gram–Schmidt Walk + Ridge-CUPED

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

### 4. Scaling, Runtime & Edge Cases (`n = 40..10,000`, `p = 10`)

Single `balance_split` and full `randomization_pool` timings on CPU (Apple Silicon, pure NumPy/SciPy):

| `n` (strata) | Single `sdp` | Single `swap` | Pool `sdp` vs `GSW` | `MMD^2 (x1e3)`: `TW_RBF` vs `Rerand` / `GSW` |
|---|---:|---:|---|---|
| `40` (none) | `4.4 ms` | `~1 ms` | `0.19 s` vs `0.46 s` (`200`) | `6.52` vs `12.17 / 23.35` |
| `80` (none) | `6.4–7.3 ms` | `~2 ms` | `0.27–0.35 s` vs `1.37 s` (`200`) | `2.29` vs `6.92 / 7.92` |
| `300` (none) | `35–37 ms` | `~10 ms` | `1.30–1.68 s` vs `8.28 s` (`200`) | `0.20` vs `1.35 / 1.23` |
| `500` (none) | `99–103 ms` | `30.5 ms` | `3.42–4.32 s` vs `20.59 s` (`200`) | `0.09` vs `1.34 / 2.14` |
| `1,000` (none) | `510–626 ms` | `106.5 ms` | `4.91–5.59 s` vs `20.64 s` (`50`) | `0.03` vs `0.64 / 1.04` |
| `4,000` (`20 × 200`) | `313.9 ms` | `85.7 ms` | — | `D_M = 0.0144` |
| `10,000` (`50 × 200`) | — | `218.2 ms` | — | `D_M = 0.0097` |

**Edge-case behavior (`benchmarks/results_comprehensive_suite.json`):**
- **Collinear + constant columns (`n=80, p=12`):** Zero warnings/NaNs; `TW_Hyb` cuts `D_M` `8.0x` and `TW_RBF` cuts `MMD^2` `7.8x`.
- **Extreme `100x` outlier whale (`n=80, p=8`):** `TW_RBF` cuts post-Ridge-CUPED RMSE by `46%–50%` vs all baselines (`0.0873` vs `0.1620–0.1733`).
- **High-dimensional `p > n` (`n=40, p=60`):** Automatic ridge-regularized covariance (`reg = max(0.5, p/n)`) avoids split collapse (`160–175/200` unique splits, `0.00%` locked pairs); `TW_RBF` cuts post-Ridge-CUPED RMSE by `19%–23%` (`0.2060` vs `0.2543–0.2674`).
- **Unstratified ceiling:** Above `n ~ 1,500` without strata, dense `O(n^2)` kernels dominate; pass `strata=` (with blocks `<= 500`) to scale cleanly to `n = 10,000+`.

## Testing

```bash
PYTHONPATH=src uv run --with numpy --with scipy python -W error tests/test_tw_balance.py
```

# tw-balance

Balanced A/B (50/50, unequal holdouts like `80/20` or `90/10`, and `2^k`-arm) covariate matching via Bisection SDP + Top-Waterfill rounding, with exact covariate-adjusted Fisher randomization tests, randomization CIs, and spectral robustness control.

Pure `numpy` + `scipy` (zero external SDP solvers). Targets small- and medium-`n` experiments (`n = 40..1,000` unstratified, `n = 10,000+` stratified) where random assignment leaves large covariate imbalance on skewed, nonlinear, or multi-cluster metrics.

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

# 2. Randomization pool (use the SAME mode/design options as balance_split!) + Fisher test & 95% CI
#    Deterministic spectral SDP warm start guarantees cross-seed exchangeability.
pool = randomization_pool(X, n_splits=200, mode="hybrid", seed=43)
y_obs = X[:, 0] + 0.35 * (res.x > 0)
fri = fisher_test(y_obs, res.x, pool, X=X, adjust="ridge", studentize=True)
ci = fisher_ci(y_obs, res.x, pool, method="studentized", X=X, adjust="ridge")
print(fri.ate_estimate, fri.p_value, (ci.ci_low, ci.ci_high), pool.max_eig_cov)

#    To bound worst-case Cov(x) eigenvalues, pass matching robustness=0.4 to both calls:
#    res_rob = balance_split(X, mode="rbf", robustness=0.4, seed=42)
#    pool_rob = randomization_pool(X, n_splits=200, mode="rbf", robustness=0.4, seed=43)

# 3. Unbiased unequal holdout (e.g. 20/80 or 10/90) via symmetric K-block partitioning
res20 = balance_split(X, treat_frac=0.2, mode="rbf", seed=42)
pool20 = randomization_pool(X, n_splits=200, treat_frac=0.2, mode="rbf", seed=43)

# 4. Stratified large-n split (e.g. 10,000 units across 50 strata in ~0.22 s)
# res_big = balance_split(X_big, strata=region_ids, solver="swap", polish_passes=15, seed=42)

# 5. Recursive 4-arm or 8-arm balanced split
arms4 = balance_multi_arm(X, n_arms=4, mode="hybrid", seed=42)
```

CLI:

```bash
tw-balance accounts.csv --id-col 0 --strata-col 1 --impute median --weights 5,1,1,1 --mode hybrid --out assignments.csv --json
tw-balance accounts.csv --id-col 0 --treat-frac 0.2 --robustness 0.4 --out holdout20.csv
tw-balance accounts.csv --id-col 0 --arms 4 --out assign4.csv
```

**Choosing mode, solver, robustness, and CI method:**
- `mode="rbf"` — best when pairing with post-experiment CUPED / Lin (2013) regression adjustment, when outcomes are nonlinear or heavy-tailed (`100x` outliers), or when `p >= n`.
- `mode="hybrid"` (default) — 50/50 RBF-MMD^2 + Mahalanobis; best joint linear + distributional balance when analyzing with unadjusted difference-in-means (`DIM`) at `p < n`, and supports `weights=` cleanly via weighted precision `D_w^{1/2} R^{-1} D_w^{1/2}`.
- `treat_frac` (default `0.5`) — supports any split ratio in `(0, 1)` (e.g., `0.1`, `0.2`, `0.3`, `0.8`). For unequal ratios, uses symmetric `K`-block balanced partitioning + uniform block selection so every unit (including extreme outliers) keeps exact uniform inclusion probability `P(i in T) = treat_frac`, eliminating the whale-avoidance bias of naive unequal optimization and rerandomization.
- `solver="sdp"` (default) vs `solver="swap"` — `sdp` runs Bisection SDP + certified Top-Waterfill rounding + 1-swap polish; `swap` runs fast random-start balanced 1-swap polish on the exact same kernel matrix with zero `eigh` (`3x–5x` faster at `n >= 500`, `n = 10,000` across `50` strata in `218 ms`).
- `robustness` in `[0.0, 1.0]` (default `0.0`) — spectral robustness knob analogous to Gram–Schmidt Walk's `phi`. `0.0` maximizes covariate balance; `0.3..0.6` adds per-draw PSD kernel jitter, cutting out-of-sample worst-case adversarial variance `lambda_max(Cov(x))` by `65%–71%` (down to `1.5–1.8`) while staying `2.0x–2.8x` below `GSW(phi=0.1)` on `MMD^2`.
- `fisher_test` & `fisher_ci(..., method="studentized")` (default) — deterministic spectral SDP initialization guarantees exact cross-seed exchangeability whenever `balance_split` and `randomization_pool` share the same `mode`, `solver`, and design options. `fisher_test().rand_se` is computed on constant-TE shifted outcomes `y - tau_hat * I_T` (invariant to additive constant treatment effects). Wu & Ding (2021) studentized Fisher CIs (optionally `adjust="ridge"`) cut CI width `25%–49%` vs Neyman while holding `>= 95%` coverage under constant TE and moderate HTE (`var_ratio <= 4` at `n=80`, `<= 10` at `n=200`). **Caveat:** `rand_se` and randomization CIs (`method="studentized"` / `"inverted"`) assume constant additive treatment effects (or smooth HTE) and can under-cover under extreme single-unit HTE outliers (e.g., one unit with `tau_0 = 50` landing in control, where coverage drops to `~52%–60%`) or small `n <= 80` with `> 10x` arm variance ratio (`ci.var_ratio`); in those regimes use `method="neyman"`.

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

*Notes:*
- Exact sharp-null FRI Type-I `<= 0.05` holds by cross-seed exchangeability (verified out-of-sample with independent reference pools in `bench_comprehensive_suite.py`; note very small `n <= 10` can collapse to few unique splits unless `robustness > 0`).
- On `breast_cancer_bin`/`breast_cancer_area`, `n=568` drops the 569th row for even 50/50 comparison; on `breast_cancer_area`, `mean area` is held out while correlated geometric features (`mean radius`, `mean perimeter`, `worst area`) remain in `X`, yielding very small post-adjustment RMSEs (`0.003–0.007` SD).
- Baseline nuances: in `bench_comprehensive_suite.py`, `GSW_phi01` receives unwhitened standardized covariates `Z` while `Rerand_1000` receives whitened `Zw` (whitening GSW on `breast_cancer_area` lowers its Ridge RMSE from `0.0063` to `0.0048`, while `tw-balance` still wins by `33%–38%`), and the benchmark GSW implementation rebuilds `X_S^T X_S` each step rather than rank-1 Sherman–Morrison updates (`~1.7x–2.9x` faster with Sherman–Morrison, putting `tw-balance` at `~1.75x` faster than Sherman–Morrison GSW on `breast_cancer_area` vs `4.65x–5.77x` in the table, and `6.6x` is `wine_proline`; `Rerand_1000` is faster than `tw-balance` on both `n=568` breast-cancer sets).
- In `results_comprehensive_suite.json` Pillar 2 HTE tables, `|bias| <= 0.011` and `Neyman 99.5%–100%` apply to `tw-balance` rows (`Random_50_50` and `GSW_phi01` show `|bias|` up to `0.019` and Neyman coverage `96%–98.5%`). In `results_gsw_and_cuped.json`, `mode="rbf"` cuts whale post-Ridge RMSE by `13%–17%` on `saas_b2b_p8` and `4%–16%` on `eval_clinical_p20`.

### 2. Unequal Holdouts (`20/80` & `10/90`) & Spectral Robustness Frontier (`benchmarks/bench_unequal_and_robustness.py`)

#### Unequal Allocation (`M = 200` draws, strong HTE `SATE = 0.35`, `T1 = 0.050` in every cell)

| Dataset (`treat_frac`) | Design | `p_inc` range | `D_M` | `MMD^2 (x1e3)` | HTE Bias | RMSE (`DIM / Ridge`) | Stud 95% Cov (Width vs Neyman) |
|---|---|---|---:|---:|---:|---|---|
| `saas_b2b` (`n=100`, `0.2`) | `Random` | `[0.14, 0.27]` | `0.680` | `22.45` | `-0.016` | `0.2844 / 0.1522` | `0.950` (`1.156` vs `1.189`) |
| | `Rerand_1000` | `[0.08, 0.29]` | `0.222` | `5.53` | `+0.007` | `0.1515 / 0.1285` | `0.965` (`0.698` vs `1.175`) |
| | **`tw-balance (rbf)`** | **`[0.14, 0.27]`** | `0.183` | **`1.64`** | `+0.009` | **`0.1406 / 0.1211`** | **`0.975` (`0.650` vs `1.205`)** |
| `saas_b2b` (`n=100`, `0.1`) | `Random` | `[0.04, 0.16]` | `0.883` | `39.31` | `+0.004` | `0.3849 / 0.2273` | `0.965` (`1.728` vs `1.556`) |
| | `Rerand_1000` | `[0.01, 0.17]` | `0.302` | `10.08` | `-0.041` | `0.2187 / 0.1859` | `0.960` (`1.051` vs `1.560`) |
| | **`tw-balance (hybrid)`** | **`[0.04, 0.16]`** | **`0.215`** | `7.08` | `+0.005` | `0.2128 /` **`0.1607`** | **`0.980` (`0.957` vs `1.645`)** |
| | **`tw-balance (rbf)`** | **`[0.04, 0.14]`** | `0.335` | **`4.79`** | `+0.018` | **`0.2035`** `/ 0.1678` | **`0.990` (`0.914` vs `1.644`)** |
| `diabetes` (`n=440`, `0.2`) | `Random` | `[0.09, 0.29]` | `0.363` | `5.52` | `-0.011` | `0.1288 / 0.0923` | `0.935` (`0.519` vs `0.542`) |
| | `Rerand_1000` | `[0.12, 0.28]` | `0.139` | `2.06` | `-0.005` | `0.0935 / 0.0888` | `0.965` (`0.433` vs `0.543`) |
| | **`tw-balance (rbf)`** | **`[0.10, 0.28]`** | `0.059` | **`0.25`** | `-0.007` | **`0.0807 / 0.0801`** | **`0.955` (`0.387` vs `0.543`)** |

#### Spectral Robustness vs Gram–Schmidt Walk (`saas_b2b_p8 n=80`, `M_train=500, M_test=500`)

Out-of-sample worst-case adversarial variance (`v_max` of `Cov_train` evaluated on fresh `Cov_test`) and `200` pure-noise orthogonal outcomes (`Y ⊥ X`):

| Design | `OOS_worst_var` | Orth-Noise Var (`mean / p95`) | `MMD^2 (x1e3)` | Nonlinear RMSE (`DIM / Ridge`) |
|---|---:|---|---:|---|
| `Random_50_50` | `1.13` | `1.014 / 1.101` | `20.73` | `0.2142 / 0.1715` |
| `GSW (phi=0.5)` | `0.95` | `1.064 / 1.178` | `9.14` | `0.1937 / 0.1808` |
| `GSW (phi=0.1)` | `1.10` | `1.100 / 1.197` | `5.68` | `0.1991 / 0.1883` |
| `TW_swap (robustness=0.0)` | `5.04` | `1.144 / 1.471` | **`1.08`** | **`0.1640 / 0.1454`** |
| **`TW_swap (robustness=0.4)`** | **`1.77`** | `1.111 / 1.267` | **`2.04`** | **`0.1723 / 0.1479`** |
| **`TW_swap (robustness=0.6)`** | **`1.50`** | `1.105 / 1.239` | **`2.34`** | **`0.1794 / 0.1566`** |
| `TW_sdp (robustness=0.0)` | `7.77` | `1.136 / 1.591` | `1.06` | `0.1769 / 0.1572` |
| `TW_sdp (robustness=0.4)` | `2.42` | `1.115 / 1.279` | `2.02` | `0.1864 / 0.1630` |

### 3. Referee Ablations (`benchmarks/bench_referee_ablations.py`)

Four ablations isolating where `tw-balance`'s gains come from (`benchmarks/results_referee_ablations.json`, `M = 200` draws/cell):

1. **Kernel-GSW (`RBF KPCA -> GSW`, `k=15, 30`) vs `tw-balance`:** Even when Gram–Schmidt Walk uses the exact same median-bandwidth RBF kernel, `tw-balance` still cuts `MMD^2` by **`2.3x–3.5x`** below Kernel-GSW, lowers post-Ridge-CUPED RMSE on all 5 datasets (`diabetes`: `0.0550` vs `0.0615`; `wine`: `0.0678` vs `0.0833`; `eval_clin`: `0.1012` vs `0.1473`), keeps exact `|n_T - n_C| = 0`, and runs **`5x–11x` faster** (`5.6 s` vs `44.8 s` on `diabetes`).
2. **Bisection SDP + Top-Waterfill vs random-start 1-swap polish (honest attribution):** On the exact same `W_rbf`/`W_hyb` kernel matrix, balanced 1-swap local search drives most of the final `MMD^2` reduction (`Rand1Swap_1` matches `TW_Full` on `saas_b2b_n80`, `saas_b2b_n200`, and `diabetes_n442` while running `1.6x–3.3x` faster, whereas SDP + Top-Waterfill provides the `0.87807` warm start and edges ahead on high-`p` `eval_clin_n80` `RMSE 0.1448` vs `0.1670`). Both are exposed as `solver="sdp"` and `solver="swap"`.
3. **Exact min-weight non-bipartite pair matching (Edmonds Blossom via `networkx`):** `tw-balance` beats exact Blossom matching (`Blossom_Mahal` & `Blossom_Euc`) by **`3x–5x` on `MMD^2`**, **`3x–6x` on `D_M`**, eliminates hard pair locking (`0.0000` vs `0.0050–0.0127` at `|r| = 1.0`), and runs **`4x–6x` faster** at `n = 178..200`.
4. **Adversarial HTE 95% CI stress test (`Var(Y(1))/Var(Y(0))` up to `16x`):** Studentized FRI CIs (`method="studentized"`, optionally `adjust="ridge"`) hold `95.5%–100%` coverage up to `4x` arm-variance ratios at `n = 80` and `10x` at `n = 200` while cutting CI width `25%–42%` vs Neyman. Under extreme `16x` heavy-tail nonlinear HTE at small `n = 80`, sharp-null imputation under-covers (`0.65–0.81` vs Neyman `0.91–0.95`), so `fisher_ci` reports `var_ratio` and offers `method="neyman"`.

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
- **Collinear + constant columns (`n=80, p=12`):** Zero warnings/NaNs; `TW_Hyb` cuts `D_M` `8.0x` and `TW_RBF` cuts `MMD^2` `7.8x` vs `Random_50_50` (`2.2x–3.0x` vs `Rerand_1000` / `GSW_phi01`).
- **Extreme `100x` outlier whale (`n=80, p=8`):** `TW_RBF` cuts post-Ridge-CUPED RMSE by `46%–50%` vs all baselines (`0.0873` vs `0.1620–0.1733`).
- **High-dimensional `p > n` (`n=40, p=60`):** Automatic ridge-regularized covariance (`reg = max(0.5, p/n)`) avoids split collapse (`160–175/200` unique splits, `0.00%` locked pairs); `TW_RBF` cuts post-Ridge-CUPED RMSE by `19%–23%` (`0.2060` vs `0.2543–0.2674`).
- **Unstratified ceiling:** Above `n ~ 1,500` without strata, dense `O(n^2)` kernels dominate; pass `strata=` (with blocks `<= 500`) to scale cleanly to `n = 10,000+`.

## Testing

```bash
PYTHONPATH=src uv run --with numpy --with scipy python -W error tests/test_tw_balance.py
```

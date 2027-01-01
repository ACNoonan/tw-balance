# tw-balance

[![PyPI](https://img.shields.io/pypi/v/tw-balance.svg)](https://pypi.org/project/tw-balance/)
[![Python](https://img.shields.io/pypi/pyversions/tw-balance.svg)](https://pypi.org/project/tw-balance/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/ACNoonan/tw-balance/blob/main/LICENSE)

**Balanced treatment and control assignment for A/B tests and randomized experiments, with
randomization inference.** Python, `numpy` and `scipy` only.

Random assignment can leave the two groups of a small experiment looking different before the
treatment starts. `tw-balance` picks the split so the groups match on the covariates you
supply, keeps the assignment random, and then gives a Fisher randomization p-value and
confidence interval that are valid for that design.

```bash
pip install tw-balance
```

```python
import numpy as np
from tw_balance import balance_split, randomization_pool, fisher_test

X = np.random.default_rng(0).normal(size=(80, 10))   # 80 units, 10 covariates
res = balance_split(X, seed=42)                      # res.x > 0 marks the treatment group
print(res.metrics)   # d_mahal=0.0865, l2_imbal=0.0822, max_smd=0.0439, mmd2=0.0046 (rounded)
```

It covers 50/50 splits, unequal holdouts such as 80/20 and 90/10, 4 and 8 arms, strata,
covariate weights and missing values. It is built for experiments of about 40 to 1,000 units,
and up to 10,000 or more with strata.

## Contents

- [When to use it](#when-to-use-it)
- [Quick start](#quick-start)
- [Command line](#command-line)
- [Choosing options](#choosing-options)
- [Benchmarks](#benchmarks)
- [How it works](#how-it-works)
- [Testing](#testing)

## When to use it

Use it when the sample is small or expensive (B2B accounts, stores, clinics, regions, model
evaluation sets) and the covariates are skewed, nonlinear or clustered, so a random split
often comes out unbalanced.

It is a poor fit in three cases:

- **Large consumer A/B tests.** With hundreds of thousands of users, random assignment
  already balances well and CUPED handles the rest.
- **Units that arrive one at a time.** `tw-balance` needs every unit's covariates before it
  assigns anyone.
- **More than about 1,500 units with no strata.** The kernel matrix grows with the square of
  `n`. Pass `strata=` with blocks of 500 or fewer.

Compared with rerandomization (Morgan and Rubin) and the Gram–Schmidt Walk design (Harshaw et
al.), `tw-balance` also balances the whole covariate distribution (kernel MMD) and always
returns exactly the group sizes you asked for.

## Quick start

```python
import numpy as np
from tw_balance import balance_split, balance_multi_arm, randomization_pool, fisher_test, fisher_ci

X = np.random.default_rng(0).normal(size=(80, 10))

# 1. One balanced split (even or odd n; optional strata, weights, median impute)
res = balance_split(X, mode="hybrid", seed=42)
print(res.metrics)  # BalanceMetrics(d_mahal=..., l2_imbal=..., max_smd=..., mmd2=...)

# 2. Randomization pool, then a Fisher test and a 95% CI.
#    Give the pool the SAME mode and design options as balance_split.
pool = randomization_pool(X, n_splits=200, mode="hybrid", seed=43)
y_obs = X[:, 0] + 0.35 * (res.x > 0)
fri = fisher_test(y_obs, res.x, pool, X=X, adjust="ridge", studentize=True)
ci = fisher_ci(y_obs, res.x, pool, method="studentized", X=X, adjust="ridge")
print(fri.ate_estimate, fri.p_value, (ci.ci_low, ci.ci_high), pool.max_eig_cov)

#    To bound worst-case Cov(x) eigenvalues, pass matching robustness=0.4 to both calls:
#    res_rob = balance_split(X, mode="rbf", robustness=0.4, seed=42)
#    pool_rob = randomization_pool(X, n_splits=200, mode="rbf", robustness=0.4, seed=43)

# 3. Unequal holdout (e.g. 20/80 or 10/90); every unit keeps inclusion probability treat_frac
res20 = balance_split(X, treat_frac=0.2, mode="rbf", seed=42)
pool20 = randomization_pool(X, n_splits=200, treat_frac=0.2, mode="rbf", seed=43)

# 4. Stratified large-n split (e.g. 10,000 units across 50 strata in ~0.22 s)
# res_big = balance_split(X_big, strata=region_ids, solver="swap", polish_passes=15, seed=42)

# 5. Recursive 4-arm or 8-arm balanced split
arms4 = balance_multi_arm(X, n_arms=4, mode="hybrid", seed=42)
```

## Command line

```bash
tw-balance accounts.csv --id-col 0 --strata-col 1 --impute median --weights 5,1,1,1 --mode hybrid --out assignments.csv --json
tw-balance accounts.csv --id-col 0 --treat-frac 0.2 --robustness 0.4 --out holdout20.csv
tw-balance accounts.csv --id-col 0 --arms 4 --out assign4.csv
```

`tw-balance --help` lists every flag.

## Choosing options

| Option | Default | Pick something else when |
|---|---|---|
| `mode` | `"hybrid"` | `"rbf"` if you will adjust with CUPED or regression, outcomes are heavy-tailed, or `p >= n`. `"mahal"` for Mahalanobis balance only |
| `treat_frac` | `0.5` | You want a holdout, e.g. `0.2` or `0.1` |
| `solver` | `"sdp"` | `"swap"` for speed at `n >= 500` |
| `robustness` | `0.0` | `0.3` to `0.6` to guard against outcomes unrelated to your covariates |
| `fisher_ci(method=...)` | `"studentized"` | `"neyman"` under extreme treatment-effect outliers or a more than 10x arm variance ratio at `n <= 80` |

The details:

- `mode="rbf"` — best when pairing with post-experiment CUPED / Lin (2013) regression adjustment, when outcomes are nonlinear or heavy-tailed (`100x` outliers), or when `p >= n`.
- `mode="hybrid"` (default) — 50/50 RBF-MMD^2 + Mahalanobis; best joint linear + distributional balance when analyzing with unadjusted difference-in-means (`DIM`) at `p < n`, and supports `weights=` cleanly via weighted precision `D_w^{1/2} R^{-1} D_w^{1/2}`.
- `treat_frac` (default `0.5`) — supports any split ratio in `(0, 1)` (e.g., `0.1`, `0.2`, `0.3`, `0.8`). For unequal ratios, uses symmetric `K`-block balanced partitioning + uniform block selection so every unit (including extreme outliers) keeps exact uniform inclusion probability `P(i in T) = treat_frac`, eliminating the whale-avoidance bias of naive unequal optimization and rerandomization.
- `solver="sdp"` (default) vs `solver="swap"` — `sdp` runs Bisection SDP + certified Top-Waterfill rounding + 1-swap polish; `swap` runs fast random-start balanced 1-swap polish on the exact same kernel matrix with zero `eigh` (`3x–5x` faster at `n >= 500`, `n = 10,000` across `50` strata in `218 ms`).
- `robustness` in `[0.0, 1.0]` (default `0.0`) — spectral robustness knob analogous to Gram–Schmidt Walk's `phi`. `0.0` maximizes covariate balance; `0.3..0.6` adds per-draw PSD kernel jitter, cutting out-of-sample worst-case adversarial variance `lambda_max(Cov(x))` by `65%–71%` (down to `1.5–1.8`) while staying `2.0x–2.8x` below `GSW(phi=0.1)` on `MMD^2`.
- `fisher_test` & `fisher_ci(..., method="studentized")` (default) — deterministic spectral SDP initialization guarantees exact cross-seed exchangeability whenever `balance_split` and `randomization_pool` share the same `mode`, `solver`, and design options. `fisher_test().rand_se` is computed on constant-TE shifted outcomes `y - tau_hat * I_T` (invariant to additive constant treatment effects). Wu & Ding (2021) studentized Fisher CIs (optionally `adjust="ridge"`) cut CI width `25%–49%` vs Neyman while holding `>= 95%` coverage under constant TE and moderate HTE (`var_ratio <= 4` at `n=80`, `<= 10` at `n=200`). **Caveat:** `rand_se` and randomization CIs (`method="studentized"` / `"inverted"`) assume constant additive treatment effects (or smooth HTE) and can under-cover under extreme single-unit HTE outliers (e.g., one unit with `tau_0 = 50` landing in control, where coverage drops to `~52%–60%`) or small `n <= 80` with `> 10x` arm variance ratio (`ci.var_ratio`); in those regimes use `method="neyman"`.

## Benchmarks

The full tables, ablations and timings are in [docs/benchmarks.md](https://github.com/ACNoonan/tw-balance/blob/main/docs/benchmarks.md).
Every number comes from a committed JSON file in [`benchmarks/`](https://github.com/ACNoonan/tw-balance/tree/main/benchmarks).

Four public `scikit-learn` datasets with real held-out outcomes, 200 assignment draws per cell.
Each cell is `MMD^2 (x1e3)` / RMSE of the Ridge-adjusted effect estimate. Lower is better for
both.

| Dataset (`n`, `p`) | Random | Rerandomization (1,000) | Gram–Schmidt Walk (`phi=0.1`) | `tw-balance` hybrid | `tw-balance` rbf |
|---|---:|---:|---:|---:|---:|
| `diabetes` (442, 10) | 4.03 / 0.0692 | 1.33 / 0.0692 | 1.01 / 0.0673 | 0.19 / 0.0662 | 0.12 / 0.0632 |
| `breast_cancer_bin` (568, 30) | 2.99 / 0.0394 | 1.71 / 0.0408 | 1.19 / 0.0428 | 0.30 / 0.0352 | 0.23 / 0.0385 |
| `breast_cancer_area` (568, 29) | 3.11 / 0.0066 | 1.78 / 0.0050 | 1.17 / 0.0069 | 0.31 / 0.0030 | 0.23 / 0.0032 |
| `wine_proline` (178, 12) | 9.09 / 0.1013 | 3.05 / 0.0840 | 2.04 / 0.0927 | 0.84 / 0.0793 | 0.53 / 0.0834 |

What the tables do and don't show:

- **Balance.** In `rbf` mode `tw-balance` has the lowest `MMD^2` on all four datasets, by
  3.8x to 8.3x against the better of rerandomization and the Gram–Schmidt Walk.
- **Estimate error after adjustment.** The gain is smaller. Against the best of the three
  other designs, the better `tw-balance` mode lowers RMSE by 6% on `diabetes` and
  `wine_proline`, 11% on `breast_cancer_bin` and 40% on `breast_cancer_area`. The other mode
  is 1% to 2% ahead on the first three. Which mode is better varies by dataset.
- **Speed.** Rerandomization is faster than `tw-balance` on both `n = 568` sets. `tw-balance`
  is faster than the benchmark's Gram–Schmidt Walk, and that implementation is not the fastest
  one possible ([notes](https://github.com/ACNoonan/tw-balance/blob/main/docs/benchmarks.md)).
- **Where the gain comes from.** On the same kernel matrix, the 1-swap local search produces
  most of the `MMD^2` reduction. The SDP step supplies the warm start.
- **Each cell is one run** of 200 draws on one dataset, with no spread across seeds.

## How it works

1. Build a kernel matrix from the covariates: RBF for distributional balance (MMD),
   Mahalanobis for linear balance, or an even mix of the two (`hybrid`).
2. Solve a semidefinite relaxation of the balanced partition problem by bisection, with no
   external SDP solver.
3. Round it to an exact split with Top-Waterfill rounding, then improve it with 1-swap
   local search.
4. Repeat with fresh randomness to build a pool of assignments. The Fisher test and the
   confidence intervals compare your observed statistic against that pool.

## Testing

```bash
PYTHONPATH=src uv run --with numpy --with scipy python -W error tests/test_tw_balance.py
```

## License

MIT. See [LICENSE](https://github.com/ACNoonan/tw-balance/blob/main/LICENSE).

# tw-balance

Balanced 50/50 A/B covariate matching via Bisection SDP + Top-Waterfill rounding, with exact Fisher randomization inference.

Pure `numpy` + `scipy` (zero external SDP solvers). Targets small- and medium-`n` experiments (`n = 40..500`: B2B account splits, geo tests, clinical trials, LLM evaluation splits) where random 50/50 assignment leaves large covariate imbalance on skewed or multi-cluster metrics.

## Install

```bash
pip install -e .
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
pool = randomization_pool(X, n_splits=200, mode="hybrid", seed=42)
y_obs = X[:, 0] + 0.35 * (res.x > 0)
fri = fisher_test(y_obs, res.x, pool)
print(fri.ate_estimate, fri.p_value)
```

CLI:

```bash
tw-balance accounts.csv --id-col 0 --mode hybrid --out assignments.csv --json
```

## Benchmark Summary (Skewed B2B `p=8` & Clinical/Eval `p=20`, `n=80..500`)

Measured across 3 datasets x 200 draws (`600` realizations/method/cell, `tau = 0.35`, `alpha = 0.05`):

| Regime (`n`) | Mechanism | Unique Splits | Locked Pairs (`|r|>0.9`) | `D_M` | `MMD^2 (x1e3)` | FRI Power (`lin / nl / whale`) | FRI Type-I |
|---|---|---:|---:|---:|---:|---|---:|
| `saas_b2b_p8` (`80`) | `Rerand_1000` | `200/200` | `0.00%` | `0.202` | `5.26` | `0.78 / 0.49 / 0.65` | `0.050` |
| | `PairMatch_Rand` | `200/200` | `1.27%` | `0.344` | `5.07` | `0.76 / 0.46 / 0.60` | `0.050` |
| | **`tw-balance` (`hybrid`)** | **`200/200`** | **`0.00%`** | **`0.068`** | `2.03` | `0.83 / 0.56 / 0.74` | `0.050` |
| | **`tw-balance` (`rbf`)** | **`200/200`** | `0.03%` | `0.138` | **`1.04`** | **`0.90 / 0.55 / 0.83`** | `0.050` |
| `eval_clinical_p20` (`80`) | `Rerand_1000` | `200/200` | `0.00%` | `0.561` | `9.95` | `0.58 / 0.45 / 0.51` | `0.050` |
| | `PairMatch_Rand` | `200/200` | `1.27%` | `0.767` | `12.21` | `0.46 / 0.39 / 0.55` | `0.050` |
| | **`tw-balance` (`hybrid`)** | **`200/200`** | **`0.00%`** | **`0.207`** | `4.04` | **`0.84 / 0.48 / 0.74`** | `0.050` |
| | **`tw-balance` (`rbf`)** | **`200/200`** | `0.01%` | `0.397` | **`2.69`** | `0.83 / 0.49 / 0.77` | `0.050` |

## Testing

```bash
uv run --with numpy --with scipy python -W error tests/test_tw_balance.py
```

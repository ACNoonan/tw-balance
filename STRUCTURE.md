# STRUCTURE

**Kind: artifact.** Standalone Python library (`numpy` + `scipy` only) implementing Bisection SDP + Top-Waterfill balanced A/B (and `2^k`-arm) covariate matching, exact covariate-adjusted Fisher randomization tests, and randomization confidence intervals.

```
pyproject.toml                        PEP 621 package metadata & `tw-balance` CLI entrypoint (v0.2.0)
README.md                             API docs, CLI usage, 4-pillar benchmarks, and referee ablations
STRUCTURE.md                          this file
LICENSE                               MIT license
src/tw_balance/
  __init__.py                         public API exports
  core.py                             Bisection SDP, Top-Waterfill, 1-swap polish, strata/weights/impute, multi-arm
  inference.py                        randomization_pool, studentized/Ridge-CUPED fisher_test, fisher_ci
  cli.py                              CSV command-line interface (--strata-col, --weights, --impute, --arms, --solver)
tests/
  test_tw_balance.py                  8-group verification suite (runs under `python -W error`)
benchmarks/
  bench_gsw_and_cuped.py              head-to-head vs Gram-Schmidt Walk + Lin (2013) & Ridge-CUPED
  results_gsw_and_cuped.json          committed GSW + CUPED benchmark output
  bench_comprehensive_suite.py        4-pillar suite: real sklearn datasets, HTE/CI, scaling, adversarial
  results_comprehensive_suite.json    committed 4-pillar benchmark output
  bench_referee_ablations.py          Kernel-GSW, SDP vs 1-swap, exact Blossom matching, adversarial HTE CI
  results_referee_ablations.json      committed referee ablation output
```

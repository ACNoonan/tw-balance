# STRUCTURE

**Kind: artifact.** Standalone Python library (`numpy` + `scipy` only) implementing Bisection SDP + Top-Waterfill balanced A/B covariate matching and exact Fisher randomization inference.

```
pyproject.toml                        PEP 621 package metadata & `tw-balance` CLI entrypoint
README.md                             API docs, CLI usage, and 4-pillar benchmark summary
STRUCTURE.md                          this file
LICENSE                               MIT license
src/tw_balance/
  __init__.py                         public API exports
  core.py                             Bisection SDP, 14-knot Top-Waterfill bias, 1-swap polish, balance_split
  inference.py                        randomization_pool & exact Fisher randomization test (fisher_test)
  cli.py                              CSV command-line interface
tests/
  test_tw_balance.py                  6-group verification suite (runs under `python -W error`)
benchmarks/
  bench_gsw_and_cuped.py              head-to-head vs Gram-Schmidt Walk + Lin (2013) & Ridge-CUPED
  results_gsw_and_cuped.json          committed GSW + CUPED benchmark output
  bench_comprehensive_suite.py        4-pillar suite: real sklearn datasets, HTE/CI, scaling, adversarial
  results_comprehensive_suite.json    committed 4-pillar benchmark output
```

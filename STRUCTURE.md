# STRUCTURE

**Kind: artifact.** Standalone Python library (`numpy` + `scipy` only) implementing balanced A/B (50/50, unequal holdouts, and `2^k`-arm) covariate matching via Bisection SDP + Top-Waterfill rounding, exact covariate-adjusted Fisher randomization inference, and spectral robustness control.

```
pyproject.toml                          PEP 621 package metadata & `tw-balance` CLI entrypoint (v0.3.2)
README.md                               what it is, quick start, options, CLI, and a benchmark summary
STRUCTURE.md                            this file
LICENSE                                 MIT license
src/tw_balance/
  __init__.py                           public API exports
  core.py                               Bisection SDP, Top-Waterfill, 1-swap, K-block unequal splits, strata/weights/impute, robustness, multi-arm
  inference.py                          randomization_pool (+ max_eig_cov), studentized/Ridge-CUPED fisher_test, fisher_ci
  cli.py                                CSV CLI (--treat-frac, --robustness, --strata-col, --weights, --impute, --arms, --solver)
docs/
  benchmarks.md                         full benchmark tables, ablations, timings and edge cases
tests/
  test_tw_balance.py                    13-group verification suite (runs under `python -W error`)
benchmarks/
  bench_gsw_and_cuped.py                head-to-head vs Gram-Schmidt Walk + Lin (2013) & Ridge-CUPED
  results_gsw_and_cuped.json            committed GSW + CUPED benchmark output
  bench_comprehensive_suite.py          4-pillar suite: real sklearn datasets, HTE/CI, scaling, adversarial
  results_comprehensive_suite.json      committed 4-pillar benchmark output
  bench_referee_ablations.py            Kernel-GSW, SDP vs 1-swap, exact Blossom matching, adversarial HTE CI
  results_referee_ablations.json        committed referee ablation output
  bench_unequal_and_robustness.py       unequal 20/80 & 10/90 holdouts + spectral robustness Pareto frontier vs GSW
  results_unequal_and_robustness.json   committed unequal + robustness benchmark output
```

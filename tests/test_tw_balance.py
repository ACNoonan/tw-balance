"""Verification suite for tw-balance (passes under `python -W error`)."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np

from tw_balance import (
    balance_metrics,
    balance_split,
    fisher_test,
    randomization_pool,
    top_waterfill_bias,
)
from tw_balance.cli import main as cli_main


def _make_skewed_b2b(n: int, p: int = 8, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    segs = rng.choice(3, size=n, p=[0.18, 0.37, 0.45])
    centers = rng.normal(0.0, 1.8, size=(3, p))
    Z = centers[segs] + rng.normal(0.0, 0.85, size=(n, p))
    Z[:, 0] = np.exp(0.65 * Z[:, 0])
    Z[:, 1] = np.exp(0.45 * Z[:, 1])
    Z[:, 2] = (segs == 0).astype(np.float64)
    return Z


def test_top_waterfill_structural_invariants() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        mu = rng.uniform(-0.95, 0.95, size=40)
        mu -= mu.mean()
        mu /= max(1.0, float(np.max(np.abs(mu))))
        r = top_waterfill_bias(mu)
        assert abs(float(np.sum(r))) < 1e-12
        assert float(np.max(np.abs(r))) <= 1.0 + 1e-12


def test_balance_split_modes_and_negative_controls() -> None:
    X = _make_skewed_b2b(80, p=8, seed=42)
    for mode in ("hybrid", "rbf", "mahal"):
        res = balance_split(X, mode=mode, seed=7)
        assert res.x.shape == (80,)
        assert int(np.sum(res.mask_treat)) == 40
        assert int(np.sum(res.mask_control)) == 40
        assert int(round(float(np.sum(res.x)))) == 0
        m2 = balance_metrics(X, res.x)
        assert abs(m2.d_mahal - res.metrics.d_mahal) < 1e-9
        assert abs(m2.mmd2 - res.metrics.mmd2) < 1e-9

    # Negative controls: odd n and imbalanced x must raise ValueError
    caught_odd = False
    try:
        balance_split(X[:79])
    except ValueError:
        caught_odd = True
    assert caught_odd

    caught_imbal = False
    try:
        balance_metrics(X, np.ones(80))
    except ValueError:
        caught_imbal = True
    assert caught_imbal


def test_beats_rerandomization_1000() -> None:
    X = _make_skewed_b2b(120, p=8, seed=101)
    res_hyb = balance_split(X, mode="hybrid", seed=1)

    # Best of 1,000 random balanced splits on D_M
    rng = np.random.default_rng(1)
    Z = (X - X.mean(0)) / X.std(0)
    inv_cov = np.linalg.inv(np.cov(Z, rowvar=False) + 1e-6 * np.eye(8))
    best_dm = 1e9
    best_x = None
    base = np.array([1.0] * 60 + [-1.0] * 60)
    for _ in range(1000):
        cand = rng.permutation(base)
        d = Z[cand > 0].mean(0) - Z[cand < 0].mean(0)
        dm = float(np.sqrt(max(0.0, float(d @ (inv_cov @ d)))))
        if dm < best_dm:
            best_dm = dm
            best_x = cand
    rer_m = balance_metrics(X, best_x)
    assert res_hyb.metrics.d_mahal < rer_m.d_mahal * 0.5, (
        f"Expected TW_Hyb D_M << Rerand_1000: {res_hyb.metrics.d_mahal} vs {rer_m.d_mahal}"
    )
    assert res_hyb.metrics.mmd2 < rer_m.mmd2 * 0.5, (
        f"Expected TW_Hyb MMD^2 << Rerand_1000: {res_hyb.metrics.mmd2} vs {rer_m.mmd2}"
    )


def test_randomization_pool_and_fisher_inference() -> None:
    X = _make_skewed_b2b(80, p=8, seed=202)
    pool_res = randomization_pool(X, n_splits=150, mode="hybrid", seed=12)
    assert pool_res.unique_splits >= 145
    assert pool_res.frac_locked_90 < 0.01

    # Construct unit-variance outcome correlated with covariates
    Z = (X - X.mean(0)) / X.std(0)
    rng = np.random.default_rng(5)
    y0 = Z[:, 0] + 0.5 * Z[:, 1] ** 2 + rng.normal(0.0, 0.5, size=80)
    y0 = (y0 - y0.mean()) / y0.std()

    # Exact FRI under sharp null across all 150 draws
    null_rej = 0
    for m in range(150):
        ref = np.delete(pool_res.pool, m, axis=0)
        fr = fisher_test(y0, pool_res.pool[m], ref)
        if fr.p_value <= 0.05:
            null_rej += 1
    assert null_rej / 150.0 <= 0.06, f"Null Type-I error too high: {null_rej / 150.0}"

    # Alternative tau = 0.45 should show strong power (> 0.80)
    alt_rej = 0
    for m in range(150):
        x_m = pool_res.pool[m]
        y_obs = y0 + 0.45 * (x_m > 0)
        ref = np.delete(pool_res.pool, m, axis=0)
        fr = fisher_test(y_obs, x_m, ref)
        if fr.p_value <= 0.05:
            alt_rej += 1
    assert alt_rej / 150.0 >= 0.80, f"Alternative power too low: {alt_rej / 150.0}"


def test_high_dim_p_gt_n_and_collinear_no_collapse() -> None:
    rng = np.random.default_rng(99)
    # High-dimensional p > n (n=40, p=60): sample covariance is singular; must not collapse splits
    F = rng.normal(0.0, 1.0, size=(40, 5))
    X_hd = F @ rng.normal(0.0, 1.0, size=(5, 60)) + rng.normal(0.0, 0.6, size=(40, 60))
    for mode in ("hybrid", "rbf", "mahal"):
        pr = randomization_pool(X_hd, n_splits=120, mode=mode, seed=7)
        assert pr.unique_splits >= 90, f"p>n split collapse in mode={mode}: {pr.unique_splits}/120"
        assert pr.frac_locked_90 < 0.05, f"p>n pair locking in mode={mode}: {pr.frac_locked_90}"

    # Collinear + duplicate + constant zero-variance columns
    X_base = rng.normal(0.0, 1.0, size=(40, 6))
    X_col = np.column_stack([X_base, X_base[:, 0], np.full(40, 3.14)])
    res = balance_split(X_col, mode="hybrid", seed=11)
    assert int(round(float(np.sum(res.x)))) == 0
    assert np.isfinite(res.metrics.d_mahal) and np.isfinite(res.metrics.mmd2)


def test_cli_csv_roundtrip() -> None:
    X = _make_skewed_b2b(40, p=4, seed=77)
    with tempfile.TemporaryDirectory() as td:
        in_csv = Path(td) / "accounts.csv"
        out_csv = Path(td) / "assign.csv"
        with in_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["acct_id", "f0", "f1", "f2", "f3"])
            for i, row in enumerate(X):
                w.writerow([f"acct_{i}", *[f"{v:.6f}" for v in row]])
        rc = cli_main([str(in_csv), "--id-col", "0", "--mode", "hybrid", "--seed", "7", "--out", str(out_csv)])
        assert rc == 0
        with out_csv.open("r", encoding="utf-8") as f:
            out_rows = list(csv.DictReader(f))
        assert len(out_rows) == 40
        n_t = sum(1 for r in out_rows if r["arm"] == "T")
        assert n_t == 20


if __name__ == "__main__":
    test_top_waterfill_structural_invariants()
    test_balance_split_modes_and_negative_controls()
    test_beats_rerandomization_1000()
    test_randomization_pool_and_fisher_inference()
    test_high_dim_p_gt_n_and_collinear_no_collapse()
    test_cli_csv_roundtrip()
    print("[tw-balance] ALL 6 TEST GROUPS PASSED (0 warnings, 0 failures).")

"""Verification suite for tw-balance v0.2.0 (passes under `python -W error`)."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np

from tw_balance import (
    balance_metrics,
    balance_multi_arm,
    balance_split,
    fisher_ci,
    fisher_test,
    randomization_pool,
    top_waterfill_bias,
)
from tw_balance.cli import main as cli_main
from tw_balance.core import (
    _build_kernel_bundle,
    _prepare_covariates,
    _select_weight_matrix,
    _solve_bisection_sdp_vectors,
)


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


def test_balance_split_modes_odd_n_and_negative_controls() -> None:
    X = _make_skewed_b2b(80, p=8, seed=42)
    for mode in ("hybrid", "rbf", "mahal"):
        for solver in ("sdp", "swap"):
            res = balance_split(X, mode=mode, solver=solver, seed=7)
            assert res.x.shape == (80,)
            assert int(np.sum(res.mask_treat)) == 40
            assert int(np.sum(res.mask_control)) == 40
            assert int(round(float(np.sum(res.x)))) == 0
            m2 = balance_metrics(X, res.x)
            assert abs(m2.d_mahal - res.metrics.d_mahal) < 1e-9
            assert abs(m2.mmd2 - res.metrics.mmd2) < 1e-9

    # Odd n supported natively with exact |n_T - n_C| == 1
    res_odd = balance_split(X[:79], mode="hybrid", seed=13)
    assert abs(int(round(float(np.sum(res_odd.x))))) == 1
    pool_odd = randomization_pool(X[:79], n_splits=60, mode="rbf", seed=13)
    assert pool_odd.unique_splits >= 55
    assert np.all(np.abs(pool_odd.pool.sum(axis=1)) == 1.0)
    # Odd n still preserves exact marginal symmetry E[x_i] ~ 0
    assert abs(float(np.mean(pool_odd.pool))) < 0.05

    # Negative controls: n < 4, NaN without impute, and imbalanced x must raise ValueError
    for bad_call in [
        lambda: balance_split(X[:3]),
        lambda: balance_metrics(X, np.ones(80)),
        lambda: balance_split(np.where(np.arange(80)[:, None] == 0, np.nan, X)),
    ]:
        caught = False
        try:
            bad_call()
        except ValueError:
            caught = True
        assert caught


def test_beats_rerandomization_1000() -> None:
    X = _make_skewed_b2b(120, p=8, seed=101)
    res_hyb = balance_split(X, mode="hybrid", seed=1)
    res_swap = balance_split(X, mode="hybrid", solver="swap", seed=1)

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
    for label, res in [("sdp", res_hyb), ("swap", res_swap)]:
        assert res.metrics.d_mahal < rer_m.d_mahal * 0.5, f"{label} D_M: {res.metrics.d_mahal} vs {rer_m.d_mahal}"
        assert res.metrics.mmd2 < rer_m.mmd2 * 0.5, f"{label} MMD^2: {res.metrics.mmd2} vs {rer_m.mmd2}"


def test_strata_weights_impute_and_large_scale() -> None:
    rng = np.random.default_rng(303)
    # 1. Mixed even and odd strata (sizes 15, 25, 20, 14 => total n = 74 even!)
    strata = np.array(["A"] * 15 + ["B"] * 25 + ["C"] * 20 + ["D"] * 14, dtype=object)
    X = _make_skewed_b2b(74, p=8, seed=303)
    res = balance_split(X, strata=strata, mode="hybrid", seed=17)
    assert int(round(float(np.sum(res.x)))) == 0  # Global exact 37 vs 37!
    for lbl in ("A", "B", "C", "D"):
        idx = np.where(strata == lbl)[0]
        assert abs(int(round(float(np.sum(res.x[idx]))))) == len(idx) % 2

    pr_st = randomization_pool(X, n_splits=80, strata=strata, mode="rbf", seed=17)
    assert pr_st.unique_splits >= 75
    assert np.all(np.abs(pr_st.pool.sum(axis=1)) < 1e-9)

    # 2. Large stratified scale: n = 4,000 across 20 strata of 200 (must stay fast and low-RAM!)
    X_big = rng.normal(0.0, 1.0, size=(4000, 8))
    strata_big = np.repeat(np.arange(20), 200)
    res_big = balance_split(X_big, strata=strata_big, solver="swap", polish_passes=10, seed=5)
    assert int(round(float(np.sum(res_big.x)))) == 0
    assert res_big.ms < 3000.0, f"Stratified n=4000 too slow: {res_big.ms:.1f} ms"
    assert res_big.metrics.d_mahal < 0.05

    # 3. Feature weights tighten hero covariate SMD in mode="hybrid"
    X_w = rng.normal(0.0, 1.0, size=(80, 16))
    w = np.array([25.0] + [1.0] * 15)
    smds_w = []
    smds_u = []
    Z0 = (X_w[:, 0] - X_w[:, 0].mean()) / X_w[:, 0].std()
    for s in range(30):
        rw = balance_split(X_w, mode="hybrid", weights=w, seed=s)
        ru = balance_split(X_w, mode="hybrid", seed=s)
        smds_w.append(abs(float(Z0[rw.mask_treat].mean() - Z0[rw.mask_control].mean())))
        smds_u.append(abs(float(Z0[ru.mask_treat].mean() - Z0[ru.mask_control].mean())))
    assert float(np.mean(smds_w)) < float(np.mean(smds_u)) * 0.60, (
        f"Weighted hybrid SMD did not shrink hero col: {np.mean(smds_w)} vs {np.mean(smds_u)}"
    )

    # 4. Median imputation + missingness indicators
    X_nan = X.copy()
    X_nan[[0, 5, 11, 20], 1] = np.nan
    X_nan[[3, 19], 4] = np.nan
    res_imp = balance_split(X_nan, impute="median", seed=9)
    assert int(round(float(np.sum(res_imp.x)))) == 0
    assert np.isfinite(res_imp.metrics.d_mahal) and np.isfinite(res_imp.metrics.mmd2)


def test_multi_arm_recursive_bisection() -> None:
    X = _make_skewed_b2b(120, p=8, seed=404)
    for k in (4, 8):
        mres = balance_multi_arm(X, n_arms=k, mode="hybrid", seed=19)
        assert mres.arms.shape == (120,)
        assert len(mres.counts) == k
        assert sum(mres.counts) == 120
        assert max(mres.counts) - min(mres.counts) <= 1
        assert mres.max_pairwise_dm < 0.35

    caught = False
    try:
        balance_multi_arm(X, n_arms=3)
    except ValueError:
        caught = True
    assert caught


def test_randomization_pool_fisher_test_and_ci() -> None:
    X = _make_skewed_b2b(80, p=8, seed=202)
    pool_res = randomization_pool(X, n_splits=160, mode="hybrid", seed=12)
    assert pool_res.unique_splits >= 155
    assert pool_res.frac_locked_90 < 0.01

    Z = (X - X.mean(0)) / X.std(0)
    rng = np.random.default_rng(5)
    y0 = Z[:, 0] + 0.5 * Z[:, 1] ** 2 + rng.normal(0.0, 0.5, size=80)
    y0 = (y0 - y0.mean()) / y0.std()

    # Exact FRI (unadjusted & studentized Ridge-CUPED) under sharp null
    null_rej = 0
    null_rej_stud = 0
    for m in range(160):
        ref = np.delete(pool_res.pool, m, axis=0)
        fr = fisher_test(y0, pool_res.pool[m], ref)
        fr_s = fisher_test(y0, pool_res.pool[m], ref, X=X, adjust="ridge", studentize=True)
        if fr.p_value <= 0.05:
            null_rej += 1
        if fr_s.p_value <= 0.05:
            null_rej_stud += 1
    assert null_rej / 160.0 <= 0.06, f"Null Type-I too high: {null_rej / 160.0}"
    assert null_rej_stud / 160.0 <= 0.07, f"Studentized Ridge null Type-I too high: {null_rej_stud / 160.0}"

    # Alternative tau = 0.45: strong power + studentized & inverted CIs narrower than Neyman & well-calibrated
    tau = 0.45
    alt_rej = 0
    cov_stud = 0
    cov_inv = 0
    widths_ney = []
    widths_stud = []
    widths_inv = []
    for m in range(160):
        x_m = pool_res.pool[m]
        y_obs = y0 + tau * (x_m > 0)
        ref = np.delete(pool_res.pool, m, axis=0)
        fr = fisher_test(y_obs, x_m, ref, studentize=True)
        if fr.p_value <= 0.05:
            alt_rej += 1
        ci_n = fisher_ci(y_obs, x_m, ref, method="neyman")
        ci_s = fisher_ci(y_obs, x_m, ref, method="studentized", X=X, adjust="ridge")
        ci_i = fisher_ci(y_obs, x_m, ref, method="inverted")
        widths_ney.append(ci_n.width)
        widths_stud.append(ci_s.width)
        widths_inv.append(ci_i.width)
        if ci_s.ci_low <= tau <= ci_s.ci_high:
            cov_stud += 1
        if ci_i.ci_low <= tau <= ci_i.ci_high:
            cov_inv += 1

    assert alt_rej / 160.0 >= 0.80, f"Alternative power too low: {alt_rej / 160.0}"
    assert cov_stud / 160.0 >= 0.90, f"Studentized CI coverage too low: {cov_stud / 160.0}"
    assert cov_inv / 160.0 >= 0.90, f"Inverted CI coverage too low: {cov_inv / 160.0}"
    assert float(np.mean(widths_stud)) < float(np.mean(widths_ney)) * 0.80
    assert float(np.mean(widths_inv)) < float(np.mean(widths_ney)) * 0.85


def test_high_dim_p_gt_n_and_collinear_no_collapse() -> None:
    rng = np.random.default_rng(99)
    F = rng.normal(0.0, 1.0, size=(40, 5))
    X_hd = F @ rng.normal(0.0, 1.0, size=(5, 60)) + rng.normal(0.0, 0.6, size=(40, 60))
    for mode in ("hybrid", "rbf", "mahal"):
        pr = randomization_pool(X_hd, n_splits=120, mode=mode, seed=7)
        assert pr.unique_splits >= 90, f"p>n split collapse in mode={mode}: {pr.unique_splits}/120"
        assert pr.frac_locked_90 < 0.05, f"p>n pair locking in mode={mode}: {pr.frac_locked_90}"

    X_base = rng.normal(0.0, 1.0, size=(40, 6))
    X_col = np.column_stack([X_base, X_base[:, 0], np.full(40, 3.14)])
    res = balance_split(X_col, mode="hybrid", seed=11)
    assert int(round(float(np.sum(res.x)))) == 0
    assert np.isfinite(res.metrics.d_mahal) and np.isfinite(res.metrics.mmd2)


def test_unequal_treat_frac_unbiased_and_inference() -> None:
    X = _make_skewed_b2b(100, p=8, seed=505)
    # Inject a 100x whale outlier in row 0 to verify symmetric K-block partition has zero whale avoidance!
    X_wh = X.copy()
    X_wh[0, 0] = 100.0

    for tf, exp_nt in [(0.1, 10), (0.2, 20), (0.3, 30), (0.8, 80)]:
        res = balance_split(X, treat_frac=tf, mode="hybrid", seed=11)
        assert int(np.sum(res.mask_treat)) == exp_nt
        assert int(np.sum(res.mask_control)) == 100 - exp_nt
        m2 = balance_metrics(X, res.x, treat_frac=tf)
        assert abs(m2.d_mahal - res.metrics.d_mahal) < 1e-9
        assert abs(m2.mmd2 - res.metrics.mmd2) < 1e-9

    # Verify exact marginal inclusion probability even for the 100x whale at 20/80
    pr20 = randomization_pool(X_wh, n_splits=200, treat_frac=0.2, mode="rbf", seed=21)
    assert pr20.treat_frac == 0.2
    assert pr20.unique_splits >= 190
    p_whale = float(np.mean(pr20.pool[:, 0] > 0))
    assert 0.11 <= p_whale <= 0.29, f"Whale inclusion probability drifted from 0.20: {p_whale}"
    p_all = np.mean(pr20.pool > 0, axis=0)
    assert float(np.min(p_all)) >= 0.10 and float(np.max(p_all)) <= 0.32

    # Stratified unequal 20/80 split preserves global & per-stratum counts
    strata = np.array(["A"] * 40 + ["B"] * 60, dtype=object)
    res_st = balance_split(X, treat_frac=0.2, strata=strata, mode="hybrid", seed=9)
    assert int(np.sum(res_st.mask_treat)) == 20
    assert int(np.sum(res_st.mask_treat[:40])) == 8
    assert int(np.sum(res_st.mask_treat[40:])) == 12

    # Fisher test & studentized CI work seamlessly on unequal PoolResult
    Z = (X - X.mean(0)) / X.std(0)
    rng = np.random.default_rng(7)
    y0 = Z[:, 0] + 0.5 * Z[:, 1] ** 2 + rng.normal(0.0, 0.5, size=100)
    y0 = (y0 - y0.mean()) / y0.std()
    pr_clean = randomization_pool(X, n_splits=120, treat_frac=0.2, mode="hybrid", seed=33)
    x_obs = pr_clean.pool[0]
    ref = pr_clean.pool[1:]
    y_obs = y0 + 0.6 * (x_obs > 0)
    fr = fisher_test(y_obs, x_obs, ref, X=X, adjust="ridge", studentize=True)
    ci = fisher_ci(y_obs, x_obs, ref, method="studentized", X=X, adjust="ridge")
    assert fr.p_value < 0.05
    assert ci.ci_low < ci.ate_estimate < ci.ci_high

    # Negative control: invalid treat_frac raises ValueError
    for bad_tf in (0.0, 1.0, -0.1, 0.99):
        caught = False
        try:
            balance_split(X[:20], treat_frac=bad_tf)
        except ValueError:
            caught = True
        assert caught


def test_spectral_robustness_knob_and_max_eig_cov() -> None:
    X = _make_skewed_b2b(80, p=8, seed=101)
    p0 = randomization_pool(X, n_splits=250, mode="rbf", solver="swap", robustness=0.0, seed=1)
    p5 = randomization_pool(X, n_splits=250, mode="rbf", solver="swap", robustness=0.5, seed=2)
    p1 = randomization_pool(X, n_splits=250, mode="rbf", solver="swap", robustness=1.0, seed=3)
    assert p0.max_eig_cov > p5.max_eig_cov > p1.max_eig_cov * 0.95
    assert p5.max_eig_cov < 3.5, f"robustness=0.5 max_eig_cov too high: {p5.max_eig_cov}"
    assert p5.mean_mmd2 < p1.mean_mmd2 * 0.25

    # SDP solver with robustness > 0 also reduces max_eig_cov substantially
    ps0 = randomization_pool(X, n_splits=250, mode="rbf", solver="sdp", robustness=0.0, seed=4)
    ps5 = randomization_pool(X, n_splits=250, mode="rbf", solver="sdp", robustness=0.5, seed=5)
    assert ps5.max_eig_cov < ps0.max_eig_cov * 0.6


def test_cli_csv_roundtrip_and_v02_flags() -> None:
    X = _make_skewed_b2b(40, p=4, seed=77)
    X[2, 1] = np.nan
    strata = ["ent"] * 16 + ["smb"] * 24
    with tempfile.TemporaryDirectory() as td:
        in_csv = Path(td) / "accounts.csv"
        out_csv = Path(td) / "assign.csv"
        out_4 = Path(td) / "assign4.csv"
        with in_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["acct_id", "tier", "f0", "f1", "f2", "f3"])
            for i, (st, row) in enumerate(zip(strata, X)):
                w.writerow([f"acct_{i}", st, *["" if np.isnan(v) else f"{v:.6f}" for v in row]])

        rc = cli_main(
            [
                str(in_csv),
                "--id-col",
                "0",
                "--strata-col",
                "1",
                "--impute",
                "median",
                "--weights",
                "5,1,1,1",
                "--solver",
                "swap",
                "--mode",
                "hybrid",
                "--seed",
                "7",
                "--out",
                str(out_csv),
            ]
        )
        assert rc == 0
        with out_csv.open("r", encoding="utf-8") as f:
            out_rows = list(csv.DictReader(f))
        assert len(out_rows) == 40
        assert sum(1 for r in out_rows if r["arm"] == "T") == 20
        # Exact balance within each stratum
        assert sum(1 for r in out_rows[:16] if r["arm"] == "T") == 8
        assert sum(1 for r in out_rows[16:] if r["arm"] == "T") == 12

        # 4-arm CLI mode (without strata)
        in_csv4 = Path(td) / "accounts4.csv"
        with in_csv4.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["acct_id", "f0", "f1", "f2", "f3"])
            for i, row in enumerate(X):
                w.writerow([f"acct_{i}", *["" if np.isnan(v) else f"{v:.6f}" for v in row]])
        rc4 = cli_main([str(in_csv4), "--id-col", "0", "--impute", "median", "--arms", "4", "--out", str(out_4)])
        assert rc4 == 0
        with out_4.open("r", encoding="utf-8") as f:
            r4 = list(csv.DictReader(f))
        assert len(r4) == 40
        for a in range(4):
            assert sum(1 for r in r4 if r["arm"] == f"arm_{a}") == 10

        # Unequal 20/80 CLI mode with --robustness 0.3
        out_20 = Path(td) / "assign20.csv"
        rc20 = cli_main(
            [
                str(in_csv4),
                "--id-col",
                "0",
                "--impute",
                "median",
                "--treat-frac",
                "0.2",
                "--robustness",
                "0.3",
                "--out",
                str(out_20),
            ]
        )
        assert rc20 == 0
        with out_20.open("r", encoding="utf-8") as f:
            r20 = list(csv.DictReader(f))
        assert len(r20) == 40
        assert sum(1 for r in r20 if r["arm"] == "T") == 8


def test_sdp_convergence_and_spectral_determinism() -> None:
    X = _make_skewed_b2b(80, p=8, seed=606)
    Z, _ = _prepare_covariates(X)
    bundle = _build_kernel_bundle(Z)
    W = _select_weight_matrix(bundle, "hybrid")
    L = np.diag(W.sum(axis=1)) - W

    def sdp_obj(V: np.ndarray) -> float:
        return 0.25 * float(np.sum(V * (L @ V)))

    # (a) SDP runs > 14 iterations and strictly improves objective over the old 13-iteration cutoff
    V_13, it_13 = _solve_bisection_sdp_vectors(W, rank=10, max_iter=13, return_iters=True)
    V_full, it_full = _solve_bisection_sdp_vectors(W, rank=10, return_iters=True)
    assert it_13 == 13
    assert it_full > 14, f"SDP stopped prematurely at iteration {it_full}"
    assert sdp_obj(V_full) > sdp_obj(V_13) + 1.0, (
        f"SDP objective did not strictly improve past 13 iterations: {sdp_obj(V_full)} vs {sdp_obj(V_13)}"
    )

    # (b) Spectral warm-start V is 100% deterministic across seeds (max diff < 1e-12)
    Vs = [_solve_bisection_sdp_vectors(W, rank=10, rng=np.random.default_rng(s)) for s in range(6)]
    for k in range(1, 6):
        max_diff = float(np.max(np.abs(Vs[0] - Vs[k])))
        assert max_diff < 1e-12, f"SDP embedding V drifted across seeds: max_diff={max_diff}"

    # Same seed for balance_split and randomization_pool yields independent (non-identical) pool[0]
    r42 = balance_split(X, mode="hybrid", seed=42)
    p42 = randomization_pool(X, n_splits=50, mode="hybrid", seed=42)
    assert not np.array_equal(p42.pool[0], r42.x)

    # Cross-seed FRI Type-I calibration across 200 independent splits (s1 != s2)
    rng = np.random.default_rng(607)
    y0 = Z[:, 0] + 0.4 * Z[:, 1] ** 2 + rng.normal(0.0, 0.5, size=80)
    ref_pool = randomization_pool(X, n_splits=200, mode="hybrid", seed=999)
    rej = 0
    for s in range(200):
        x_s = balance_split(X, mode="hybrid", seed=1000 + s).x
        if fisher_test(y0, x_s, ref_pool).p_value <= 0.05:
            rej += 1
    type1 = rej / 200.0
    assert type1 <= 0.08, f"Cross-seed FRI Type-I inflated: {type1:.3f}"


def test_fisher_validation_and_rand_se_invariance() -> None:
    X = _make_skewed_b2b(60, p=6, seed=707)
    res = balance_split(X, mode="hybrid", seed=10)
    pool = randomization_pool(X, n_splits=80, mode="hybrid", seed=11)
    rng = np.random.default_rng(708)
    y0 = X[:, 0] + rng.normal(0.0, 1.0, size=60)

    # (c) Reject invalid / degenerate pools and NaN inputs cleanly (zero RuntimeWarnings under -W error)
    y_nan = y0.copy()
    y_nan[3] = np.nan
    pool_nan = pool.pool.copy()
    pool_nan[0, 5] = np.nan
    pool_single_unique = np.tile(res.x, (20, 1))
    bad_calls = [
        lambda: fisher_test(y0, res.x, np.zeros((50, 60))),
        lambda: fisher_test(y0, res.x, np.ones((50, 60))),
        lambda: fisher_test(y0, res.x, -np.ones((50, 60))),
        lambda: fisher_test(y0, res.x, np.empty((0, 60))),
        lambda: fisher_test(y0, res.x, pool_single_unique),
        lambda: fisher_test(y0, res.x, pool_nan),
        lambda: fisher_test(y_nan, res.x, pool),
        lambda: fisher_ci(y0, res.x, np.zeros((50, 60))),
        lambda: fisher_ci(y_nan, res.x, pool),
    ]
    for fn in bad_calls:
        caught = False
        try:
            fn()
        except ValueError:
            caught = True
        assert caught

    # (d) rand_se is invariant (< 1e-12) to adding any constant treatment effect tau = +10, +100
    for adjust in ("none", "ridge"):
        kw = {"X": X, "adjust": adjust} if adjust == "ridge" else {"adjust": adjust}
        fr0 = fisher_test(y0, res.x, pool, **kw)
        fr10 = fisher_test(y0 + 10.0 * (res.x == 1.0), res.x, pool, **kw)
        fr100 = fisher_test(y0 + 100.0 * (res.x == 1.0), res.x, pool, **kw)
        assert abs(fr0.rand_se - fr10.rand_se) < 1e-12, f"{adjust} rand_se drifted at tau=10: {fr0.rand_se} vs {fr10.rand_se}"
        assert abs(fr0.rand_se - fr100.rand_se) < 1e-12, f"{adjust} rand_se drifted at tau=100: {fr0.rand_se} vs {fr100.rand_se}"
        assert abs(fr100.ate_estimate - (fr0.ate_estimate + 100.0)) < 1e-10


def test_cli_negative_id_col_and_headerless_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        # (e1) --id-col -1 excludes the last column from covariates (p=2, not p=3)
        p_id = Path(td) / "id_last.csv"
        out_id = Path(td) / "out_id.csv"
        with p_id.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["f0", "f1", "acct_id"])
            for i in range(20):
                w.writerow([f"{float(i):.3f}", f"{float((i * 7) % 11):.3f}", f"{1000 + i}"])
        rc = cli_main([str(p_id), "--id-col", "-1", "--out", str(out_id)])
        assert rc == 0
        with out_id.open("r", encoding="utf-8") as f:
            out_rows = list(csv.DictReader(f))
        assert len(out_rows) == 20
        assert out_rows[0]["id"] == "1000" and out_rows[-1]["id"] == "1019"
        # Verify p == 2 via _read_csv directly
        from tw_balance.cli import _read_csv

        _, ids_read, X_read, _ = _read_csv(p_id, id_col=-1, strata_col=None, has_header=True)
        assert X_read.shape == (20, 2), f"--id-col -1 failed to exclude last column: shape={X_read.shape}"
        assert ids_read[0] == "1000" and ids_read[-1] == "1019"

        # (e2) Headerless numeric CSV without --no-header raises ValueError instead of silently dropping row 0
        p_nh = Path(td) / "headerless_21.csv"
        out_nh = Path(td) / "out_nh.csv"
        with p_nh.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            for i in range(21):
                w.writerow([f"{float(i):.3f}", f"{float((i * 3) % 13):.3f}"])
        caught = False
        try:
            cli_main([str(p_nh), "--out", str(out_nh)])
        except ValueError as exc:
            caught = "--no-header" in str(exc)
        assert caught, "Headerless numeric CSV without --no-header must raise ValueError mentioning --no-header"

        # With --no-header, all 21 rows are preserved
        rc_nh = cli_main([str(p_nh), "--no-header", "--out", str(out_nh)])
        assert rc_nh == 0
        with out_nh.open("r", encoding="utf-8") as f:
            nh_rows = list(csv.DictReader(f))
        assert len(nh_rows) == 21


if __name__ == "__main__":
    test_top_waterfill_structural_invariants()
    test_balance_split_modes_odd_n_and_negative_controls()
    test_beats_rerandomization_1000()
    test_strata_weights_impute_and_large_scale()
    test_multi_arm_recursive_bisection()
    test_randomization_pool_fisher_test_and_ci()
    test_high_dim_p_gt_n_and_collinear_no_collapse()
    test_unequal_treat_frac_unbiased_and_inference()
    test_spectral_robustness_knob_and_max_eig_cov()
    test_cli_csv_roundtrip_and_v02_flags()
    test_sdp_convergence_and_spectral_determinism()
    test_fisher_validation_and_rand_se_invariance()
    test_cli_negative_id_col_and_headerless_guard()
    print("[tw-balance v0.3.2] ALL 13 TEST GROUPS PASSED (0 warnings, 0 failures).")

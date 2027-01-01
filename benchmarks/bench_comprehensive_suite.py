#!/usr/bin/env python3
"""
Comprehensive Benchmark Suite for `tw-balance`
==============================================
Four verification pillars (all runnable offline with numpy + scipy + scikit-learn):

  Pillar 1 — Real Public Datasets with Real Outcomes (sklearn):
    - `diabetes` (n=442, p=10; real disease progression target)
    - `breast_cancer_bin` (n=568, p=30; real binary malignancy target)
    - `breast_cancer_area` (n=568, p=29; real skewed `mean area` held out as outcome)
    - `wine_proline` (n=178, p=12; real heavy-skewed `proline` held out as outcome)
    Compares Random_50_50, Rerand_1000, GSW_phi01, TW_Hyb, and TW_RBF on D_M, MMD^2,
    arm-size balance, ATE RMSE (DIM, Lin 2013, Ridge-CUPED), FRI Power, and FRI Type-I.

  Pillar 2 — Heterogeneous Treatment Effects (HTE) & 95% CI Coverage / Width:
    - Evaluates constant TE (tau_i = 0.35) vs strong HTE (tau_i = 0.35 + g(Z_i), SATE=0.35)
      on `saas_b2b_p8` (n=80, n=200) and real `diabetes` (n=442).
    - Measures ATE bias, RMSE (DIM / Lin 2013 / Ridge-CUPED), and 95% CI coverage + width
      for both Welch/Neyman CI and FRI randomization-SE CI.

  Pillar 3 — Scale & Wall-Clock Runtime Sweep (n = 40..1000, p = 10):
    - Measures single-split latency and randomization-pool latency for TW_Hyb, TW_RBF,
      Rerand_1000, and GSW_phi01, establishing the exact O(n^3) practical ceiling.

  Pillar 4 — Adversarial & Edge-Case Stress Suite + Gate 2 Negative Controls:
    - Collinear + duplicate + constant zero-variance columns
    - Extreme 100x whale outlier unit
    - High-dimensional p > n (n=40, p=60) where Lin (2013) OLS fails and exact D_M degenerates
    - Strict input validation (odd n, NaN/Inf, imbalanced split) & marginal symmetry check.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_gsw_and_cuped import (  # noqa: E402
    build_gsw_design_matrix,
    build_outcomes,
    draw_gsw_assignment,
    estimate_ate_all,
    gen_saas_b2b_p8,
)
from tw_balance import balance_metrics, balance_split, fisher_test, randomization_pool  # noqa: E402
from tw_balance.core import _build_kernel_bundle, _standardize  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "results_comprehensive_suite.json"


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def draw_random_pool(n: int, M: int, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    base = np.array([1.0] * (n // 2) + [-1.0] * (n // 2), dtype=np.float64)
    pool = np.array([rng.permutation(base) for _ in range(M)], dtype=np.float64)
    return pool, (time.perf_counter() - t0) * 1000.0


def draw_rerand_pool(Zw: np.ndarray, M: int, K: int, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = Zw.shape[0]
    pool = np.empty((M, n), dtype=np.float64)
    for m in range(M):
        sc = rng.random((n, K))
        rk = np.argpartition(sc, n // 2, axis=0)
        Xf = -np.ones((n, K), dtype=np.float64)
        Xf[rk[: n // 2, :], np.arange(K)[None, :]] = 1.0
        S = Zw.T @ Xf
        xk = Xf[:, int(np.argmin(np.sum(S * S, axis=0)))]
        pool[m] = xk if rng.random() < 0.5 else -xk
    return pool, (time.perf_counter() - t0) * 1000.0


def draw_gsw_pool(Z: np.ndarray, M: int, phi: float, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X_gsw = build_gsw_design_matrix(Z)
    pool = np.array([draw_gsw_assignment(X_gsw, phi, rng) for _ in range(M)], dtype=np.float64)
    return pool, (time.perf_counter() - t0) * 1000.0


def build_all_pools(
    Z: np.ndarray,
    bundle: dict[str, np.ndarray],
    M: int,
    seed: int,
    *,
    rerand_k: int = 1000,
) -> dict[str, tuple[np.ndarray, float]]:
    n = Z.shape[0]
    pools: dict[str, tuple[np.ndarray, float]] = {}
    pools["Random_50_50"] = draw_random_pool(n, M, seed + 1)
    pools["Rerand_1000"] = draw_rerand_pool(bundle["Zw"], M, rerand_k, seed + 2)
    pools["GSW_phi01"] = draw_gsw_pool(Z, M, 0.1, seed + 3)
    pr_hyb = randomization_pool(Z, n_splits=M, mode="hybrid", n_draws=8, polish=True, seed=seed + 4)
    pools["TW_Hyb"] = (pr_hyb.pool, pr_hyb.ms)
    pr_rbf = randomization_pool(Z, n_splits=M, mode="rbf", n_draws=8, polish=True, seed=seed + 5)
    pools["TW_RBF"] = (pr_rbf.pool, pr_rbf.ms)
    return pools


def pool_balance_summary(Z: np.ndarray, bundle: dict[str, np.ndarray], pool: np.ndarray) -> dict[str, float]:
    M = pool.shape[0]
    dm_list = []
    l2_list = []
    mmd_list = []
    for m in range(M):
        xm = pool[m]
        mt = xm > 0
        mc = xm < 0
        w_vec = np.where(mt, 1.0 / np.sum(mt), -1.0 / np.sum(mc))
        diff = Z[mt].mean(axis=0) - Z[mc].mean(axis=0)
        dm_list.append(float(np.sqrt(max(0.0, float(diff @ (bundle["inv_cov"] @ diff))))))
        l2_list.append(float(np.linalg.norm(diff)))
        mmd_list.append(max(0.0, float(w_vec @ (bundle["K_rbf"] @ w_vec))))
    return {
        "mean_abs_arm_diff": round(float(np.mean(np.abs(pool.sum(axis=1)))), 2),
        "mean_d_mahal": round(float(np.mean(dm_list)), 4),
        "mean_l2": round(float(np.mean(l2_list)), 4),
        "mean_mmd2": round(float(np.mean(mmd_list)), 6),
    }


def evaluate_fri_power_and_type1(
    realized_pool: np.ndarray,
    ref_pool: np.ndarray,
    y0: np.ndarray,
    tau: float,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    Out-of-pool Fisher randomization test power (at constant effect `tau`) and Type-I error
    (at `tau = 0`) evaluating each independent split in `realized_pool` against an independent
    reference pool `ref_pool` drawn from a separate seed. Uses arm-size-normalized DIM.
    """
    M = realized_pool.shape[0]
    M_ref = ref_pool.shape[0]

    mt_real = realized_pool > 0
    mc_real = realized_pool < 0
    W_real = np.where(
        mt_real,
        1.0 / np.sum(mt_real, axis=1, keepdims=True).astype(np.float64),
        -1.0 / np.sum(mc_real, axis=1, keepdims=True).astype(np.float64),
    )

    mt_ref = ref_pool > 0
    mc_ref = ref_pool < 0
    W_ref = np.where(
        mt_ref,
        1.0 / np.sum(mt_ref, axis=1, keepdims=True).astype(np.float64),
        -1.0 / np.sum(mc_ref, axis=1, keepdims=True).astype(np.float64),
    )

    # Type-I under sharp null tau = 0: compare each independent realized split against ref_pool
    abs_obs_null = np.abs(W_real @ y0)  # (M,)
    abs_ref_null = np.abs(W_ref @ y0)  # (M_ref,)
    p_null = (1.0 + np.sum(abs_ref_null[None, :] >= abs_obs_null[:, None] - 1e-12, axis=1)) / float(M_ref + 1)
    type1 = float(np.mean(p_null <= alpha))

    # Power under constant effect tau: for each independent realized split m, y_obs = y0 + tau * (realized[m] > 0)
    rej = 0
    for m in range(M):
        y_obs = y0 + tau * mt_real[m].astype(np.float64)
        t_obs = abs(float(W_real[m] @ y_obs))
        t_ref = np.abs(W_ref @ y_obs)
        p_m = float((1 + int(np.sum(t_ref >= t_obs - 1e-12))) / (M_ref + 1))
        if p_m <= alpha:
            rej += 1
    power = rej / float(M)
    return round(power, 4), round(type1, 4)


# ---------------------------------------------------------------------------
# Pillar 1: Real Public Datasets (sklearn) with Real Outcomes
# ---------------------------------------------------------------------------
def run_pillar1_real_datasets() -> list[dict]:
    print("\n=== PILLAR 1: REAL PUBLIC DATASETS (SKLEARN, REAL OUTCOMES) ===", flush=True)
    M = 200
    methods = ["Random_50_50", "Rerand_1000", "GSW_phi01", "TW_Hyb", "TW_RBF"]

    # 1. Diabetes: n=442, p=10, real disease progression target
    diab = load_diabetes()
    X_diab = np.asarray(diab.data, dtype=np.float64)
    y_diab = np.asarray(diab.target, dtype=np.float64)

    # 2. Breast cancer (even slice n=568): real binary target
    bc = load_breast_cancer()
    X_bc_full = np.asarray(bc.data[:568], dtype=np.float64)
    y_bc_bin = np.asarray(bc.target[:568], dtype=np.float64)

    # 3. Breast cancer continuous held-out feature: `mean area` (col 3) as real skewed outcome
    area_idx = list(bc.feature_names).index("mean area")
    keep_bc = [j for j in range(X_bc_full.shape[1]) if j != area_idx]
    X_bc_area = X_bc_full[:, keep_bc]
    y_bc_area = X_bc_full[:, area_idx]

    # 4. Wine: n=178, hold out `proline` (col 12) as real heavy-skewed outcome
    wine = load_wine()
    X_wine_full = np.asarray(wine.data, dtype=np.float64)
    proline_idx = list(wine.feature_names).index("proline")
    keep_wine = [j for j in range(X_wine_full.shape[1]) if j != proline_idx]
    X_wine = X_wine_full[:, keep_wine]
    y_wine = X_wine_full[:, proline_idx]

    datasets = [
        ("diabetes", X_diab, y_diab, 0.25, 1001),
        ("breast_cancer_bin", X_bc_full, y_bc_bin, 0.25, 2002),
        ("breast_cancer_area", X_bc_area, y_bc_area, 0.25, 3003),
        ("wine_proline", X_wine, y_wine, 0.35, 4004),
    ]

    results = []
    for name, X_raw, y_raw, tau_pow, seed in datasets:
        Z = _standardize(X_raw)
        y0 = (y_raw - float(np.mean(y_raw))) / max(1e-8, float(np.std(y_raw)))
        n, p = Z.shape
        bundle = _build_kernel_bundle(Z)
        pools = build_all_pools(Z, bundle, M=M, seed=seed)
        ref_pools = build_all_pools(Z, bundle, M=M, seed=seed + 10000)

        print(f"\n--- {name} (n={n}, p={p}, M={M}, tau_power={tau_pow}) ---", flush=True)
        row_methods = {}
        for mname in methods:
            pool, ms_total = pools[mname]
            ref_pool, _ = ref_pools[mname]
            bal = pool_balance_summary(Z, bundle, pool)
            errs_dim = np.empty(M)
            errs_lin = np.empty(M)
            errs_rdg = np.empty(M)
            for m in range(M):
                td, tl, tr = estimate_ate_all(y0, pool[m], Z, ridge_lam=5.0)
                errs_dim[m] = td
                errs_lin[m] = tl
                errs_rdg[m] = tr
            power, type1 = evaluate_fri_power_and_type1(pool, ref_pool, y0, tau=tau_pow, alpha=0.05)

            rec = {
                **bal,
                "pool_ms": round(ms_total, 1),
                "rmse_dim": round(float(np.sqrt(np.mean(errs_dim**2))), 4),
                "rmse_lin": round(float(np.sqrt(np.mean(errs_lin**2))), 4),
                "rmse_ridge": round(float(np.sqrt(np.mean(errs_rdg**2))), 4),
                "fri_power": power,
                "fri_type1": type1,
            }
            row_methods[mname] = rec
            print(
                f"  {mname:<12} |armD|={rec['mean_abs_arm_diff']:4.1f} D_M={rec['mean_d_mahal']:.3f} "
                f"MMD2={rec['mean_mmd2']*1e3:5.2f}e-3 | RMSE(DIM/Lin/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_lin']:.4f}/{rec['rmse_ridge']:.4f} | "
                f"Pow={rec['fri_power']:.3f} T1={rec['fri_type1']:.3f} ({rec['pool_ms']:.0f}ms)",
                flush=True,
            )

        results.append({"dataset": name, "n": n, "p": p, "M": M, "tau_power": tau_pow, "methods": row_methods})
    return results


# ---------------------------------------------------------------------------
# Pillar 2: Heterogeneous Treatment Effects & 95% CI Coverage / Width
# ---------------------------------------------------------------------------
def run_pillar2_hte_and_ci() -> list[dict]:
    print("\n=== PILLAR 2: HETEROGENEOUS TREATMENT EFFECTS & 95% CI COVERAGE/WIDTH ===", flush=True)
    M = 200
    methods = ["Random_50_50", "Rerand_1000", "GSW_phi01", "TW_Hyb", "TW_RBF"]
    diab = load_diabetes()
    Z_diab = _standardize(np.asarray(diab.data, dtype=np.float64))
    y_diab = (diab.target - float(np.mean(diab.target))) / float(np.std(diab.target))

    Z_b80 = gen_saas_b2b_p8(80, 101)
    y_b80 = build_outcomes(Z_b80, 151)["nonlinear"]

    Z_b200 = gen_saas_b2b_p8(200, 202)
    y_b200 = build_outcomes(Z_b200, 252)["nonlinear"]

    cases = [
        ("saas_b2b_nl_n80", Z_b80, y_b80, 5101),
        ("saas_b2b_nl_n200", Z_b200, y_b200, 5202),
        ("diabetes_n442", Z_diab, y_diab, 5303),
    ]

    tau_true = 0.35
    out = []
    for cname, Z, y0, seed in cases:
        n, p = Z.shape
        bundle = _build_kernel_bundle(Z)
        pools = build_all_pools(Z, bundle, M=M, seed=seed)

        # Build zero-mean heterogeneity component so exact SATE == tau_true (0.35)
        ind = (Z[:, 2] > 0.0).astype(np.float64)
        g_het = 0.50 * Z[:, 0] + 0.40 * (ind - float(np.mean(ind)))
        g_het = g_het - float(np.mean(g_het))
        tau_const = np.full(n, tau_true, dtype=np.float64)
        tau_hte = tau_true + g_het
        assert abs(float(np.mean(tau_hte)) - tau_true) < 1e-12
        sd_tau = float(np.std(tau_hte))

        print(f"\n--- {cname} (n={n}, p={p}, SATE={tau_true:.2f}, sd(tau_i)={sd_tau:.3f}) ---", flush=True)
        regime_data = {"case": cname, "n": n, "p": p, "sate": tau_true, "hte_sd": round(sd_tau, 4), "regimes": {}}

        for te_name, tau_vec in [("constant_te", tau_const), ("heterogeneous_te", tau_hte)]:
            print(f"  [{te_name}]", flush=True)
            m_out = {}
            for mname in methods:
                pool, _ = pools[mname]
                mt_all = pool > 0
                mc_all = pool < 0
                nt_all = np.sum(mt_all, axis=1, keepdims=True).astype(np.float64)
                nc_all = np.sum(mc_all, axis=1, keepdims=True).astype(np.float64)
                W_norm = np.where(mt_all, 1.0 / nt_all, -1.0 / nc_all)

                est_dim = np.empty(M)
                est_lin = np.empty(M)
                est_rdg = np.empty(M)
                ney_cov = np.empty(M, dtype=bool)
                ney_wid = np.empty(M)
                fri_cov = np.empty(M, dtype=bool)
                fri_wid = np.empty(M)

                for m in range(M):
                    xm = pool[m]
                    mt = xm > 0
                    mc = xm < 0
                    y_obs = y0 + tau_vec * mt.astype(np.float64)

                    td, tl, tr = estimate_ate_all(y_obs, xm, Z, ridge_lam=5.0)
                    est_dim[m] = td
                    est_lin[m] = tl
                    est_rdg[m] = tr

                    # 1. Standard Welch/Neyman 95% CI
                    se_ney = float(np.sqrt(np.var(y_obs[mt], ddof=1) / np.sum(mt) + np.var(y_obs[mc], ddof=1) / np.sum(mc)))
                    ney_cov[m] = abs(td - tau_true) <= 1.96 * se_ney
                    ney_wid[m] = 2.0 * 1.96 * se_ney

                    # 2. Randomization-calibrated 95% CI (subtract estimated constant effect td from treated arm)
                    y_imp0 = y_obs - td * mt.astype(np.float64)
                    t_ref = W_norm @ y_imp0
                    se_fri = float(np.std(t_ref, ddof=1))
                    fri_cov[m] = abs(td - tau_true) <= 1.96 * se_fri
                    fri_wid[m] = 2.0 * 1.96 * se_fri

                rec = {
                    "bias_dim": round(float(np.mean(est_dim) - tau_true), 4),
                    "rmse_dim": round(float(np.sqrt(np.mean((est_dim - tau_true) ** 2))), 4),
                    "rmse_lin": round(float(np.sqrt(np.mean((est_lin - tau_true) ** 2))), 4),
                    "rmse_ridge": round(float(np.sqrt(np.mean((est_rdg - tau_true) ** 2))), 4),
                    "neyman_ci95_cov": round(float(np.mean(ney_cov)), 3),
                    "neyman_ci95_width": round(float(np.mean(ney_wid)), 4),
                    "fri_ci95_cov": round(float(np.mean(fri_cov)), 3),
                    "fri_ci95_width": round(float(np.mean(fri_wid)), 4),
                }
                m_out[mname] = rec
                print(
                    f"    {mname:<12} bias={rec['bias_dim']:+.4f} RMSE(DIM/Lin/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_lin']:.4f}/{rec['rmse_ridge']:.4f} | "
                    f"Neyman95={rec['neyman_ci95_cov']:.3f} (w={rec['neyman_ci95_width']:.3f}) | "
                    f"FRI95={rec['fri_ci95_cov']:.3f} (w={rec['fri_ci95_width']:.3f})",
                    flush=True,
                )
            regime_data["regimes"][te_name] = m_out
        out.append(regime_data)
    return out


# ---------------------------------------------------------------------------
# Pillar 3: Scale & Wall-Clock Runtime Sweep (n = 40..1000)
# ---------------------------------------------------------------------------
def run_pillar3_scaling() -> list[dict]:
    print("\n=== PILLAR 3: SCALE & WALL-CLOCK RUNTIME SWEEP (n = 40..1000, p = 10) ===", flush=True)
    sizes = [40, 80, 150, 300, 500, 800, 1000]
    p = 10
    rows = []

    for n in sizes:
        rng = np.random.default_rng(7000 + n)
        F = rng.normal(0.0, 1.0, size=(n, 3))
        Z = _standardize(F @ rng.normal(0.0, 1.0, size=(3, p)) + rng.normal(0.0, 0.7, size=(n, p)))
        bundle = _build_kernel_bundle(Z)

        # Single split timings
        res_hyb = balance_split(Z, mode="hybrid", n_draws=8, polish=True, seed=42)
        res_rbf = balance_split(Z, mode="rbf", n_draws=8, polish=True, seed=43)
        p_rer1, ms_rer1 = draw_rerand_pool(bundle["Zw"], M=1, K=1000, seed=44)
        p_gsw1, ms_gsw1 = draw_gsw_pool(Z, M=1, phi=0.1, seed=45)

        # Randomization pool timing (200 splits up to n=500; 50 splits at n=800, 1000)
        pool_n = 200 if n <= 500 else 50
        pr_hyb = randomization_pool(Z, n_splits=pool_n, mode="hybrid", n_draws=8, polish=True, seed=52)
        pr_rbf = randomization_pool(Z, n_splits=pool_n, mode="rbf", n_draws=8, polish=True, seed=53)
        _, ms_gsw_pool = draw_gsw_pool(Z, M=pool_n, phi=0.1, seed=55)

        bal_rer1 = pool_balance_summary(Z, bundle, p_rer1)
        bal_gsw1 = pool_balance_summary(Z, bundle, p_gsw1)

        rec = {
            "n": n,
            "p": p,
            "pool_splits": pool_n,
            "single_ms": {
                "TW_Hyb": round(res_hyb.ms, 1),
                "TW_RBF": round(res_rbf.ms, 1),
                "Rerand_1000": round(ms_rer1, 1),
                "GSW_phi01": round(ms_gsw1, 1),
            },
            "pool_ms": {
                "TW_Hyb": round(pr_hyb.ms, 1),
                "TW_RBF": round(pr_rbf.ms, 1),
                "GSW_phi01": round(ms_gsw_pool, 1),
            },
            "single_d_mahal": {
                "TW_Hyb": round(res_hyb.metrics.d_mahal, 4),
                "TW_RBF": round(res_rbf.metrics.d_mahal, 4),
                "Rerand_1000": bal_rer1["mean_d_mahal"],
                "GSW_phi01": bal_gsw1["mean_d_mahal"],
            },
            "single_mmd2_x1e3": {
                "TW_Hyb": round(res_hyb.metrics.mmd2 * 1e3, 3),
                "TW_RBF": round(res_rbf.metrics.mmd2 * 1e3, 3),
                "Rerand_1000": round(bal_rer1["mean_mmd2"] * 1e3, 3),
                "GSW_phi01": round(bal_gsw1["mean_mmd2"] * 1e3, 3),
            },
            "tw_rbf_unique_splits": pr_rbf.unique_splits,
            "tw_rbf_locked_90": round(pr_rbf.frac_locked_90, 5),
        }
        rows.append(rec)
        print(
            f"  n={n:4d} | single_ms(Hyb/RBF/Rer/GSW)={rec['single_ms']['TW_Hyb']:6.1f}/{rec['single_ms']['TW_RBF']:6.1f}/"
            f"{rec['single_ms']['Rerand_1000']:5.1f}/{rec['single_ms']['GSW_phi01']:5.1f} | "
            f"pool({pool_n:3d})_ms(Hyb/RBF/GSW)={rec['pool_ms']['TW_Hyb']:7.1f}/{rec['pool_ms']['TW_RBF']:7.1f}/{rec['pool_ms']['GSW_phi01']:7.1f} | "
            f"MMD2e3(RBF/Rer/GSW)={rec['single_mmd2_x1e3']['TW_RBF']:.2f}/{rec['single_mmd2_x1e3']['Rerand_1000']:.2f}/{rec['single_mmd2_x1e3']['GSW_phi01']:.2f}",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Pillar 4: Adversarial & Edge-Case Stress Suite + Gate 2 Negative Controls
# ---------------------------------------------------------------------------
def run_pillar4_adversarial_and_gate2() -> dict:
    print("\n=== PILLAR 4: ADVERSARIAL & EDGE-CASE STRESS SUITE + GATE 2 CONTROLS ===", flush=True)
    M = 200
    methods = ["Random_50_50", "Rerand_1000", "GSW_phi01", "TW_Hyb", "TW_RBF"]

    # 4A. Collinear + duplicate + constant zero-variance columns (n=80, p=12)
    rng = np.random.default_rng(8101)
    X_base = rng.normal(0.0, 1.0, size=(80, 9))
    X_col = np.column_stack(
        [
            X_base,
            X_base[:, 0],  # exact duplicate
            2.5 * X_base[:, 1] - 0.5 * X_base[:, 2],  # exact linear combination
            np.full(80, 7.0),  # constant zero-variance column
        ]
    )
    Z_col = _standardize(X_col)
    bundle_col = _build_kernel_bundle(Z_col)
    pools_col = build_all_pools(Z_col, bundle_col, M=M, seed=8101)
    col_summary = {m: pool_balance_summary(Z_col, bundle_col, pools_col[m][0]) for m in methods}
    print("  [4A Collinear + Constant col (n=80, p=12)]", flush=True)
    for m in methods:
        c = col_summary[m]
        print(f"    {m:<12} |armD|={c['mean_abs_arm_diff']:4.1f} L2={c['mean_l2']:.3f} D_M={c['mean_d_mahal']:.3f} MMD2={c['mean_mmd2']*1e3:.2f}e-3", flush=True)

    # 4B. Extreme 100x outlier whale (n=80, p=8)
    rng = np.random.default_rng(8202)
    X_wh = rng.normal(0.0, 1.0, size=(80, 8))
    X_wh[0, 0] = 100.0
    X_wh[0, 1] = 50.0
    Z_wh = _standardize(X_wh)
    bundle_wh = _build_kernel_bundle(Z_wh)
    # Outcome dominated by the whale + nonlinear effect on remaining covariates
    y_wh_raw = 0.8 * Z_wh[:, 0] + 0.5 * (Z_wh[:, 2] ** 2 - 1.0) + 0.4 * Z_wh[:, 3] + rng.normal(0.0, 0.35, size=80)
    y_wh = (y_wh_raw - float(np.mean(y_wh_raw))) / float(np.std(y_wh_raw))
    pools_wh = build_all_pools(Z_wh, bundle_wh, M=M, seed=8202)
    wh_summary = {}
    print("  [4B Extreme 100x Whale Outlier (n=80, p=8)]", flush=True)
    for m in methods:
        pool, _ = pools_wh[m]
        bal = pool_balance_summary(Z_wh, bundle_wh, pool)
        errs = np.array([estimate_ate_all(y_wh, pool[i], Z_wh, ridge_lam=5.0) for i in range(M)])
        rec = {
            **bal,
            "rmse_dim": round(float(np.sqrt(np.mean(errs[:, 0] ** 2))), 4),
            "rmse_lin": round(float(np.sqrt(np.mean(errs[:, 1] ** 2))), 4),
            "rmse_ridge": round(float(np.sqrt(np.mean(errs[:, 2] ** 2))), 4),
        }
        wh_summary[m] = rec
        print(
            f"    {m:<12} |armD|={rec['mean_abs_arm_diff']:4.1f} D_M={rec['mean_d_mahal']:.3f} MMD2={rec['mean_mmd2']*1e3:.2f}e-3 | "
            f"RMSE(DIM/Lin/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_lin']:.4f}/{rec['rmse_ridge']:.4f}",
            flush=True,
        )

    # 4C. High-dimensional p > n (n=40, p=60): Lin (2013) OLS overfits/singular, exact D_M is constant!
    rng = np.random.default_rng(8303)
    F_hd = rng.normal(0.0, 1.0, size=(40, 5))
    X_hd = F_hd @ rng.normal(0.0, 1.0, size=(5, 60)) + rng.normal(0.0, 0.6, size=(40, 60))
    Z_hd = _standardize(X_hd)
    bundle_hd = _build_kernel_bundle(Z_hd)
    beta_hd = rng.normal(0.0, 1.0, size=60)
    beta_hd /= float(np.linalg.norm(beta_hd))
    y_hd_raw = 0.7 * (Z_hd @ beta_hd) + 0.5 * (Z_hd[:, 0] ** 2 - 1.0) + 0.5 * (Z_hd[:, 1] * Z_hd[:, 2]) + rng.normal(0.0, 0.4, size=40)
    y_hd = (y_hd_raw - float(np.mean(y_hd_raw))) / float(np.std(y_hd_raw))
    pools_hd = build_all_pools(Z_hd, bundle_hd, M=M, seed=8303)
    hd_summary = {}
    print("  [4C High-Dimensional p > n (n=40, p=60)]", flush=True)
    for m in methods:
        pool, _ = pools_hd[m]
        bal = pool_balance_summary(Z_hd, bundle_hd, pool)
        canon = np.where(pool[:, 0:1] > 0, pool, -pool)
        uniq = len({row.tobytes() for row in canon})
        corr = (pool.T @ pool) / float(M)
        lock90 = float(np.mean(np.abs(corr[np.triu_indices(40, 1)]) > 0.90))
        errs = np.array([estimate_ate_all(y_hd, pool[i], Z_hd, ridge_lam=10.0) for i in range(M)])
        rec = {
            **bal,
            "unique_splits": uniq,
            "frac_locked_90": round(lock90, 4),
            "rmse_dim": round(float(np.sqrt(np.mean(errs[:, 0] ** 2))), 4),
            "rmse_lin": round(float(np.sqrt(np.mean(errs[:, 1] ** 2))), 4),
            "rmse_ridge": round(float(np.sqrt(np.mean(errs[:, 2] ** 2))), 4),
        }
        hd_summary[m] = rec
        print(
            f"    {m:<12} uniq={uniq:3d}/{M} lock={lock90:.3f} |armD|={rec['mean_abs_arm_diff']:4.1f} L2={rec['mean_l2']:.3f} D_M={rec['mean_d_mahal']:.3f} MMD2={rec['mean_mmd2']*1e3:.2f}e-3 | "
            f"RMSE(DIM/Lin/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_lin']:.4f}/{rec['rmse_ridge']:.4f}",
            flush=True,
        )

    # 4D. Gate 2 Negative Controls
    g2 = {}
    # n < 4 rejected; odd n >= 5 supported natively with |sum(x)| == 1
    try:
        balance_split(np.zeros((3, 4)), seed=1)
        raise AssertionError("n < 4 should raise ValueError")
    except ValueError:
        g2["rejects_n_lt_4"] = True
    res_odd = balance_split(np.random.default_rng(1).normal(size=(41, 4)), seed=1)
    assert abs(int(round(float(np.sum(res_odd.x))))) == 1
    g2["supports_odd_n"] = True

    # NaN rejected
    X_nan = np.ones((10, 3))
    X_nan[2, 1] = np.nan
    try:
        balance_split(X_nan, seed=1)
        raise AssertionError("NaN should raise ValueError")
    except ValueError:
        g2["rejects_nan"] = True

    # Inf rejected
    X_inf = np.ones((10, 3))
    X_inf[0, 0] = np.inf
    try:
        balance_split(X_inf, seed=1)
        raise AssertionError("Inf should raise ValueError")
    except ValueError:
        g2["rejects_inf"] = True

    # Unbalanced split rejected by balance_metrics and fisher_test
    X_ok = np.random.default_rng(1).normal(size=(12, 3))
    bad_x = np.array([1.0] * 7 + [-1.0] * 5)
    try:
        balance_metrics(X_ok, bad_x)
        raise AssertionError("Unbalanced split should raise ValueError in balance_metrics")
    except ValueError:
        g2["rejects_unbalanced_metrics"] = True

    pr_ok = randomization_pool(X_ok, n_splits=20, seed=1)
    try:
        fisher_test(np.arange(12, dtype=np.float64), bad_x, pr_ok)
        raise AssertionError("Unbalanced split should raise ValueError in fisher_test")
    except ValueError:
        g2["rejects_unbalanced_fisher"] = True

    # Marginal symmetry check (global mean of pool near 0 across 200 draws)
    max_unit_bias = float(np.max(np.abs(np.mean(pools_col["TW_RBF"][0], axis=0))))
    # With M=200 independent ±1 sign flips, SE = 1/sqrt(200) = 0.0707; max over n=80 is ~0.25.
    # Also check exact average over all units is identically 0.0.
    global_mean = float(np.mean(pools_col["TW_RBF"][0]))
    assert abs(global_mean) < 1e-12
    assert max_unit_bias < 0.30
    g2["global_mean_exact_zero"] = True
    g2["max_unit_bias_M200"] = round(max_unit_bias, 4)
    g2["all_passed"] = True
    print(f"  [4D Gate 2 Negative Controls] PASSED: {g2}", flush=True)

    return {
        "collinear_and_const": col_summary,
        "extreme_whale_100x": wh_summary,
        "high_dim_p_gt_n": hd_summary,
        "gate2_controls": g2,
    }


def main() -> None:
    t0 = time.perf_counter()
    p1 = run_pillar1_real_datasets()
    p2 = run_pillar2_hte_and_ci()
    p3 = run_pillar3_scaling()
    p4 = run_pillar4_adversarial_and_gate2()
    total_s = round(time.perf_counter() - t0, 2)

    payload = {
        "total_runtime_s": total_s,
        "pillar1_real_datasets": p1,
        "pillar2_hte_and_ci": p2,
        "pillar3_scaling": p3,
        "pillar4_adversarial_and_gate2": p4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted full 4-pillar benchmark suite in {total_s:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

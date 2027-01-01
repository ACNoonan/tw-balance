#!/usr/bin/env python3
"""
Referee Ablations & Adversarial HTE CI Stress Test for `tw-balance`
===================================================================
Four sharp ablations answering the main questions a skeptical statistician or
causal-inference reviewer will ask before `v0.2.0`:

  Ablation 1 — Kernel-GSW (`KGSW_k15`, `KGSW_k30`) vs `tw-balance`:
    Runs Gram-Schmidt Walk (`phi=0.1`) on top-k RBF kernel-PCA features of the exact
    same median-bandwidth RBF kernel, isolating how much gain comes from the RBF kernel
    vs Bisection SDP + Top-Waterfill + 1-swap polish (plus exact |n_T-n_C|=0 and speed).

  Ablation 2 — Bisection SDP + Top-Waterfill vs Random-Start 1-Swap Polish:
    Compares `TW_NoPolish` (pure SDP + Top-Waterfill), `Rand1Swap_1`, `Rand1Swap_8`,
    and `TW_Full` on the exact same `W_rbf` and `W_hyb` matrices to measure what SDP +
    Top-Waterfill contributes before polish, after polish, and on split diversity/runtime.

  Ablation 3 — Exact Min-Weight Non-Bipartite Pair Matching (Edmonds Blossom):
    Compares exact optimal Mahalanobis and Euclidean pair matching (`networkx`) against
    `tw-balance` on balance, ATE RMSE, and pair locking (`|r| > 0.90`).

  Ablation 4 — Adversarial HTE 95% CI Coverage Stress Test (v0.2.0 `fisher_ci` design):
    Tests nonlinear HTE (`tau_i ~ Z_0^2`), 4x arm-variance ratio (`Var(Y(1)) = 4 Var(Y(0))`),
    and opposite-slope HTE (`tau_i = 0.35 - 1.5 y0`) comparing Neyman CI, unstudentized
    FRI-SE CI, studentized FRI CI (Wu & Ding 2021), and Ridge-CUPED studentized FRI CI.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.datasets import load_diabetes, load_wine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_comprehensive_suite import (  # noqa: E402
    draw_gsw_pool,
    draw_random_pool,
    draw_rerand_pool,
    pool_balance_summary,
)
from bench_gsw_and_cuped import (  # noqa: E402
    build_gsw_design_matrix,
    build_outcomes,
    draw_gsw_assignment,
    estimate_ate_all,
    gen_eval_clinical_p20,
    gen_saas_b2b_p8,
)
from tw_balance import randomization_pool  # noqa: E402
from tw_balance.core import (  # noqa: E402
    _build_kernel_bundle,
    _cut_value,
    _local_1swap_polish,
    _standardize,
)

OUT_JSON = ROOT / "benchmarks" / "results_referee_ablations.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pool_diversity(pool: np.ndarray) -> tuple[int, float]:
    M, n = pool.shape
    canon = np.where(pool[:, 0:1] > 0, pool, -pool)
    uniq = len({row.tobytes() for row in canon})
    corr = (pool.T @ pool) / float(M)
    lock90 = float(np.mean(np.abs(corr[np.triu_indices(n, 1)]) > 0.90))
    return uniq, round(lock90, 5)


def build_kpca_features(K_rbf: np.ndarray, k: int) -> np.ndarray:
    """Centered top-k kernel PCA embedding Phi_k of K_rbf (same RBF kernel as tw-balance)."""
    n = K_rbf.shape[0]
    row_m = K_rbf.mean(axis=1, keepdims=True)
    col_m = K_rbf.mean(axis=0, keepdims=True)
    K_c = K_rbf - row_m - col_m + float(K_rbf.mean())
    evals, evecs = np.linalg.eigh(K_c)
    k_eff = min(k, n - 1)
    top_vals = np.maximum(evals[-k_eff:], 0.0)
    top_vecs = evecs[:, -k_eff:]
    Phi = top_vecs * np.sqrt(top_vals)[None, :]
    # Keep only non-zero columns
    keep = top_vals > 1e-10
    return Phi[:, keep]


def draw_kgsw_pool(
    K_rbf: np.ndarray,
    k: int,
    M: int,
    phi: float,
    seed: int,
    *,
    Z_concat: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    Phi = build_kpca_features(K_rbf, k)
    if Z_concat is not None:
        # Scale both blocks to unit Frobenius norm before concatenating
        Phi_s = Phi / max(1e-12, float(np.linalg.norm(Phi)))
        Z_s = Z_concat / max(1e-12, float(np.linalg.norm(Z_concat)))
        feat = np.hstack([Z_s, Phi_s])
    else:
        feat = Phi
    X_aug = build_gsw_design_matrix(feat)
    rng = np.random.default_rng(seed)
    pool = np.array([draw_gsw_assignment(X_aug, phi, rng) for _ in range(M)], dtype=np.float64)
    return pool, (time.perf_counter() - t0) * 1000.0


def draw_rand_1swap_pool(
    W: np.ndarray,
    M: int,
    n_starts: int,
    seed: int,
    max_passes: int = 25,
) -> tuple[np.ndarray, float]:
    """Random balanced 50/50 start(s) + exact same `_local_1swap_polish(W, ...)`."""
    t0 = time.perf_counter()
    n = W.shape[0]
    rng = np.random.default_rng(seed)
    base = np.array([1.0] * (n // 2) + [-1.0] * (n // 2), dtype=np.float64)
    pool = np.empty((M, n), dtype=np.float64)
    for m in range(M):
        best_c = -1e30
        best_x = base
        for _ in range(n_starts):
            cand = rng.permutation(base)
            c = _cut_value(W, cand)
            if c > best_c:
                best_c = c
                best_x = cand
        x_pol = _local_1swap_polish(W, best_x, max_passes=max_passes)
        if rng.random() < 0.5:
            x_pol = -x_pol
        pool[m] = x_pol
    return pool, (time.perf_counter() - t0) * 1000.0


def draw_exact_blossom_pool(dist_mat: np.ndarray, M: int, seed: int) -> tuple[np.ndarray, float]:
    """Exact minimum-weight non-bipartite pair matching via Edmonds' Blossom algorithm (`networkx`)."""
    t0 = time.perf_counter()
    n = dist_mat.shape[0]
    G = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            G.add_edge(i, j, weight=float(dist_mat[i, j]))
    matching = nx.algorithms.matching.min_weight_matching(G, weight="weight")
    pairs = [(min(u, v), max(u, v)) for u, v in matching]
    assert len(pairs) == n // 2, f"Incomplete matching: {len(pairs)} vs {n // 2}"

    rng = np.random.default_rng(seed)
    pool = np.empty((M, n), dtype=np.float64)
    for m in range(M):
        x = np.empty(n, dtype=np.float64)
        signs = np.where(rng.random(len(pairs)) < 0.5, 1.0, -1.0)
        for idx, (u, v) in enumerate(pairs):
            x[u] = signs[idx]
            x[v] = -signs[idx]
        pool[m] = x
    return pool, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Ablation 1: Kernel-GSW vs tw-balance
# ---------------------------------------------------------------------------
def run_ablation1_kernel_gsw() -> list[dict]:
    print("\n=== ABLATION 1: KERNEL-GSW (RBF KPCA -> GSW) VS TW-BALANCE ===", flush=True)
    M = 200
    wine = load_wine()
    X_w = np.asarray(wine.data, dtype=np.float64)
    p_idx = list(wine.feature_names).index("proline")
    Z_wine = _standardize(X_w[:, [j for j in range(X_w.shape[1]) if j != p_idx]])
    y_wine = (X_w[:, p_idx] - float(np.mean(X_w[:, p_idx]))) / float(np.std(X_w[:, p_idx]))

    diab = load_diabetes()
    Z_diab = _standardize(np.asarray(diab.data, dtype=np.float64))
    y_diab = (diab.target - float(np.mean(diab.target))) / float(np.std(diab.target))

    Z_b80 = gen_saas_b2b_p8(80, 101)
    y_b80 = build_outcomes(Z_b80, 151)["nonlinear"]

    Z_b200 = gen_saas_b2b_p8(200, 202)
    y_b200 = build_outcomes(Z_b200, 252)["nonlinear"]

    Z_c80 = gen_eval_clinical_p20(80, 101)
    y_c80 = build_outcomes(Z_c80, 151)["nonlinear"]

    cases = [
        ("saas_b2b_nl_n80", Z_b80, y_b80, 1101),
        ("saas_b2b_nl_n200", Z_b200, y_b200, 1202),
        ("eval_clin_nl_n80", Z_c80, y_c80, 1303),
        ("wine_proline_n178", Z_wine, y_wine, 1404),
        ("diabetes_n442", Z_diab, y_diab, 1505),
    ]

    out = []
    for cname, Z, y0, seed in cases:
        n, p = Z.shape
        bundle = _build_kernel_bundle(Z)
        pools = {
            "GSW_lin": draw_gsw_pool(Z, M, 0.1, seed + 1),
            "KGSW_rbf_k15": draw_kgsw_pool(bundle["K_rbf"], 15, M, 0.1, seed + 2),
            "KGSW_rbf_k30": draw_kgsw_pool(bundle["K_rbf"], 30, M, 0.1, seed + 3),
            "KGSW_hyb_k20": draw_kgsw_pool(bundle["K_rbf"], 20, M, 0.1, seed + 4, Z_concat=Z),
        }
        pr_hyb = randomization_pool(Z, n_splits=M, mode="hybrid", n_draws=8, polish=True, seed=seed + 5)
        pools["TW_Hyb"] = (pr_hyb.pool, pr_hyb.ms)
        pr_rbf = randomization_pool(Z, n_splits=M, mode="rbf", n_draws=8, polish=True, seed=seed + 6)
        pools["TW_RBF"] = (pr_rbf.pool, pr_rbf.ms)

        print(f"\n--- {cname} (n={n}, p={p}, M={M}) ---", flush=True)
        m_res = {}
        for mname, (pool, ms_tot) in pools.items():
            bal = pool_balance_summary(Z, bundle, pool)
            uniq, lock90 = pool_diversity(pool)
            errs = np.array([estimate_ate_all(y0, pool[i], Z, ridge_lam=5.0) for i in range(M)])
            rec = {
                **bal,
                "unique_splits": uniq,
                "frac_locked_90": lock90,
                "pool_ms": round(ms_tot, 1),
                "rmse_dim": round(float(np.sqrt(np.mean(errs[:, 0] ** 2))), 4),
                "rmse_ridge": round(float(np.sqrt(np.mean(errs[:, 2] ** 2))), 4),
            }
            m_res[mname] = rec
            print(
                f"  {mname:<13} |armD|={rec['mean_abs_arm_diff']:4.1f} D_M={rec['mean_d_mahal']:.3f} "
                f"MMD2={rec['mean_mmd2']*1e3:5.2f}e-3 | RMSE(DIM/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_ridge']:.4f} | "
                f"lock={lock90:.4f} ({rec['pool_ms']:6.0f}ms)",
                flush=True,
            )
        out.append({"case": cname, "n": n, "p": p, "methods": m_res})
    return out


# ---------------------------------------------------------------------------
# Ablation 2: SDP + Top-Waterfill vs Random-Start 1-Swap Polish
# ---------------------------------------------------------------------------
def run_ablation2_sdp_vs_1swap() -> list[dict]:
    print("\n=== ABLATION 2: BISECTION SDP + TOP-WATERFILL VS RANDOM-START 1-SWAP POLISH ===", flush=True)
    M = 200
    Z_b80 = gen_saas_b2b_p8(80, 101)
    y_b80 = build_outcomes(Z_b80, 151)["nonlinear"]
    Z_c80 = gen_eval_clinical_p20(80, 101)
    y_c80 = build_outcomes(Z_c80, 151)["nonlinear"]
    Z_b200 = gen_saas_b2b_p8(200, 202)
    y_b200 = build_outcomes(Z_b200, 252)["nonlinear"]
    diab = load_diabetes()
    Z_diab = _standardize(np.asarray(diab.data, dtype=np.float64))
    y_diab = (diab.target - float(np.mean(diab.target))) / float(np.std(diab.target))

    cases = [
        ("saas_b2b_n80", Z_b80, y_b80, "rbf", 2101),
        ("eval_clin_n80", Z_c80, y_c80, "hybrid", 2202),
        ("saas_b2b_n200", Z_b200, y_b200, "rbf", 2303),
        ("diabetes_n442", Z_diab, y_diab, "rbf", 2404),
    ]

    out = []
    for cname, Z, y0, mode, seed in cases:
        n, p = Z.shape
        bundle = _build_kernel_bundle(Z)
        W = bundle["W_rbf"] if mode == "rbf" else bundle["W_hyb"]

        pr_nopol = randomization_pool(Z, n_splits=M, mode=mode, n_draws=8, polish=False, seed=seed + 1)
        pr_full = randomization_pool(Z, n_splits=M, mode=mode, n_draws=8, polish=True, seed=seed + 2)
        p_r1, ms_r1 = draw_rand_1swap_pool(W, M=M, n_starts=1, seed=seed + 3, max_passes=25)
        p_r8, ms_r8 = draw_rand_1swap_pool(W, M=M, n_starts=8, seed=seed + 4, max_passes=25)

        pools = {
            "TW_NoPolish": (pr_nopol.pool, pr_nopol.ms),
            "Rand1Swap_1": (p_r1, ms_r1),
            "Rand1Swap_8": (p_r8, ms_r8),
            "TW_Full": (pr_full.pool, pr_full.ms),
        }

        print(f"\n--- {cname} (n={n}, p={p}, mode={mode}, M={M}) ---", flush=True)
        m_res = {}
        for mname, (pool, ms_tot) in pools.items():
            bal = pool_balance_summary(Z, bundle, pool)
            uniq, lock90 = pool_diversity(pool)
            errs = np.array([estimate_ate_all(y0, pool[i], Z, ridge_lam=5.0) for i in range(M)])
            cuts = [float(_cut_value(W, pool[i])) for i in range(M)]
            rec = {
                **bal,
                "mean_cut": round(float(np.mean(cuts)), 3),
                "unique_splits": uniq,
                "frac_locked_90": lock90,
                "pool_ms": round(ms_tot, 1),
                "rmse_dim": round(float(np.sqrt(np.mean(errs[:, 0] ** 2))), 4),
                "rmse_ridge": round(float(np.sqrt(np.mean(errs[:, 2] ** 2))), 4),
            }
            m_res[mname] = rec
            print(
                f"  {mname:<12} cut={rec['mean_cut']:8.2f} D_M={rec['mean_d_mahal']:.3f} MMD2={rec['mean_mmd2']*1e3:5.2f}e-3 | "
                f"RMSE(DIM/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_ridge']:.4f} | uniq={uniq:3d}/200 lock={lock90:.4f} ({rec['pool_ms']:6.0f}ms)",
                flush=True,
            )
        out.append({"case": cname, "n": n, "p": p, "mode": mode, "methods": m_res})
    return out


# ---------------------------------------------------------------------------
# Ablation 3: Exact Min-Weight Non-Bipartite Pair Matching (Blossom)
# ---------------------------------------------------------------------------
def run_ablation3_exact_blossom() -> list[dict]:
    print("\n=== ABLATION 3: EXACT MIN-WEIGHT NON-BIPARTITE MATCHING (BLOSSOM) VS TW-BALANCE ===", flush=True)
    M = 200
    wine = load_wine()
    X_w = np.asarray(wine.data, dtype=np.float64)
    p_idx = list(wine.feature_names).index("proline")
    Z_wine = _standardize(X_w[:, [j for j in range(X_w.shape[1]) if j != p_idx]])
    y_wine = (X_w[:, p_idx] - float(np.mean(X_w[:, p_idx]))) / float(np.std(X_w[:, p_idx]))

    Z_b80 = gen_saas_b2b_p8(80, 101)
    y_b80 = build_outcomes(Z_b80, 151)["nonlinear"]
    Z_c80 = gen_eval_clinical_p20(80, 101)
    y_c80 = build_outcomes(Z_c80, 151)["nonlinear"]
    Z_b200 = gen_saas_b2b_p8(200, 202)
    y_b200 = build_outcomes(Z_b200, 252)["nonlinear"]

    cases = [
        ("saas_b2b_nl_n80", Z_b80, y_b80, 3101),
        ("eval_clin_nl_n80", Z_c80, y_c80, 3202),
        ("wine_proline_n178", Z_wine, y_wine, 3303),
        ("saas_b2b_nl_n200", Z_b200, y_b200, 3404),
    ]

    out = []
    for cname, Z, y0, seed in cases:
        n, p = Z.shape
        bundle = _build_kernel_bundle(Z)
        Zw = bundle["Zw"]
        dist_mah = np.sqrt(np.maximum(0.0, np.sum((Zw[:, None, :] - Zw[None, :, :]) ** 2, axis=-1)))
        dist_euc = np.sqrt(np.maximum(0.0, np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)))

        p_bm, ms_bm = draw_exact_blossom_pool(dist_mah, M=M, seed=seed + 1)
        p_be, ms_be = draw_exact_blossom_pool(dist_euc, M=M, seed=seed + 2)
        pr_hyb = randomization_pool(Z, n_splits=M, mode="hybrid", n_draws=8, polish=True, seed=seed + 3)
        pr_rbf = randomization_pool(Z, n_splits=M, mode="rbf", n_draws=8, polish=True, seed=seed + 4)

        pools = {
            "Blossom_Mahal": (p_bm, ms_bm),
            "Blossom_Euc": (p_be, ms_be),
            "TW_Hyb": (pr_hyb.pool, pr_hyb.ms),
            "TW_RBF": (pr_rbf.pool, pr_rbf.ms),
        }

        print(f"\n--- {cname} (n={n}, p={p}, M={M}) ---", flush=True)
        m_res = {}
        for mname, (pool, ms_tot) in pools.items():
            bal = pool_balance_summary(Z, bundle, pool)
            uniq, lock90 = pool_diversity(pool)
            errs = np.array([estimate_ate_all(y0, pool[i], Z, ridge_lam=5.0) for i in range(M)])
            rec = {
                **bal,
                "unique_splits": uniq,
                "frac_locked_90": lock90,
                "pool_ms": round(ms_tot, 1),
                "rmse_dim": round(float(np.sqrt(np.mean(errs[:, 0] ** 2))), 4),
                "rmse_ridge": round(float(np.sqrt(np.mean(errs[:, 2] ** 2))), 4),
            }
            m_res[mname] = rec
            print(
                f"  {mname:<14} D_M={rec['mean_d_mahal']:.3f} MMD2={rec['mean_mmd2']*1e3:5.2f}e-3 | "
                f"RMSE(DIM/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_ridge']:.4f} | lock={lock90:.4f} ({rec['pool_ms']:6.0f}ms)",
                flush=True,
            )
        out.append({"case": cname, "n": n, "p": p, "methods": m_res})
    return out


# ---------------------------------------------------------------------------
# Ablation 4: Adversarial HTE Coverage Stress Test (v0.2.0 `fisher_ci` design)
# ---------------------------------------------------------------------------
def _neyman_se(y: np.ndarray, x: np.ndarray) -> float:
    mt = x > 0
    mc = x < 0
    return float(np.sqrt(np.var(y[mt], ddof=1) / np.sum(mt) + np.var(y[mc], ddof=1) / np.sum(mc)))


def _ridge_cuped_est_and_se(y: np.ndarray, x: np.ndarray, Z: np.ndarray, ridge_lam: float = 5.0) -> tuple[float, float]:
    mt = x > 0
    mc = x < 0
    Zt, Zc = Z[mt], Z[mc]
    yt, yc = y[mt], y[mc]
    m_yt, m_yc = float(yt.mean()), float(yc.mean())
    m_zt, m_zc = Zt.mean(axis=0), Zc.mean(axis=0)
    Z_pool = np.vstack([Zt - m_zt, Zc - m_zc])
    y_pool = np.concatenate([yt - m_yt, yc - m_yc])
    p = Z.shape[1]
    beta = np.linalg.solve(Z_pool.T @ Z_pool + ridge_lam * np.eye(p), Z_pool.T @ y_pool)
    y_adj = y - Z @ beta
    est = float(y_adj[mt].mean() - y_adj[mc].mean())
    se = float(np.sqrt(np.var(y_adj[mt], ddof=1) / np.sum(mt) + np.var(y_adj[mc], ddof=1) / np.sum(mc)))
    return est, max(se, 1e-12)


def run_ablation4_adversarial_hte_ci() -> list[dict]:
    print("\n=== ABLATION 4: ADVERSARIAL HTE 95% CI COVERAGE STRESS TEST ===", flush=True)
    M = 200
    tau_true = 0.35
    out = []

    for n, seed in [(80, 4101), (200, 4202)]:
        Z = gen_saas_b2b_p8(n, seed)
        y0 = build_outcomes(Z, seed + 50)["nonlinear"]
        rng = np.random.default_rng(seed + 99)

        # Build three adversarial HTE potential-outcome pairs (all exact SATE == 0.35)
        g_nl = 0.80 * (Z[:, 0] ** 2 - 1.0)
        g_nl -= float(np.mean(g_nl))
        tau_nl = tau_true + g_nl

        # 4x arm variance ratio: Y(1) = y0 + 0.35 + eps_big where Var(Y(1)) ~ 4 * Var(Y(0))
        eps_v = rng.normal(0.0, np.sqrt(3.0) * float(np.std(y0)), size=n)
        eps_v -= float(np.mean(eps_v))
        tau_var4x = tau_true + eps_v

        # Opposite-slope HTE: Y(1) = -0.5 * y0 + 0.35 -> tau_i = 0.35 - 1.5 * y0 (flips covariate correlation!)
        g_opp = -1.5 * (y0 - float(np.mean(y0)))
        tau_opp = tau_true + g_opp

        hte_regimes = [
            ("nonlinear_hte", tau_nl),
            ("var_4x_hte", tau_var4x),
            ("opposite_slope_hte", tau_opp),
        ]

        p_rnd, _ = draw_random_pool(n, M, seed + 1)
        pr_hyb = randomization_pool(Z, n_splits=M, mode="hybrid", n_draws=8, polish=True, seed=seed + 2)
        pr_rbf = randomization_pool(Z, n_splits=M, mode="rbf", n_draws=8, polish=True, seed=seed + 3)
        pools = {"Random_50_50": p_rnd, "TW_Hyb": pr_hyb.pool, "TW_RBF": pr_rbf.pool}

        print(f"\n--- saas_b2b_nl (n={n}, M={M}, SATE={tau_true}) ---", flush=True)
        case_out = {"n": n, "regimes": {}}
        for hname, tau_vec in hte_regimes:
            assert abs(float(np.mean(tau_vec)) - tau_true) < 1e-12
            var_ratio = float(np.var(y0 + tau_vec) / np.var(y0))
            print(f"  [{hname} | Var(Y1)/Var(Y0)={var_ratio:.2f} | sd(tau_i)={np.std(tau_vec):.3f}]", flush=True)
            h_res = {}
            for mname, pool in pools.items():
                half = n / 2.0
                # Vectorized Neyman SE for every split in pool given a vector y_imp
                cov_ney = np.empty(M, dtype=bool)
                wid_ney = np.empty(M)
                cov_fri_raw = np.empty(M, dtype=bool)
                wid_fri_raw = np.empty(M)
                cov_fri_stud = np.empty(M, dtype=bool)
                wid_fri_stud = np.empty(M)
                cov_rdg_stud = np.empty(M, dtype=bool)
                wid_rdg_stud = np.empty(M)

                mt_all = pool > 0
                mc_all = pool < 0

                for m in range(M):
                    xm = pool[m]
                    mt = xm > 0
                    y_obs = y0 + tau_vec * mt.astype(np.float64)

                    # 1. Neyman CI
                    td = float((xm @ y_obs) / half)
                    se_n = _neyman_se(y_obs, xm)
                    cov_ney[m] = abs(td - tau_true) <= 1.96 * se_n
                    wid_ney[m] = 2.0 * 1.96 * se_n

                    # Sharp-null imputed vector under H0: tau = td
                    y_imp = y_obs - td * mt.astype(np.float64)
                    t_ref = (pool @ y_imp) / half

                    # 2. Unstudentized FRI-SE CI (uses empirical 95% quantile of |t_ref|)
                    q_raw = float(np.quantile(np.abs(t_ref), 0.95))
                    cov_fri_raw[m] = abs(td - tau_true) <= q_raw
                    wid_fri_raw[m] = 2.0 * q_raw

                    # 3. Studentized FRI CI (Wu & Ding 2021): t_ref / se_ney_ref
                    # Compute se_ney_ref vectorized across all M splits
                    yt_mat = np.where(mt_all, y_imp[None, :], 0.0)
                    yc_mat = np.where(mc_all, y_imp[None, :], 0.0)
                    mt_mean = yt_mat.sum(axis=1) / half
                    mc_mean = yc_mat.sum(axis=1) / half
                    vt = np.sum(np.where(mt_all, (y_imp[None, :] - mt_mean[:, None]) ** 2, 0.0), axis=1) / (half - 1.0)
                    vc = np.sum(np.where(mc_all, (y_imp[None, :] - mc_mean[:, None]) ** 2, 0.0), axis=1) / (half - 1.0)
                    se_ref = np.sqrt(np.maximum((vt + vc) / half, 1e-12))
                    q_stud = float(np.quantile(np.abs(t_ref / se_ref), 0.95))
                    cov_fri_stud[m] = abs(td - tau_true) <= q_stud * se_n
                    wid_fri_stud[m] = 2.0 * q_stud * se_n

                    # 4. Ridge-CUPED Studentized FRI CI (fit beta once on observed arms, evaluate studentized DIM on residuals)
                    tr, se_r = _ridge_cuped_est_and_se(y_obs, xm, Z, ridge_lam=5.0)
                    # Residualized y_imp using observed arm-centered ridge beta
                    Zt, Zc = Z[mt], Z[~mt]
                    Z_pool = np.vstack([Zt - Zt.mean(0), Zc - Zc.mean(0)])
                    y_pool = np.concatenate([y_obs[mt] - y_obs[mt].mean(), y_obs[~mt] - y_obs[~mt].mean()])
                    beta_obs = np.linalg.solve(Z_pool.T @ Z_pool + 5.0 * np.eye(Z.shape[1]), Z_pool.T @ y_pool)
                    y_res_imp = (y_obs - Z @ beta_obs) - tr * mt.astype(np.float64)
                    tr_ref = (pool @ y_res_imp) / half
                    rt_mean = np.sum(np.where(mt_all, y_res_imp[None, :], 0.0), axis=1) / half
                    rc_mean = np.sum(np.where(mc_all, y_res_imp[None, :], 0.0), axis=1) / half
                    vrt = np.sum(np.where(mt_all, (y_res_imp[None, :] - rt_mean[:, None]) ** 2, 0.0), axis=1) / (half - 1.0)
                    vrc = np.sum(np.where(mc_all, (y_res_imp[None, :] - rc_mean[:, None]) ** 2, 0.0), axis=1) / (half - 1.0)
                    se_r_ref = np.sqrt(np.maximum((vrt + vrc) / half, 1e-12))
                    q_rstud = float(np.quantile(np.abs(tr_ref / se_r_ref), 0.95))
                    cov_rdg_stud[m] = abs(tr - tau_true) <= q_rstud * se_r
                    wid_rdg_stud[m] = 2.0 * q_rstud * se_r

                rec = {
                    "ney_cov": round(float(np.mean(cov_ney)), 3),
                    "ney_wid": round(float(np.mean(wid_ney)), 3),
                    "fri_raw_cov": round(float(np.mean(cov_fri_raw)), 3),
                    "fri_raw_wid": round(float(np.mean(wid_fri_raw)), 3),
                    "fri_stud_cov": round(float(np.mean(cov_fri_stud)), 3),
                    "fri_stud_wid": round(float(np.mean(wid_fri_stud)), 3),
                    "rdg_stud_cov": round(float(np.mean(cov_rdg_stud)), 3),
                    "rdg_stud_wid": round(float(np.mean(wid_rdg_stud)), 3),
                }
                h_res[mname] = rec
                print(
                    f"    {mname:<12} Ney={rec['ney_cov']:.3f}({rec['ney_wid']:.3f}) | "
                    f"FRI_raw={rec['fri_raw_cov']:.3f}({rec['fri_raw_wid']:.3f}) | "
                    f"FRI_stud={rec['fri_stud_cov']:.3f}({rec['fri_stud_wid']:.3f}) | "
                    f"Rdg_stud={rec['rdg_stud_cov']:.3f}({rec['rdg_stud_wid']:.3f})",
                    flush=True,
                )
            case_out["regimes"][hname] = {"var_ratio": round(var_ratio, 2), "methods": h_res}
        out.append(case_out)
    return out


def main() -> None:
    t0 = time.perf_counter()
    a1 = run_ablation1_kernel_gsw()
    a2 = run_ablation2_sdp_vs_1swap()
    a3 = run_ablation3_exact_blossom()
    a4 = run_ablation4_adversarial_hte_ci()
    total_s = round(time.perf_counter() - t0, 2)

    payload = {
        "total_runtime_s": total_s,
        "ablation1_kernel_gsw": a1,
        "ablation2_sdp_vs_1swap": a2,
        "ablation3_exact_blossom": a3,
        "ablation4_adversarial_hte_ci": a4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted all 4 referee ablations in {total_s:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

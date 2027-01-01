#!/usr/bin/env python3
"""
v0.3.0 Benchmark: Unequal Allocation (`treat_frac`) & Spectral Robustness (`robustness`)
========================================================================================
  Pillar A — Unequal Allocation (`20/80` and `10/90` holdouts):
    Compares `Random`, `Rerand_1000`, `TW_Hyb`, and `TW_RBF` (symmetric K-block partition)
    on `saas_b2b_p8 (n=100)`, `eval_clinical_p20 (n=100)`, and real `diabetes (n=440)`
    for inclusion probability uniformity (`p_inc`), `D_M`, `MMD^2`, strong-HTE ATE bias
    & RMSE (DIM + Ridge-CUPED), FRI Type-I error, and studentized 95% CI coverage/width.

  Pillar B — Spectral Robustness Pareto Frontier vs Gram-Schmidt Walk (`GSW`):
    Evaluates out-of-sample worst-case adversarial variance (`v_max` of `Cov_train` scored
    on fresh `Cov_test`, `M_train=500, M_test=500`), pure-noise orthogonal outcome variance
    (`200` random `Y ⊥ X` vectors), `MMD^2`, and nonlinear ATE RMSE across
    `robustness in {0.0, 0.2, 0.4, 0.6, 1.0}` vs `GSW(phi=0.1)` and `GSW(phi=0.5)`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_gsw_and_cuped import (  # noqa: E402
    build_gsw_design_matrix,
    build_outcomes,
    draw_gsw_assignment,
    estimate_ate_all,
    gen_eval_clinical_p20,
    gen_saas_b2b_p8,
)
from tw_balance import fisher_ci, fisher_test, randomization_pool  # noqa: E402
from tw_balance.core import _build_kernel_bundle, _standardize  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "results_unequal_and_robustness.json"


def _draw_random_unequal(n: int, n_t: int, M: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([1.0] * n_t + [-1.0] * (n - n_t), dtype=np.float64)
    return np.array([rng.permutation(base) for _ in range(M)], dtype=np.float64)


def _draw_rerand_unequal(Zw: np.ndarray, n_t: int, M: int, K: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = Zw.shape[0]
    n_c = n - n_t
    pool = np.empty((M, n), dtype=np.float64)
    for m in range(M):
        sc = rng.random((n, K))
        rk = np.argpartition(sc, n_t, axis=0)
        Wmat = np.full((n, K), -1.0 / n_c, dtype=np.float64)
        Wmat[rk[:n_t, :], np.arange(K)[None, :]] = 1.0 / n_t
        S = Zw.T @ Wmat
        best = int(np.argmin(np.sum(S * S, axis=0)))
        pool[m] = np.where(Wmat[:, best] > 0, 1.0, -1.0)
    return pool


def run_pillar_a_unequal() -> list[dict]:
    print("\n=== PILLAR A: UNEQUAL ALLOCATION (20/80 & 10/90 HOLDOUTS, M=200) ===", flush=True)
    M = 200
    tau_true = 0.35

    Z_b100 = gen_saas_b2b_p8(100, 101)
    y_b100 = build_outcomes(Z_b100, 151)["nonlinear"]
    Z_c100 = gen_eval_clinical_p20(100, 202)
    y_c100 = build_outcomes(Z_c100, 252)["nonlinear"]
    diab = load_diabetes()
    Z_diab = _standardize(np.asarray(diab.data[:440], dtype=np.float64))
    y_diab = (diab.target[:440] - float(np.mean(diab.target[:440]))) / float(np.std(diab.target[:440]))

    configs = [
        ("saas_b2b_n100", Z_b100, y_b100, 0.2, 6101),
        ("saas_b2b_n100", Z_b100, y_b100, 0.1, 6151),
        ("eval_clin_n100", Z_c100, y_c100, 0.2, 6202),
        ("diabetes_n440", Z_diab, y_diab, 0.2, 6303),
    ]

    results = []
    for name, Z, y0, tf, seed in configs:
        n, p = Z.shape
        n_t = int(round(tf * n))
        n_c = n - n_t
        bundle = _build_kernel_bundle(Z)
        tau_hte = tau_true + 0.50 * (Z[:, 0] - float(np.mean(Z[:, 0])))
        assert abs(float(np.mean(tau_hte)) - tau_true) < 1e-12

        t0 = time.perf_counter()
        p_rnd = _draw_random_unequal(n, n_t, M, seed + 1)
        ms_rnd = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        p_rer = _draw_rerand_unequal(bundle["Zw"], n_t, M, 1000, seed + 2)
        ms_rer = (time.perf_counter() - t0) * 1000.0

        pr_hyb = randomization_pool(Z, n_splits=M, treat_frac=tf, mode="hybrid", seed=seed + 3)
        pr_rbf = randomization_pool(Z, n_splits=M, treat_frac=tf, mode="rbf", seed=seed + 4)

        pools = {
            "Random": (p_rnd, ms_rnd),
            "Rerand_1000": (p_rer, ms_rer),
            "TW_Hyb": (pr_hyb.pool, pr_hyb.ms),
            "TW_RBF": (pr_rbf.pool, pr_rbf.ms),
        }

        print(f"\n--- {name} (n={n}, p={p}, treat_frac={tf:.1f} -> {n_t}/{n_c}) ---", flush=True)
        m_out = {}
        for mname, (pool, ms_tot) in pools.items():
            p_inc = np.mean(pool > 0, axis=0)
            dms, mmd2s = [], []
            errs_dim, errs_rdg = [], []
            t1_rej = 0
            cov_ney, wid_ney = [], []
            cov_stud, wid_stud = [], []
            for m in range(M):
                xm = pool[m]
                mt = xm > 0
                w_vec = np.where(mt, 1.0 / n_t, -1.0 / n_c)
                diff = Z[mt].mean(0) - Z[~mt].mean(0)
                dms.append(float(np.sqrt(max(0.0, float(diff @ (bundle["inv_cov"] @ diff))))))
                mmd2s.append(max(0.0, float(w_vec @ (bundle["K_rbf"] @ w_vec))))

                ref = np.delete(pool, m, axis=0)
                # Sharp null Type-I
                if fisher_test(y0, xm, ref, studentize=True).p_value <= 0.05:
                    t1_rej += 1

                # HTE point estimates & 95% CIs
                y_obs = y0 + tau_hte * mt.astype(np.float64)
                td, _, tr = estimate_ate_all(y_obs, xm, Z, ridge_lam=5.0)
                errs_dim.append(td - tau_true)
                errs_rdg.append(tr - tau_true)
                ci_n = fisher_ci(y_obs, xm, ref, method="neyman")
                ci_s = fisher_ci(y_obs, xm, ref, method="studentized")
                cov_ney.append(ci_n.ci_low <= tau_true <= ci_n.ci_high)
                wid_ney.append(ci_n.width)
                cov_stud.append(ci_s.ci_low <= tau_true <= ci_s.ci_high)
                wid_stud.append(ci_s.width)

            rec = {
                "p_inc_min": round(float(p_inc.min()), 3),
                "p_inc_max": round(float(p_inc.max()), 3),
                "mean_d_mahal": round(float(np.mean(dms)), 4),
                "mean_mmd2": round(float(np.mean(mmd2s)), 6),
                "hte_bias_dim": round(float(np.mean(errs_dim)), 4),
                "rmse_dim": round(float(np.sqrt(np.mean(np.square(errs_dim)))), 4),
                "rmse_ridge": round(float(np.sqrt(np.mean(np.square(errs_rdg)))), 4),
                "fri_type1": round(t1_rej / float(M), 3),
                "ney_cov": round(float(np.mean(cov_ney)), 3),
                "ney_wid": round(float(np.mean(wid_ney)), 3),
                "stud_cov": round(float(np.mean(cov_stud)), 3),
                "stud_wid": round(float(np.mean(wid_stud)), 3),
                "pool_ms": round(ms_tot, 1),
            }
            m_out[mname] = rec
            print(
                f"  {mname:<11} p_inc=[{rec['p_inc_min']:.2f},{rec['p_inc_max']:.2f}] D_M={rec['mean_d_mahal']:.3f} "
                f"MMD2={rec['mean_mmd2']*1e3:5.2f}e-3 | bias={rec['hte_bias_dim']:+.4f} RMSE(DIM/Rdg)={rec['rmse_dim']:.4f}/{rec['rmse_ridge']:.4f} | "
                f"T1={rec['fri_type1']:.3f} Stud95={rec['stud_cov']:.3f}({rec['stud_wid']:.3f} vs Ney {rec['ney_wid']:.3f})",
                flush=True,
            )
        results.append({"dataset": name, "n": n, "p": p, "treat_frac": tf, "methods": m_out})
    return results


def run_pillar_b_robustness() -> list[dict]:
    print("\n=== PILLAR B: SPECTRAL ROBUSTNESS PARETO FRONTIER VS GSW (M_tr=500, M_te=500) ===", flush=True)
    M_half = 500
    M = 2 * M_half
    out = []

    for cname, Z, seed in [
        ("saas_b2b_p8_n80", gen_saas_b2b_p8(80, 101), 7101),
        ("eval_clin_p20_n80", gen_eval_clinical_p20(80, 202), 7202),
    ]:
        n, p = Z.shape
        y_nl = build_outcomes(Z, seed + 50)["nonlinear"]
        bundle = _build_kernel_bundle(Z)
        K_rbf = bundle["K_rbf"]
        rng = np.random.default_rng(seed)

        # 200 pure-noise unit vectors strictly orthogonal to [1, Z]
        Q_orth, _ = np.linalg.qr(np.column_stack([np.ones(n), Z]))
        Y_noise = rng.standard_normal((n, 200))
        Y_noise = Y_noise - Q_orth @ (Q_orth.T @ Y_noise)
        Y_noise /= np.linalg.norm(Y_noise, axis=0, keepdims=True)

        base = np.array([1.0] * (n // 2) + [-1.0] * (n // 2), dtype=np.float64)
        X_gsw = build_gsw_design_matrix(Z)

        pools: dict[str, np.ndarray] = {
            "Random_50_50": np.array([rng.permutation(base) for _ in range(M)]),
            "GSW_phi05": np.array([draw_gsw_assignment(X_gsw, 0.5, np.random.default_rng(seed * 10 + m)) for m in range(M)]),
            "GSW_phi01": np.array([draw_gsw_assignment(X_gsw, 0.1, np.random.default_rng(seed * 20 + m)) for m in range(M)]),
        }
        for rob in [0.0, 0.2, 0.4, 0.6, 1.0]:
            pr_sw = randomization_pool(Z, n_splits=M, mode="rbf", solver="swap", robustness=rob, seed=seed + int(rob * 100))
            pools[f"TW_swap_r{rob:.1f}"] = pr_sw.pool
        for rob in [0.0, 0.4]:
            pr_sd = randomization_pool(Z, n_splits=M, mode="rbf", solver="sdp", robustness=rob, seed=seed + 500 + int(rob * 100))
            pools[f"TW_sdp_r{rob:.1f}"] = pr_sd.pool

        print(f"\n--- {cname} (n={n}, p={p}, M_tr=500, M_te=500) ---", flush=True)
        m_res = {}
        for mname, P in pools.items():
            P_tr, P_te = P[:M_half], P[M_half:]
            C_tr = (P_tr.T @ P_tr) / float(M_half)
            C_te = (P_te.T @ P_te) / float(M_half)
            evals, evecs = np.linalg.eigh(C_tr)
            in_lmax = float(evals[-1])
            oos_lmax = float(evecs[:, -1] @ (C_te @ evecs[:, -1]))
            noise_vars = np.mean((P_te @ Y_noise) ** 2, axis=0)
            mean_nv = float(np.mean(noise_vars))
            p95_nv = float(np.quantile(noise_vars, 0.95))

            # Arm-normalized MMD^2 & nonlinear ATE RMSE on test half
            mt = P_te > 0
            nt = np.sum(mt, axis=1, keepdims=True).astype(np.float64)
            nc = np.sum(~mt, axis=1, keepdims=True).astype(np.float64)
            Wn = np.where(mt, 1.0 / nt, -1.0 / nc)
            mmd2 = float(np.mean(np.maximum(0.0, np.sum(Wn * (Wn @ K_rbf), axis=1))))
            rmse_dim = float(np.sqrt(np.mean((Wn @ y_nl) ** 2)))
            errs_rdg = [estimate_ate_all(y_nl, P_te[i], Z, ridge_lam=5.0)[2] for i in range(M_half)]
            rmse_rdg = float(np.sqrt(np.mean(np.square(errs_rdg))))

            rec = {
                "in_sample_lmax": round(in_lmax, 3),
                "oos_worst_var": round(oos_lmax, 3),
                "orth_noise_mean_var": round(mean_nv, 3),
                "orth_noise_p95_var": round(p95_nv, 3),
                "mean_mmd2": round(mmd2, 6),
                "rmse_nl_dim": round(rmse_dim, 4),
                "rmse_nl_ridge": round(rmse_rdg, 4),
            }
            m_res[mname] = rec
            print(
                f"  {mname:<13} in_lmax={rec['in_sample_lmax']:5.2f} OOS_worst={rec['oos_worst_var']:5.2f} | "
                f"noise(m/p95)={rec['orth_noise_mean_var']:.3f}/{rec['orth_noise_p95_var']:.3f} | "
                f"MMD2={rec['mean_mmd2']*1e3:5.2f}e-3 | nl_RMSE(DIM/Rdg)={rec['rmse_nl_dim']:.4f}/{rec['rmse_nl_ridge']:.4f}",
                flush=True,
            )
        out.append({"case": cname, "n": n, "p": p, "methods": m_res})
    return out


def main() -> None:
    t0 = time.perf_counter()
    pa = run_pillar_a_unequal()
    pb = run_pillar_b_robustness()
    total_s = round(time.perf_counter() - t0, 2)
    payload = {
        "total_runtime_s": total_s,
        "pillar_a_unequal_allocation": pa,
        "pillar_b_spectral_robustness": pb,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted v0.3.0 unequal + spectral robustness suite in {total_s:.2f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

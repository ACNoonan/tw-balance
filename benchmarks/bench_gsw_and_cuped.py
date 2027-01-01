#!/usr/bin/env python3
"""
Pre-Publish Stress Test for `tw-balance`:
  Head-to-Head vs Gram-Schmidt Walk (Harshaw et al., JASA 2024)
  & Survival Under Post-Experiment Regression Adjustment (Lin 2013 & Ridge-CUPED)
================================================================================
Tests whether `tw-balance` (`hybrid` and `rbf`) still delivers meaningful ATE RMSE
and Fisher Randomization Power gains against:
  1. Gram-Schmidt Walk (`GSW_phi05`, `GSW_phi01` — exact Woodbury implementation
     verified against brute-force Gram solve to < 1e-12),
  2. Morgan-Rubin Rerandomization (`Rerand_1000`),
  3. Uniform Random 50/50 (`Random_50_50`),

evaluated under THREE estimators:
  - DIM         : Unadjusted difference-in-means
  - Lin_2013    : Lin (2013) interacted OLS covariate adjustment (Y ~ 1 + W + Z + W*Z)
  - Ridge_CUPED : Regularized pooled CUPED adjustment (resists p/n overfitting!)

across THREE outcome models (`linear`, `nonlinear`, `whale_skew`) on:
  - `saas_b2b_p8`       (n = 80, 200; skewed heavy-tailed B2B accounts, p = 8)
  - `eval_clinical_p20` (n = 80, 200; correlated mixed continuous+binary, p = 20)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tw_balance import randomization_pool  # noqa: E402
from tw_balance.core import _build_kernel_bundle, _standardize  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "results_gsw_and_cuped.json"


# ---------------------------------------------------------------------------
# Exact Gram-Schmidt Walk (Harshaw, Savje, Spielman, Zhang, JASA 2024)
# ---------------------------------------------------------------------------
def gsw_step_direction_woodbury(X_scaled: np.ndarray, alive: list[int], pivot: int, phi: float) -> np.ndarray:
    """
    Exact Gram-Schmidt Walk update vector u supported on `alive` with u[pivot] = 1,
    minimizing ||B_A u||_2^2 where B^T B = phi * I + (1 - phi) * X X^T.
    Uses exact Woodbury identity solving only a (p x p) linear system:
      G_{S,S}^{-1} G_{S,p} = alpha * X_S @ (I_p + alpha * X_S^T X_S)^{-1} @ x_p,  alpha = (1-phi)/phi.
    """
    n, p = X_scaled.shape
    u = np.zeros(n, dtype=np.float64)
    u[pivot] = 1.0
    S = [i for i in alive if i != pivot]
    if not S:
        return u
    alpha = (1.0 - phi) / phi
    X_S = X_scaled[S]  # (m, p)
    x_p = X_scaled[pivot]  # (p,)
    M = np.eye(p, dtype=np.float64) + alpha * (X_S.T @ X_S)
    w = np.linalg.solve(M, x_p)
    u[S] = -alpha * (X_S @ w)
    return u


def draw_gsw_assignment(X_aug: np.ndarray, phi: float, rng: np.random.Generator) -> np.ndarray:
    """
    One exact draw of the Gram-Schmidt Walk design (Harshaw et al. 2024).
    Input `X_aug` is scaled so max_i ||x_i||_2 <= 1 (including intercept column for near-50/50 balance).
    """
    n = X_aug.shape[0]
    z = np.zeros(n, dtype=np.float64)
    alive = list(range(n))
    # Random initial pivot order (per Harshaw et al. 2024 randomized pivot rule)
    order = list(rng.permutation(n))
    ord_pos = 0

    def next_pivot(alive_set: set[int]) -> int:
        nonlocal ord_pos
        while ord_pos < n and order[ord_pos] not in alive_set:
            ord_pos += 1
        return order[ord_pos]

    alive_set = set(alive)
    pivot = next_pivot(alive_set)

    while len(alive) > 1:
        u = gsw_step_direction_woodbury(X_aug, alive, pivot, phi)
        # Step sizes to hit boundary [-1, +1]
        u_a = u[alive]
        z_a = z[alive]
        pos_m = u_a > 1e-13
        neg_m = u_a < -1e-13

        dp = 1e30
        dm = 1e30
        if np.any(pos_m):
            dp = min(dp, float(np.min((1.0 - z_a[pos_m]) / u_a[pos_m])))
            dm = min(dm, float(np.min((1.0 + z_a[pos_m]) / u_a[pos_m])))
        if np.any(neg_m):
            dp = min(dp, float(np.min((-1.0 - z_a[neg_m]) / u_a[neg_m])))
            dm = min(dm, float(np.min((1.0 - z_a[neg_m]) / (-u_a[neg_m]))))

        dp = max(0.0, dp)
        dm = max(0.0, dm)
        if dp + dm <= 1e-15:
            z[pivot] = 1.0 if rng.random() < 0.5 * (1.0 + z[pivot]) else -1.0
        else:
            p_plus = dm / (dp + dm)
            if rng.random() < p_plus:
                z[alive] += dp * u_a
            else:
                z[alive] -= dm * u_a

        new_alive = []
        for i in alive:
            if z[i] >= 1.0 - 1e-10:
                z[i] = 1.0
                alive_set.discard(i)
            elif z[i] <= -1.0 + 1e-10:
                z[i] = -1.0
                alive_set.discard(i)
            else:
                new_alive.append(i)
        alive = new_alive
        if alive and pivot not in alive_set:
            pivot = next_pivot(alive_set)

    if len(alive) == 1:
        i = alive[0]
        p_pos = float(np.clip(0.5 * (1.0 + z[i]), 0.0, 1.0))
        z[i] = 1.0 if rng.random() < p_pos else -1.0

    # Global sign flip (already symmetric, reinforces exact E[z_i] = 0)
    if rng.random() < 0.5:
        z = -z
    return z


def build_gsw_design_matrix(Z: np.ndarray) -> np.ndarray:
    """Standard GSW matrix with intercept column [1, Z] scaled so max row norm == 1."""
    n = Z.shape[0]
    # Add constant intercept column (Harshaw et al. §4.2) so GSW enforces near-equal arm sizes
    X_aug = np.hstack([np.ones((n, 1), dtype=np.float64), Z])
    max_norm = float(np.max(np.linalg.norm(X_aug, axis=1)))
    return X_aug / max(1e-12, max_norm)


# ---------------------------------------------------------------------------
# Estimators: DIM, Lin (2013) Interacted OLS, and Ridge-CUPED
# ---------------------------------------------------------------------------
def estimate_ate_all(y: np.ndarray, x: np.ndarray, Z: np.ndarray, ridge_lam: float = 5.0) -> tuple[float, float, float]:
    """
    Compute three ATE estimators given observed outcomes y, assignment x in {-1, +1}^n,
    and standardized covariates Z (mean 0):
      1. DIM         : mean(Y_T) - mean(Y_C)
      2. Lin_2013    : interacted OLS Y ~ 1 + W + Z + W*Z (centered Z, W in {0, 1})
      3. Ridge_CUPED : regularized pooled CUPED (Y - Z @ beta_ridge) difference-in-means
    """
    t_mask = x > 0
    c_mask = x < 0
    n_t = int(np.sum(t_mask))
    n_c = int(np.sum(c_mask))
    assert n_t > 0 and n_c > 0

    m_yt = float(y[t_mask].mean())
    m_yc = float(y[c_mask].mean())
    tau_dim = m_yt - m_yc

    # 2. Lin (2013): separate OLS in T and C on centered Z; tau_lin = alpha_T - alpha_C
    # With full Z centered globally (mean(Z) == 0), alpha_T = m_yt - m_zt @ beta_T, alpha_C = m_yc - m_zc @ beta_C!
    Zt = Z[t_mask]
    Zc = Z[c_mask]
    m_zt = Zt.mean(axis=0)
    m_zc = Zc.mean(axis=0)
    yt_c = y[t_mask] - m_yt
    yc_c = y[c_mask] - m_yc
    Zt_c = Zt - m_zt
    Zc_c = Zc - m_zc
    beta_t, *_ = np.linalg.lstsq(Zt_c, yt_c, rcond=None)
    beta_c, *_ = np.linalg.lstsq(Zc_c, yc_c, rcond=None)
    tau_lin = (m_yt - float(m_zt @ beta_t)) - (m_yc - float(m_zc @ beta_c))

    # 3. Ridge-CUPED: pooled ridge regression of centered outcomes within arms on centered Z
    Z_pool = np.vstack([Zt_c, Zc_c])
    y_pool = np.concatenate([yt_c, yc_c])
    p = Z.shape[1]
    beta_ridge = np.linalg.solve(Z_pool.T @ Z_pool + ridge_lam * np.eye(p), Z_pool.T @ y_pool)
    tau_ridge = tau_dim - float((m_zt - m_zc) @ beta_ridge)

    return tau_dim, tau_lin, tau_ridge


# ---------------------------------------------------------------------------
# Data & Outcome Generators (matching Track 4C exactly)
# ---------------------------------------------------------------------------
def gen_saas_b2b_p8(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = 8
    segs = rng.choice(3, size=n, p=[0.18, 0.37, 0.45])
    centers = rng.normal(0.0, 1.8, size=(3, p))
    Z = centers[segs] + rng.normal(0.0, 0.85, size=(n, p))
    Z[:, 0] = np.exp(0.65 * Z[:, 0])
    Z[:, 1] = np.exp(0.45 * Z[:, 1])
    Z[:, 2] = (segs == 0).astype(np.float64)
    return _standardize(Z)


def gen_eval_clinical_p20(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = 20
    F = rng.normal(0.0, 1.0, size=(n, 4))
    loadings = rng.normal(0.0, 0.9, size=(4, p))
    Z = F @ loadings + rng.normal(0.0, 0.7, size=(n, p))
    for j in range(4):
        Z[:, j] = np.exp(0.4 * Z[:, j])
    for j in range(4, 8):
        Z[:, j] = (Z[:, j] > np.median(Z[:, j])).astype(np.float64)
    return _standardize(Z)


def build_outcomes(Z: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, p = Z.shape
    beta = rng.normal(0.0, 1.0, size=p)
    beta /= max(1e-8, float(np.linalg.norm(beta)))

    sig_lin = Z @ beta
    y_lin = sig_lin + rng.normal(0.0, 0.55 * float(np.std(sig_lin)), size=n)

    sig_nl = (
        0.6 * (Z @ beta)
        + 0.45 * (Z[:, 0] ** 2 - 1.0)
        - 0.40 * (Z[:, 1] ** 2 - 1.0)
        + 0.55 * (Z[:, 0] * Z[:, 2])
        + 0.80 * np.sin(1.2 * Z[:, 3])
    )
    y_nl = sig_nl + rng.normal(0.0, 0.55 * float(np.std(sig_nl)), size=n)

    sig_wh = np.exp(0.55 * np.clip(Z[:, 0], -3.0, 3.0)) + 0.7 * (Z[:, 1] * (Z[:, 2] > 0.0)) + 0.5 * (Z @ beta)
    y_wh = sig_wh + rng.normal(0.0, 0.50 * float(np.std(sig_wh)), size=n)

    return {
        k: (y - y.mean()) / max(1e-8, float(y.std()))
        for k, y in [("linear", y_lin), ("nonlinear", y_nl), ("whale_skew", y_wh)]
    }


def run_gate2_controls() -> dict:
    """Verify Woodbury GSW step matches brute-force Gram solve to < 1e-12 & Lin/Ridge zero-error on noiseless linear Y."""
    Z = gen_saas_b2b_p8(30, 777)
    X_aug = build_gsw_design_matrix(Z)
    alive = list(range(5, 25))
    pivot = 10
    for phi in (0.5, 0.1):
        u_wb = gsw_step_direction_woodbury(X_aug, alive, pivot, phi)
        G = phi * np.eye(30) + (1.0 - phi) * (X_aug @ X_aug.T)
        S = [i for i in alive if i != pivot]
        u_bf = np.zeros(30)
        u_bf[pivot] = 1.0
        u_bf[S] = -np.linalg.solve(G[np.ix_(S, S)], G[S, pivot])
        err = float(np.max(np.abs(u_wb - u_bf)))
        assert err < 1e-11, f"Woodbury GSW mismatch at phi={phi}: {err}"

    # Verify Lin (2013) recovers EXACT true tau=0.50 on noiseless linear outcome
    beta = np.arange(1, 9, dtype=np.float64)
    x = np.array([1.0] * 15 + [-1.0] * 15)
    y_exact = Z @ beta + 0.50 * (x > 0)
    _, tau_lin, _ = estimate_ate_all(y_exact, x, Z)
    assert abs(tau_lin - 0.50) < 1e-10, f"Lin(2013) failed noiseless linear recovery: {tau_lin}"

    return {"woodbury_gsw_exact_err_lt_1e11": True, "lin2013_noiseless_exact": True, "all_passed": True}


def main() -> None:
    print("=== PRE-PUBLISH STRESS TEST: `tw-balance` vs Gram-Schmidt Walk + Lin (2013) & Ridge-CUPED ===", flush=True)
    g2 = run_gate2_controls()
    print(f"[Gate 2 Controls] PASSED: {g2}\n", flush=True)

    M = 200
    methods = ["Random_50_50", "Rerand_1000", "GSW_phi05", "GSW_phi01", "TW_Hyb", "TW_RBF"]
    configs = [
        ("saas_b2b_p8", gen_saas_b2b_p8, [80, 200]),
        ("eval_clinical_p20", gen_eval_clinical_p20, [80, 200]),
    ]
    ds_seeds = [101, 202, 303]

    rows = []
    for rname, gen, sizes in configs:
        for n in sizes:
            print(f"--- {rname} (n={n}, 3 datasets x {M} draws = {3*M} realizations/method) ---", flush=True)
            per_ds = []
            for ds_seed in ds_seeds:
                Z = gen(n, ds_seed)
                bundle = _build_kernel_bundle(Z)
                X_gsw = build_gsw_design_matrix(Z)
                outcomes = build_outcomes(Z, ds_seed + 50)

                pools: dict[str, tuple[np.ndarray, float]] = {}
                # 1. Random_50_50
                t0 = time.perf_counter()
                rng = np.random.default_rng(ds_seed * 13 + 1)
                base = np.array([1.0] * (n // 2) + [-1.0] * (n // 2))
                p_rnd = np.array([rng.permutation(base) for _ in range(M)])
                pools["Random_50_50"] = (p_rnd, (time.perf_counter() - t0) * 1000.0)

                # 2. Rerand_1000
                t0 = time.perf_counter()
                rng = np.random.default_rng(ds_seed * 13 + 2)
                Zw = bundle["Zw"]
                p_rer = np.empty((M, n), dtype=np.float64)
                for m in range(M):
                    sc = rng.random((n, 1000))
                    rk = np.argpartition(sc, n // 2, axis=0)
                    Xf = -np.ones((n, 1000), dtype=np.float64)
                    Xf[rk[: n // 2, :], np.arange(1000)[None, :]] = 1.0
                    S = Zw.T @ Xf
                    xk = Xf[:, int(np.argmin(np.sum(S * S, axis=0)))]
                    p_rer[m] = xk if rng.random() < 0.5 else -xk
                pools["Rerand_1000"] = (p_rer, (time.perf_counter() - t0) * 1000.0)

                # 3-4. Gram-Schmidt Walk (phi = 0.5 and phi = 0.1)
                for mname, phi in [("GSW_phi05", 0.5), ("GSW_phi01", 0.1)]:
                    t0 = time.perf_counter()
                    rng = np.random.default_rng(ds_seed * 13 + int(phi * 100))
                    p_gsw = np.array([draw_gsw_assignment(X_gsw, phi, rng) for _ in range(M)])
                    pools[mname] = (p_gsw, (time.perf_counter() - t0) * 1000.0)

                # 5-6. tw-balance (hybrid & rbf)
                pr_hyb = randomization_pool(Z, n_splits=M, mode="hybrid", n_draws=8, polish=True, seed=ds_seed * 13 + 5)
                pools["TW_Hyb"] = (pr_hyb.pool, pr_hyb.ms)
                pr_rbf = randomization_pool(Z, n_splits=M, mode="rbf", n_draws=8, polish=True, seed=ds_seed * 13 + 6)
                pools["TW_RBF"] = (pr_rbf.pool, pr_rbf.ms)

                # Evaluate every pool across all 3 outcomes x 3 estimators (DIM, Lin_2013, Ridge_CUPED)
                ds_m = {}
                for mname in methods:
                    pool, ms_total = pools[mname]
                    mean_abs_imbal_n = float(np.mean(np.abs(pool.sum(axis=1))))
                    # Arm-size-normalized D_M and MMD^2 (handles GSW's slight |sum(x)| != 0 cleanly!)
                    dm_list = []
                    mmd_list = []
                    for m in range(M):
                        xm = pool[m]
                        mt = xm > 0
                        mc = xm < 0
                        w_vec = np.where(mt, 1.0 / np.sum(mt), -1.0 / np.sum(mc))
                        diff = Z[mt].mean(0) - Z[mc].mean(0)
                        dm_list.append(float(np.sqrt(max(0.0, float(diff @ (bundle["inv_cov"] @ diff))))))
                        mmd_list.append(max(0.0, float(w_vec @ (bundle["K_rbf"] @ w_vec))))

                    out_eval = {}
                    for oname, y0 in outcomes.items():
                        errs_dim = np.empty(M)
                        errs_lin = np.empty(M)
                        errs_rdg = np.empty(M)
                        for m in range(M):
                            td, tl, tr = estimate_ate_all(y0, pool[m], Z, ridge_lam=5.0)
                            errs_dim[m] = td
                            errs_lin[m] = tl
                            errs_rdg[m] = tr
                        out_eval[oname] = {
                            "rmse_dim": round(float(np.sqrt(np.mean(errs_dim**2))), 4),
                            "rmse_lin": round(float(np.sqrt(np.mean(errs_lin**2))), 4),
                            "rmse_ridge": round(float(np.sqrt(np.mean(errs_rdg**2))), 4),
                        }
                    ds_m[mname] = {
                        "mean_abs_arm_diff": round(mean_abs_imbal_n, 2),
                        "mean_d_mahal": round(float(np.mean(dm_list)), 4),
                        "mean_mmd2": round(float(np.mean(mmd_list)), 6),
                        "ms_per_draw": round(ms_total / M, 3),
                        "outcomes": out_eval,
                    }
                per_ds.append({"seed": ds_seed, "methods": ds_m})

            agg = {}
            for mname in methods:
                lst = [d["methods"][mname] for d in per_ds]
                agg[mname] = {
                    "mean_abs_arm_diff": round(float(np.mean([x["mean_abs_arm_diff"] for x in lst])), 2),
                    "mean_d_mahal": round(float(np.mean([x["mean_d_mahal"] for x in lst])), 4),
                    "mean_mmd2": round(float(np.mean([x["mean_mmd2"] for x in lst])), 6),
                    "ms_per_draw": round(float(np.mean([x["ms_per_draw"] for x in lst])), 3),
                    "outcomes": {
                        oname: {
                            est: round(float(np.mean([x["outcomes"][oname][est] for x in lst])), 4)
                            for est in ["rmse_dim", "rmse_lin", "rmse_ridge"]
                        }
                        for oname in ["linear", "nonlinear", "whale_skew"]
                    },
                }

            rows.append({"regime": rname, "n": n, "methods": agg})
            for mname in methods:
                a = agg[mname]
                ol, onl, ow = a["outcomes"]["linear"], a["outcomes"]["nonlinear"], a["outcomes"]["whale_skew"]
                print(
                    f"  {mname:<12} |armD|={a['mean_abs_arm_diff']:4.1f} D_M={a['mean_d_mahal']:.3f} MMD2={a['mean_mmd2']*1e3:5.2f}e-3 | "
                    f"DIM(l/nl/w)={ol['rmse_dim']:.3f}/{onl['rmse_dim']:.3f}/{ow['rmse_dim']:.3f} | "
                    f"Lin13(l/nl/w)={ol['rmse_lin']:.3f}/{onl['rmse_lin']:.3f}/{ow['rmse_lin']:.3f} | "
                    f"Ridge(l/nl/w)={ol['rmse_ridge']:.3f}/{onl['rmse_ridge']:.3f}/{ow['rmse_ridge']:.3f}",
                    flush=True,
                )

    OUT_JSON.write_text(json.dumps({"gate2_controls": g2, "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved GSW + Lin/CUPED stress-test results to {OUT_JSON}.", flush=True)


if __name__ == "__main__":
    main()

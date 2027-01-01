"""Randomization pool generation, exact Fisher randomization tests, and randomization CIs."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .core import (
    _build_block_solver_state,
    _build_kernel_bundle,
    _draw_from_block,
    _draw_stratified_split,
    _pad_odd_weight_matrix,
    _parse_strata,
    _prepare_covariates,
    _select_weight_matrix,
    _solve_bisection_sdp_vectors,
)


@dataclass(frozen=True)
class PoolResult:
    """Pool of independent balanced assignments for Fisher randomization inference."""

    pool: np.ndarray  # shape (n_splits, n), entries in {-1.0, +1.0}
    unique_splits: int
    frac_locked_90: float
    mean_d_mahal: float
    mean_mmd2: float
    mode: str
    ms: float


@dataclass(frozen=True)
class FisherResult:
    """Result of an exact two-sided Fisher randomization test."""

    ate_estimate: float
    p_value: float
    rand_se: float
    n_ref_splits: int


@dataclass(frozen=True)
class FisherCIResult:
    """Confidence interval from Fisher randomization inference."""

    ate_estimate: float
    ci_low: float
    ci_high: float
    width: float
    alpha: float
    method: str
    se: float
    var_ratio: float


def _arm_weight_matrix(pool: np.ndarray) -> np.ndarray:
    """Matrix W (M, n) so (W @ y)[m] == mean(y_T) - mean(y_C) for even or odd n."""
    mt = pool > 0
    mc = pool < 0
    nt = np.sum(mt, axis=1, keepdims=True).astype(np.float64)
    nc = np.sum(mc, axis=1, keepdims=True).astype(np.float64)
    return np.where(mt, 1.0 / nt, -1.0 / nc)


def _neyman_se_single(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Return (se_neyman, var_ratio = max(v_T/v_C, v_C/v_T)) for one split."""
    mt = x > 0
    mc = x < 0
    nt = int(np.sum(mt))
    nc = int(np.sum(mc))
    vt = float(np.var(y[mt], ddof=1)) if nt > 1 else 0.0
    vc = float(np.var(y[mc], ddof=1)) if nc > 1 else 0.0
    se = float(np.sqrt(max(vt / nt + vc / nc, 1e-18)))
    v_min = max(min(vt, vc), 1e-12)
    v_max = max(vt, vc, 1e-12)
    return se, float(v_max / v_min)


def _neyman_se_batch(y: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Vectorized Welch/Neyman SE across every row of `pool` for a 1D outcome vector `y`."""
    mt = pool > 0
    mc = pool < 0
    nt = np.sum(mt, axis=1).astype(np.float64)
    nc = np.sum(mc, axis=1).astype(np.float64)
    mean_t = np.sum(np.where(mt, y[None, :], 0.0), axis=1) / nt
    mean_c = np.sum(np.where(mc, y[None, :], 0.0), axis=1) / nc
    vt = np.sum(np.where(mt, (y[None, :] - mean_t[:, None]) ** 2, 0.0), axis=1) / np.maximum(nt - 1.0, 1.0)
    vc = np.sum(np.where(mc, (y[None, :] - mean_c[:, None]) ** 2, 0.0), axis=1) / np.maximum(nc - 1.0, 1.0)
    return np.sqrt(np.maximum(vt / nt + vc / nc, 1e-18))


def _fit_ridge_cuped_beta(y: np.ndarray, x: np.ndarray, Z: np.ndarray, ridge_lam: float) -> np.ndarray:
    """Fit pooled within-arm ridge regression coefficients beta on standardized covariates Z."""
    mt = x > 0
    mc = x < 0
    Zt, Zc = Z[mt], Z[mc]
    yt, yc = y[mt], y[mc]
    Z_pool = np.vstack([Zt - Zt.mean(axis=0, keepdims=True), Zc - Zc.mean(axis=0, keepdims=True)])
    y_pool = np.concatenate([yt - float(yt.mean()), yc - float(yc.mean())])
    p = Z.shape[1]
    return np.linalg.solve(Z_pool.T @ Z_pool + ridge_lam * np.eye(p), Z_pool.T @ y_pool)


def _validate_inference_inputs(
    y: np.ndarray,
    split: np.ndarray,
    pool: np.ndarray | PoolResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yv = np.asarray(y, dtype=np.float64)
    xv = np.asarray(split, dtype=np.float64)
    ref = pool.pool if isinstance(pool, PoolResult) else np.asarray(pool, dtype=np.float64)

    n = yv.shape[0]
    if yv.ndim != 1 or xv.shape != (n,) or ref.ndim != 2 or ref.shape[1] != n:
        raise ValueError("Incompatible shapes for y, split, and pool")
    if not np.all(np.isfinite(yv)):
        raise ValueError("y contains NaN or infinite values")
    allowed = n % 2
    if abs(int(round(float(np.sum(xv))))) != allowed or not np.all((xv == 1.0) | (xv == -1.0)):
        raise ValueError(f"Realized split must be strictly balanced (|sum| == {allowed}) in {{-1, +1}}^n")
    if not np.all(np.abs(ref.sum(axis=1)) <= allowed + 1e-9):
        raise ValueError(f"Every row in pool must be strictly balanced (|sum| <= {allowed})")
    return yv, xv, ref


def randomization_pool(
    X: np.ndarray,
    *,
    n_splits: int = 200,
    mode: str = "hybrid",
    n_draws: int = 8,
    polish: bool = True,
    polish_passes: int = 25,
    rank: int = 10,
    solver: str = "sdp",
    weights: np.ndarray | None = None,
    impute: str | None = None,
    strata: np.ndarray | None = None,
    seed: int | None = None,
) -> PoolResult:
    """
    Solve the Bisection SDP once (or use `solver="swap"`), then draw `n_splits` independent
    sign-flip-symmetric balanced assignments for exact Fisher randomization inference.
    """
    if n_splits < 10:
        raise ValueError(f"n_splits must be >= 10, got {n_splits}")
    t0 = time.perf_counter()
    Z, w_full = _prepare_covariates(X, weights=weights, impute=impute, min_n=4)
    n = Z.shape[0]
    rng = np.random.default_rng(seed)

    pool = np.empty((n_splits, n), dtype=np.float64)
    if strata is None:
        bundle = _build_kernel_bundle(Z, col_weights=w_full)
        W_raw = _select_weight_matrix(bundle, mode)
        is_odd = (n % 2) == 1
        W = _pad_odd_weight_matrix(W_raw)
        if solver == "sdp":
            V = _solve_bisection_sdp_vectors(W, rank=rank, rng=rng)
        elif solver == "swap":
            V = None
        else:
            raise ValueError(f"Unknown solver '{solver}' (expected 'sdp' or 'swap')")
        for m in range(n_splits):
            pool[m] = _draw_from_block(W, V, is_odd, rng, n_draws, polish, polish_passes, solver)
    else:
        groups = _parse_strata(strata, n)
        block_states: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]] = []
        for idx in groups:
            if len(idx) >= 4:
                W_b, V_b, is_odd_b = _build_block_solver_state(
                    Z[idx], mode, rank, solver, rng, col_weights=w_full
                )
                block_states.append((idx, W_b, V_b, is_odd_b))
            else:
                block_states.append((idx, None, None, (len(idx) % 2) == 1))
        for m in range(n_splits):
            pool[m] = _draw_stratified_split(block_states, n, rng, n_draws, polish, polish_passes, solver)
        bundle = _build_kernel_bundle(Z, col_weights=w_full) if n <= 2000 else None

    canon = np.where(pool[:, 0:1] > 0, pool, -pool)
    unique_splits = len({row.tobytes() for row in canon})
    if n <= 2000:
        corr = (pool.T @ pool) / float(n_splits)
        frac_locked_90 = float(np.mean(np.abs(corr[np.triu_indices(n, 1)]) > 0.90))
    else:
        # Subsample 500 units for O(1) lock diagnostic when n > 2000 (stratified scale)
        sub_idx = rng.choice(n, size=500, replace=False)
        sub = pool[:, sub_idx]
        corr = (sub.T @ sub) / float(n_splits)
        frac_locked_90 = float(np.mean(np.abs(corr[np.triu_indices(500, 1)]) > 0.90))

    W_norm = _arm_weight_matrix(pool)
    if bundle is not None:
        dm_vals = np.linalg.norm(W_norm @ bundle["Zw"], axis=1)
        mmd2_vals = np.maximum(0.0, np.sum(W_norm * (W_norm @ bundle["K_rbf"]), axis=1))
        mean_dm = float(np.mean(dm_vals))
        mean_mmd2 = float(np.mean(mmd2_vals))
    else:
        # For large stratified n > 2000, compute exact D_M in O(n p^2) without n x n kernel RAM
        p = Z.shape[1]
        cov = np.cov(Z, rowvar=False) if p > 1 else np.array([[float(np.var(Z, ddof=1))]])
        reg = 1e-6 if p < n - 1 else max(0.5, float(p) / float(n))
        inv_cov = np.linalg.inv(np.atleast_2d(cov) + reg * np.eye(p))
        diffs = W_norm @ Z  # (M, p)
        mean_dm = float(np.mean(np.sqrt(np.maximum(0.0, np.sum(diffs * (diffs @ inv_cov), axis=1)))))
        mean_mmd2 = float("nan")

    ms = (time.perf_counter() - t0) * 1000.0
    return PoolResult(
        pool=pool,
        unique_splits=unique_splits,
        frac_locked_90=frac_locked_90,
        mean_d_mahal=mean_dm,
        mean_mmd2=mean_mmd2,
        mode=mode,
        ms=ms,
    )


def fisher_test(
    y: np.ndarray,
    split: np.ndarray,
    pool: np.ndarray | PoolResult,
    *,
    X: np.ndarray | None = None,
    adjust: str = "none",
    ridge_lam: float = 5.0,
    studentize: bool = False,
    impute: str | None = None,
) -> FisherResult:
    """
    Exact two-sided Fisher randomization test under the sharp null H0: Y_i(1) == Y_i(0).

    Parameters
    ----------
    y : array-like of shape (n,)
        Observed outcomes.
    split : array-like of shape (n,)
        Realized assignment in {-1, +1}^n.
    pool : ndarray or PoolResult
        Reference randomization pool from `randomization_pool`.
    X : array-like of shape (n, p) or None, default=None
        Covariate matrix (required when `adjust="ridge"`).
    adjust : {"none", "ridge"}, default="none"
        - "none": unadjusted difference-in-means.
        - "ridge": Ridge-CUPED covariate-adjusted difference-in-means.
    ridge_lam : float, default=5.0
        L2 penalty for `adjust="ridge"`.
    studentize : bool, default=False
        If True, uses the Wu & Ding (2021) studentized statistic `|est / se_neyman|`
        so the test stays both finite-sample exact under H0 and asymptotically valid under HTE.
    """
    yv, xv, ref = _validate_inference_inputs(y, split, pool)
    if adjust == "ridge":
        if X is None:
            raise ValueError("X is required when adjust='ridge'")
        Z, _ = _prepare_covariates(X, impute=impute, min_n=4)
        if Z.shape[0] != yv.shape[0]:
            raise ValueError(f"X row count {Z.shape[0]} does not match y length {yv.shape[0]}")
        beta = _fit_ridge_cuped_beta(yv, xv, Z, ridge_lam=ridge_lam)
        y_work = yv - Z @ beta
    elif adjust == "none":
        y_work = yv
    else:
        raise ValueError(f"Unknown adjust='{adjust}' (expected 'none' or 'ridge')")

    W_ref = _arm_weight_matrix(ref)
    w_obs = _arm_weight_matrix(xv[None, :])[0]
    t_obs = float(w_obs @ y_work)
    t_ref = W_ref @ y_work
    rand_se = float(np.std(t_ref, ddof=1)) if len(t_ref) > 1 else 0.0

    if studentize:
        se_obs, _ = _neyman_se_single(y_work, xv)
        se_ref = _neyman_se_batch(y_work, ref)
        stat_obs = abs(t_obs) / se_obs
        stat_ref = np.abs(t_ref) / se_ref
    else:
        stat_obs = abs(t_obs)
        stat_ref = np.abs(t_ref)

    p_val = float((1 + int(np.sum(stat_ref >= stat_obs - 1e-12))) / (len(t_ref) + 1))
    return FisherResult(
        ate_estimate=t_obs,
        p_value=p_val,
        rand_se=rand_se,
        n_ref_splits=len(t_ref),
    )


def fisher_ci(
    y: np.ndarray,
    split: np.ndarray,
    pool: np.ndarray | PoolResult,
    *,
    alpha: float = 0.05,
    method: str = "studentized",
    X: np.ndarray | None = None,
    adjust: str = "none",
    ridge_lam: float = 5.0,
    impute: str | None = None,
) -> FisherCIResult:
    """
    Confidence interval for the average treatment effect under the `tw-balance` design.

    Parameters
    ----------
    method : {"studentized", "inverted", "neyman"}, default="studentized"
        - "studentized": Wu & Ding (2021) studentized Fisher randomization CI (shrinks width
          by 25%-49% vs Neyman while keeping >=95% coverage under constant TE and moderate HTE;
          for small n <= 80 with extreme >10x arm variance ratios check `var_ratio` or use "neyman").
        - "inverted": Exact bisection inversion of the two-sided sharp-null Fisher randomization
          test under constant treatment effects `Y_i(1) - Y_i(0) = tau`.
        - "neyman": Standard conservative Welch-Neyman normal CI (`est ± z * se`).
    adjust : {"none", "ridge"}, default="none"
        Optional Ridge-CUPED covariate residualization (requires `X`).
    """
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    yv, xv, ref = _validate_inference_inputs(y, split, pool)

    if adjust == "ridge":
        if X is None:
            raise ValueError("X is required when adjust='ridge'")
        Z, _ = _prepare_covariates(X, impute=impute, min_n=4)
        if Z.shape[0] != yv.shape[0]:
            raise ValueError(f"X row count {Z.shape[0]} does not match y length {yv.shape[0]}")
        beta = _fit_ridge_cuped_beta(yv, xv, Z, ridge_lam=ridge_lam)
        y_work = yv - Z @ beta
    elif adjust == "none":
        y_work = yv
    else:
        raise ValueError(f"Unknown adjust='{adjust}' (expected 'none' or 'ridge')")

    W_ref = _arm_weight_matrix(ref)
    w_obs = _arm_weight_matrix(xv[None, :])[0]
    mt_obs = (xv > 0).astype(np.float64)
    est = float(w_obs @ y_work)
    se_ney, var_ratio = _neyman_se_single(y_work, xv)

    if method == "neyman":
        from scipy.special import ndtri

        z = float(ndtri(1.0 - alpha / 2.0))
        lo, hi = est - z * se_ney, est + z * se_ney
        return FisherCIResult(
            ate_estimate=est,
            ci_low=lo,
            ci_high=hi,
            width=hi - lo,
            alpha=alpha,
            method=method,
            se=se_ney,
            var_ratio=var_ratio,
        )

    if method == "studentized":
        y_imp = y_work - est * mt_obs
        t_ref = W_ref @ y_imp
        se_ref = _neyman_se_batch(y_imp, ref)
        q_stud = float(np.quantile(np.abs(t_ref) / se_ref, 1.0 - alpha))
        half_w = q_stud * se_ney
        lo, hi = est - half_w, est + half_w
        return FisherCIResult(
            ate_estimate=est,
            ci_low=lo,
            ci_high=hi,
            width=hi - lo,
            alpha=alpha,
            method=method,
            se=float(np.std(t_ref, ddof=1)) if len(t_ref) > 1 else se_ney,
            var_ratio=var_ratio,
        )

    if method == "inverted":
        # Exact sharp-null p-value under H0: Y(1) - Y(0) = tau0
        def p_at(tau0: float) -> float:
            y0 = y_work - tau0 * mt_obs
            t_o = abs(float(w_obs @ y0))
            t_r = np.abs(W_ref @ y0)
            return float((1 + int(np.sum(t_r >= t_o - 1e-12))) / (len(t_r) + 1))

        scale = max(se_ney, 1e-6)
        # Expand upper and lower brackets until rejected (p <= alpha)
        hi_out = est + scale
        for _ in range(30):
            if p_at(hi_out) <= alpha:
                break
            hi_out = est + 2.0 * (hi_out - est)
        lo_out = est - scale
        for _ in range(30):
            if p_at(lo_out) <= alpha:
                break
            lo_out = est - 2.0 * (est - lo_out)

        # Bisect upper endpoint
        a_u, b_u = est, hi_out
        for _ in range(40):
            mid = 0.5 * (a_u + b_u)
            if p_at(mid) > alpha:
                a_u = mid
            else:
                b_u = mid
        hi = b_u

        # Bisect lower endpoint
        a_l, b_l = lo_out, est
        for _ in range(40):
            mid = 0.5 * (a_l + b_l)
            if p_at(mid) > alpha:
                b_l = mid
            else:
                a_l = mid
        lo = a_l

        y_imp = y_work - est * mt_obs
        rand_se = float(np.std(W_ref @ y_imp, ddof=1)) if len(ref) > 1 else se_ney
        return FisherCIResult(
            ate_estimate=est,
            ci_low=lo,
            ci_high=hi,
            width=hi - lo,
            alpha=alpha,
            method=method,
            se=rand_se,
            var_ratio=var_ratio,
        )

    raise ValueError(f"Unknown method '{method}' (expected 'studentized', 'inverted', or 'neyman')")

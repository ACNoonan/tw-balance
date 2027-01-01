"""Randomization pool generation and exact Fisher randomization inference (FRI)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .core import (
    _build_kernel_bundle,
    _draw_one_split,
    _select_weight_matrix,
    _solve_bisection_sdp_vectors,
    _standardize,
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


def randomization_pool(
    X: np.ndarray,
    *,
    n_splits: int = 200,
    mode: str = "hybrid",
    n_draws: int = 8,
    polish: bool = True,
    rank: int = 10,
    seed: int | None = None,
) -> PoolResult:
    """
    Solve the Bisection SDP once, then draw `n_splits` independent sign-flip-symmetric
    Top-Waterfill balanced assignments for exact Fisher randomization inference.
    """
    if n_splits < 10:
        raise ValueError(f"n_splits must be >= 10, got {n_splits}")
    t0 = time.perf_counter()
    Z = _standardize(X)
    n = Z.shape[0]
    half = n / 2.0
    bundle = _build_kernel_bundle(Z)
    W = _select_weight_matrix(bundle, mode)
    rng = np.random.default_rng(seed)
    V = _solve_bisection_sdp_vectors(W, rank=rank, rng=rng)

    pool = np.empty((n_splits, n), dtype=np.float64)
    for m in range(n_splits):
        pool[m] = _draw_one_split(W, V, rng=rng, n_draws=n_draws, polish=polish)

    canon = np.where(pool[:, 0:1] > 0, pool, -pool)
    unique_splits = len({row.tobytes() for row in canon})
    corr = (pool.T @ pool) / float(n_splits)
    frac_locked_90 = float(np.mean(np.abs(corr[np.triu_indices(n, 1)]) > 0.90))

    dm_vals = np.linalg.norm(pool @ bundle["Zw"], axis=1) / half
    mmd2_vals = np.sum(pool * (pool @ bundle["K_rbf"]), axis=1) / (half * half)
    ms = (time.perf_counter() - t0) * 1000.0
    return PoolResult(
        pool=pool,
        unique_splits=unique_splits,
        frac_locked_90=frac_locked_90,
        mean_d_mahal=float(np.mean(dm_vals)),
        mean_mmd2=float(np.mean(mmd2_vals)),
        mode=mode,
        ms=ms,
    )


def fisher_test(y: np.ndarray, split: np.ndarray, pool: np.ndarray | PoolResult) -> FisherResult:
    """
    Exact two-sided Fisher randomization test under the sharp null H0: Y_i(1) == Y_i(0).

    Includes the realized split in the reference denominator (`(1 + count) / (M + 1)`)
    so the p-value is strictly super-uniform for every finite pool size M.
    """
    yv = np.asarray(y, dtype=np.float64)
    xv = np.asarray(split, dtype=np.float64)
    ref = pool.pool if isinstance(pool, PoolResult) else np.asarray(pool, dtype=np.float64)

    n = yv.shape[0]
    if yv.ndim != 1 or xv.shape != (n,) or ref.ndim != 2 or ref.shape[1] != n:
        raise ValueError("Incompatible shapes for y, split, and pool")
    if int(round(float(np.sum(xv)))) != 0 or not np.all((xv == 1.0) | (xv == -1.0)):
        raise ValueError("Realized split must be strictly balanced in {-1, +1}^n")
    if not np.all(np.abs(ref.sum(axis=1)) < 1e-9):
        raise ValueError("Every row in pool must be strictly balanced (sum == 0)")

    half = n / 2.0
    t_obs = float((xv @ yv) / half)
    t_ref = (ref @ yv) / half
    # Include observed assignment in exact permutation p-value: (1 + #{|t_ref| >= |t_obs|}) / (M + 1)
    p_val = float((1 + int(np.sum(np.abs(t_ref) >= abs(t_obs) - 1e-12))) / (len(t_ref) + 1))
    rand_se = float(np.std(t_ref, ddof=1)) if len(t_ref) > 1 else 0.0
    return FisherResult(
        ate_estimate=t_obs,
        p_value=p_val,
        rand_se=rand_se,
        n_ref_splits=len(t_ref),
    )

"""Core Bisection SDP + Top-Waterfill rounding for balanced A/B covariate matching."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

# Certified 14-knot Top-Waterfill schedule (alpha >= 0.87807 on Conf_{1e-5})
TW_C: float = 0.7979
TW_KNOT_X = np.array(
    [0.00, 0.30, 0.38, 0.45, 0.51, 0.57, 0.63, 0.69, 0.75, 0.81, 0.87, 0.92, 0.96, 1.00],
    dtype=np.float64,
)
TW_KNOT_H = np.array(
    [
        0.0000,
        0.0000,
        0.0035,
        0.0085,
        0.0127,
        0.0251,
        0.0416,
        0.0588,
        0.0792,
        0.1068,
        0.1168,
        0.1644,
        0.1550,
        0.1550,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class BalanceMetrics:
    """Standard causal-inference balance diagnostics for a 50/50 split."""

    d_mahal: float
    l2_imbal: float
    max_smd: float
    mmd2: float


@dataclass(frozen=True)
class SplitResult:
    """Output of `balance_split`."""

    x: np.ndarray  # shape (n,), values in {-1.0, +1.0}, sum(x) == 0
    mask_treat: np.ndarray  # boolean mask where x == +1
    mask_control: np.ndarray  # boolean mask where x == -1
    metrics: BalanceMetrics
    mode: str
    ms: float


def _standardize(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2D (n, p), got shape {arr.shape}")
    n, p = arr.shape
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be an even integer >= 4, got n={n}")
    if p < 1:
        raise ValueError("X must have at least 1 covariate column")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X contains NaN or infinite values")
    std = arr.std(axis=0, keepdims=True)
    return (arr - arr.mean(axis=0, keepdims=True)) / np.where(std > 1e-12, std, 1.0)


def _build_kernel_bundle(Z: np.ndarray) -> dict[str, np.ndarray]:
    n, p = Z.shape
    cov = np.cov(Z, rowvar=False) if p > 1 else np.array([[float(np.var(Z, ddof=1))]])
    # Classical Mahalanobis when p < n - 1; ridge-regularized when p >= n - 1 (singular sample cov)
    reg = 1e-6 if p < n - 1 else max(0.5, float(p) / float(n))
    cov = np.atleast_2d(cov) + reg * np.eye(p)
    inv_cov = np.linalg.inv(cov)
    eigvals, eigvecs = np.linalg.eigh(inv_cov)
    sqrt_inv = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-12))) @ eigvecs.T
    Zw = Z @ sqrt_inv

    sq_euc = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    med_euc = max(1e-6, float(np.median(sq_euc[np.triu_indices(n, 1)])))
    K_rbf = np.exp(-sq_euc / (2.0 * med_euc))
    W_rbf = K_rbf.copy()
    np.fill_diagonal(W_rbf, 0.0)

    G_mah = Zw @ Zw.T
    shift = max(0.0, -float(np.min(G_mah))) + 1e-3
    W_mah = G_mah + shift
    np.fill_diagonal(W_mah, 0.0)

    off = ~np.eye(n, dtype=bool)
    m_rbf = max(1e-12, float(W_rbf[off].mean()))
    m_mah = max(1e-12, float(W_mah[off].mean()))
    W_hyb = 0.5 * (W_rbf / m_rbf) + 0.5 * (W_mah / m_mah)
    np.fill_diagonal(W_hyb, 0.0)

    return {
        "inv_cov": inv_cov,
        "Zw": Zw,
        "K_rbf": K_rbf,
        "W_rbf": W_rbf,
        "W_mah": W_mah,
        "W_hyb": W_hyb,
    }


def _select_weight_matrix(bundle: dict[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "hybrid":
        return bundle["W_hyb"]
    if mode == "rbf":
        return bundle["W_rbf"]
    if mode == "mahal":
        return bundle["W_mah"]
    raise ValueError(f"Unknown mode '{mode}' (expected 'hybrid', 'rbf', or 'mahal')")


def balance_metrics(X: np.ndarray, x: np.ndarray, *, _bundle: dict[str, np.ndarray] | None = None) -> BalanceMetrics:
    """Compute exact Mahalanobis D_M, L2 mean diff, max |SMD|, and RBF MMD^2 for a balanced split."""
    Z = _standardize(X)
    n = Z.shape[0]
    xv = np.asarray(x, dtype=np.float64)
    if xv.shape != (n,):
        raise ValueError(f"x must have shape ({n},), got {xv.shape}")
    if not np.all((xv == 1.0) | (xv == -1.0)):
        raise ValueError("x entries must be strictly in {-1, +1}")
    if int(round(float(np.sum(xv)))) != 0:
        raise ValueError(f"x must be strictly balanced (sum == 0), got sum={int(round(float(np.sum(xv))))}")

    bundle = _bundle if _bundle is not None else _build_kernel_bundle(Z)
    diff = Z[xv > 0].mean(axis=0) - Z[xv < 0].mean(axis=0)
    l2_imbal = float(np.linalg.norm(diff))
    max_smd = float(np.max(np.abs(diff)))
    d_mahal = float(np.sqrt(max(0.0, float(diff @ (bundle["inv_cov"] @ diff)))))
    mmd2 = max(0.0, float((xv @ (bundle["K_rbf"] @ xv)) / ((n / 2.0) ** 2)))
    return BalanceMetrics(d_mahal=d_mahal, l2_imbal=l2_imbal, max_smd=max_smd, mmd2=mmd2)


def top_waterfill_bias(mu: np.ndarray) -> np.ndarray:
    """
    Deterministic O(n log n) Top-Waterfill bias selection.
    Given `mu in [-1, 1]^n` with `sum(mu) == 0`, returns `r in [-1, 1]^n` with exact `sum(r) == 0`.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    r = TW_C * mu_arr.copy()
    pos = np.where(mu_arr > 1e-14)[0]
    neg = np.where(mu_arr < -1e-14)[0]
    if len(pos) == 0 or len(neg) == 0:
        return r

    cap_pos = np.minimum(np.interp(mu_arr[pos], TW_KNOT_X, TW_KNOT_H), 1.0 - TW_C * mu_arr[pos])
    cap_neg = np.minimum(np.interp(-mu_arr[neg], TW_KNOT_X, TW_KNOT_H), 1.0 - TW_C * (-mu_arr[neg]))
    H = min(float(np.sum(cap_pos)), float(np.sum(cap_neg)))
    if H <= 0.0:
        return r

    # Vectorized cumulative-sum waterfill on descending |mu| pools
    ord_p = np.argsort(-mu_arr[pos])
    cp_sorted = cap_pos[ord_p]
    cs_p = np.cumsum(cp_sorted)
    prev_p = cs_p - cp_sorted
    add_p = np.clip(H - prev_p, 0.0, cp_sorted)
    r[pos[ord_p]] += add_p

    ord_n = np.argsort(mu_arr[neg])  # most negative first
    cn_sorted = cap_neg[ord_n]
    cs_n = np.cumsum(cn_sorted)
    prev_n = cs_n - cn_sorted
    add_n = np.clip(H - prev_n, 0.0, cn_sorted)
    r[neg[ord_n]] -= add_n

    if abs(float(np.sum(r))) > 1e-7 or float(np.max(np.abs(r))) > 1.0 + 1e-10:
        raise RuntimeError(f"Top-Waterfill invariant broken: sum(r)={np.sum(r)}, max|r|={np.max(np.abs(r))}")
    return r


def _cut_value(W: np.ndarray, x: np.ndarray) -> float:
    return 0.25 * float(W.sum() - float(x @ (W @ x)))


def _greedy_rebalance(W: np.ndarray, x_in: np.ndarray) -> np.ndarray:
    x = x_in.copy()
    bal = int(round(float(np.sum(x))))
    if bal == 0:
        return x
    Wx = W @ x
    maj_sign = 1.0 if bal > 0 else -1.0
    for _ in range(abs(bal) // 2):
        cand = np.where(x == maj_sign)[0]
        gains = x[cand] * Wx[cand]
        best_i = int(cand[int(np.argmax(gains))])
        x[best_i] = -x[best_i]
        Wx += (2.0 * x[best_i]) * W[:, best_i]
    return x


def _local_1swap_polish(W: np.ndarray, x_in: np.ndarray, max_passes: int = 25) -> np.ndarray:
    x = x_in.copy()
    Wx = W @ x
    for _ in range(max_passes):
        pos = np.where(x == 1.0)[0]
        neg = np.where(x == -1.0)[0]
        gain_mat = Wx[pos, None] - Wx[None, neg] + 2.0 * W[np.ix_(pos, neg)]
        flat_idx = int(np.argmax(gain_mat))
        if float(gain_mat.flat[flat_idx]) <= 1e-9:
            break
        pi, nj = divmod(flat_idx, len(neg))
        i, j = int(pos[pi]), int(neg[nj])
        x[i] = -1.0
        x[j] = 1.0
        Wx += -2.0 * W[:, i] + 2.0 * W[:, j]
    return x


def _solve_bisection_sdp_vectors(W: np.ndarray, rank: int, rng: np.random.Generator) -> np.ndarray:
    n = W.shape[0]
    r = min(rank, n)
    L = np.diag(W.sum(axis=1)) - W

    def project(V: np.ndarray, iters: int = 10) -> np.ndarray:
        X = V.copy()
        for _ in range(iters):
            X -= X.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            X /= np.where(norms > 1e-12, norms, 1.0)
        return X

    evals, evecs = np.linalg.eigh(L)
    top_k = min(r, n - 1)
    V0 = np.zeros((n, r), dtype=np.float64)
    V0[:, :top_k] = evecs[:, -top_k:] * np.sqrt(np.maximum(evals[-top_k:], 1e-6))
    V0 += 0.05 * rng.standard_normal((n, r))
    V = project(V0, iters=16)

    def obj(X: np.ndarray) -> float:
        return 0.25 * float(np.sum(X * (L @ X)))

    cur = obj(V)
    lam_max = max(1e-9, float(evals[-1]))
    step = 1.5 / lam_max
    for it in range(100):
        G = 0.5 * (L @ V)
        G_tan = G - np.sum(G * V, axis=1, keepdims=True) * V
        accepted = False
        s_try = step
        vn = cur
        for _ in range(8):
            Vn = project(V + s_try * G_tan, iters=10)
            vn = obj(Vn)
            if vn >= cur - 1e-12:
                V = Vn
                if vn - cur < 1e-8 * max(1.0, cur):
                    cur = vn
                    accepted = True
                    break
                cur = vn
                step = min(s_try * 1.25, 8.0 / lam_max)
                accepted = True
                break
            s_try *= 0.5
        if not accepted:
            break
        if it > 12 and abs(vn - cur) < 1e-8 * max(1.0, cur):
            break
    return project(V, iters=30)


def _draw_one_split(
    W: np.ndarray,
    V: np.ndarray,
    rng: np.random.Generator,
    n_draws: int,
    polish: bool,
) -> np.ndarray:
    n, rank = V.shape
    best_c = -1.0
    best_x = np.ones(n, dtype=np.float64)
    for _ in range(max(1, n_draws)):
        s = int(rng.integers(0, n))
        u0 = V[s].copy()
        u0 /= max(1e-12, float(np.linalg.norm(u0)))
        mu = V @ u0
        mu = mu - float(np.mean(mu))
        max_abs = float(np.max(np.abs(mu)))
        if max_abs > 1.0:
            mu = mu / max_abs
        W_res = V - np.outer(mu, u0)
        res_norms = np.linalg.norm(W_res, axis=1, keepdims=True)
        W_unit = np.where(res_norms > 1e-10, W_res / np.where(res_norms > 1e-10, res_norms, 1.0), 0.0)

        r_bias = top_waterfill_bias(mu)
        q = np.clip(0.5 * (1.0 - r_bias), 1e-12, 1.0 - 1e-12)
        tau = ndtri(q)
        g = rng.standard_normal(rank)
        g -= float(g @ u0) * u0
        proj = W_unit @ g
        x = np.where(proj >= tau, 1.0, -1.0)
        x[r_bias >= 1.0 - 1e-10] = 1.0
        x[r_bias <= -1.0 + 1e-10] = -1.0
        x = _greedy_rebalance(W, x)
        c = _cut_value(W, x)
        if c > best_c:
            best_c = c
            best_x = x

    if polish:
        best_x = _local_1swap_polish(W, best_x, max_passes=25)
    # Global sign flip guarantees exact E[x_i] == 0 for every unit
    if rng.random() < 0.5:
        best_x = -best_x
    return best_x


def balance_split(
    X: np.ndarray,
    *,
    mode: str = "hybrid",
    n_draws: int = 8,
    polish: bool = True,
    rank: int = 10,
    seed: int | None = None,
) -> SplitResult:
    """
    Compute a strictly balanced 50/50 A/B assignment `x in {-1, +1}^n` minimizing
    covariate imbalance via Bisection SDP + Top-Waterfill rounding.

    Parameters
    ----------
    X : array-like of shape (n, p)
        Covariate matrix with even `n >= 4`.
    mode : {"hybrid", "rbf", "mahal"}, default="hybrid"
        - "hybrid": 50/50 RBF-MMD^2 + Mahalanobis-Linear kernel (best overall).
        - "rbf": pure RBF-MMD^2 kernel (best full-distributional / tail balance).
        - "mahal": pure Mahalanobis mean-balance kernel.
    n_draws : int, default=8
        Number of randomized Top-Waterfill rounding draws (best selected before polish).
    polish : bool, default=True
        Apply exact balanced 1-swap local polish after rounding.
    rank : int, default=10
        Burer-Monteiro SDP factorization rank.
    seed : int or None
        Random seed for reproducibility.
    """
    t0 = time.perf_counter()
    Z = _standardize(X)
    bundle = _build_kernel_bundle(Z)
    W = _select_weight_matrix(bundle, mode)
    rng = np.random.default_rng(seed)
    V = _solve_bisection_sdp_vectors(W, rank=rank, rng=rng)
    x = _draw_one_split(W, V, rng=rng, n_draws=n_draws, polish=polish)
    metrics = balance_metrics(Z, x, _bundle=bundle)
    ms = (time.perf_counter() - t0) * 1000.0
    return SplitResult(
        x=x,
        mask_treat=(x > 0),
        mask_control=(x < 0),
        metrics=metrics,
        mode=mode,
        ms=ms,
    )

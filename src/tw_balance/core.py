"""Core Bisection SDP + Top-Waterfill rounding for balanced A/B covariate matching."""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction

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

    x: np.ndarray  # shape (n,), values in {-1.0, +1.0}, |sum(x)| == n % 2
    mask_treat: np.ndarray  # boolean mask where x == +1
    mask_control: np.ndarray  # boolean mask where x == -1
    metrics: BalanceMetrics
    mode: str
    ms: float


@dataclass(frozen=True)
class MultiArmResult:
    """Output of `balance_multi_arm` (recursive 2^k balanced assignment)."""

    arms: np.ndarray  # shape (n,), integer arm labels in {0, ..., n_arms - 1}
    counts: tuple[int, ...]
    max_pairwise_dm: float
    max_pairwise_mmd2: float
    mode: str
    ms: float


def _prepare_covariates(
    X: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    impute: str | None = None,
    min_n: int = 4,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate, optionally median-impute (+ missingness flags), standardize X, and normalize weights."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2D (n, p), got shape {arr.shape}")
    n, p = arr.shape
    if n < min_n:
        raise ValueError(f"n must be >= {min_n}, got n={n}")
    if p < 1:
        raise ValueError("X must have at least 1 covariate column")
    if np.any(np.isinf(arr)):
        raise ValueError("X contains infinite values")

    has_nan = bool(np.any(np.isnan(arr)))
    extra_cols: list[np.ndarray] = []
    if has_nan:
        if impute is None:
            raise ValueError("X contains NaN values (pass impute='median' to median-impute with missingness indicators)")
        if impute != "median":
            raise ValueError(f"Unknown impute='{impute}' (expected None or 'median')")
        arr = arr.copy()
        for j in range(p):
            nan_mask = np.isnan(arr[:, j])
            if np.all(nan_mask):
                raise ValueError(f"Covariate column {j} is entirely NaN")
            if np.any(nan_mask):
                med = float(np.median(arr[~nan_mask, j]))
                arr[nan_mask, j] = med
                extra_cols.append(nan_mask.astype(np.float64))
    elif impute not in (None, "median"):
        raise ValueError(f"Unknown impute='{impute}' (expected None or 'median')")

    w_full: np.ndarray | None = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (p,):
            raise ValueError(f"weights must have shape ({p},), got {w.shape}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be finite, non-negative, with positive sum")
        w_norm = w / float(np.mean(w))
        if extra_cols:
            w_full = np.concatenate([w_norm, np.ones(len(extra_cols), dtype=np.float64)])
        else:
            w_full = w_norm

    if extra_cols:
        arr = np.column_stack([arr, *extra_cols])

    std = arr.std(axis=0, keepdims=True)
    Z = (arr - arr.mean(axis=0, keepdims=True)) / np.where(std > 1e-12, std, 1.0)
    return Z, w_full


def _standardize(X: np.ndarray) -> np.ndarray:
    """Backward-compatible helper: strict finite validation + z-score standardization."""
    Z, _ = _prepare_covariates(X, weights=None, impute=None, min_n=4)
    return Z


def _pairwise_sq_euclidean(Z: np.ndarray) -> np.ndarray:
    """O(n^2) memory pairwise squared Euclidean distance matrix (avoids n x n x p temporary)."""
    norm2 = np.sum(Z * Z, axis=1)
    sq_euc = norm2[:, None] + norm2[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(sq_euc, 0.0, out=sq_euc)
    np.fill_diagonal(sq_euc, 0.0)
    return sq_euc


def _build_kernel_bundle(Z: np.ndarray, col_weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n, p = Z.shape
    cov = np.cov(Z, rowvar=False) if p > 1 else np.array([[float(np.var(Z, ddof=1))]])
    # Classical Mahalanobis when p < n - 1; ridge-regularized when p >= n - 1 (singular sample cov)
    reg = 1e-6 if p < n - 1 else max(0.5, float(p) / float(n))
    cov = np.atleast_2d(cov) + reg * np.eye(p)
    inv_cov = np.linalg.inv(cov)
    if col_weights is not None:
        sw = np.sqrt(col_weights)
        # Weighted Mahalanobis precision D_w^{1/2} R^{-1} D_w^{1/2} (not invariant to feature weights!)
        inv_cov = (sw[:, None] * inv_cov) * sw[None, :]
        Z_rbf = Z * sw[None, :]
    else:
        Z_rbf = Z
    eigvals, eigvecs = np.linalg.eigh(inv_cov)
    sqrt_inv = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-12))) @ eigvecs.T
    Zw = Z @ sqrt_inv

    sq_euc = _pairwise_sq_euclidean(Z_rbf)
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
        "G_mah": G_mah,
        "W_rbf": W_rbf,
        "W_mah": W_mah,
        "W_hyb": W_hyb,
    }


def _select_psd_kernel(bundle: dict[str, np.ndarray], mode: str) -> np.ndarray:
    """PSD kernel matrix Q such that w^T Q w measures exact imbalance for unequal treat_frac."""
    K_rbf = bundle["K_rbf"]
    G_mah = bundle["G_mah"]
    if mode == "rbf":
        return K_rbf
    if mode == "mahal":
        return G_mah
    if mode == "hybrid":
        n = K_rbf.shape[0]
        s_rbf = max(1e-12, float((np.trace(K_rbf) - K_rbf.sum() / n) / max(1, n - 1)))
        s_mah = max(1e-12, float((np.trace(G_mah) - G_mah.sum() / n) / max(1, n - 1)))
        return 0.5 * (K_rbf / s_rbf) + 0.5 * (G_mah / s_mah)
    raise ValueError(f"Unknown mode '{mode}' (expected 'hybrid', 'rbf', or 'mahal')")


def _resolve_target_counts(n: int, treat_frac: float) -> tuple[int, int]:
    """Validate `treat_frac in (0, 1)` and return exact `(n_T, n_C)` with `2 <= n_T <= n - 2`."""
    if not np.isfinite(treat_frac) or not (0.0 < treat_frac < 1.0):
        raise ValueError(f"treat_frac must be strictly in (0, 1), got {treat_frac}")
    n_t = int(round(float(treat_frac) * n))
    n_c = n - n_t
    if n_t < 2 or n_c < 2:
        raise ValueError(f"treat_frac={treat_frac} with n={n} yields arm sizes ({n_t}, {n_c}); need >= 2 per arm")
    return n_t, n_c


def _apply_psd_jitter(M: np.ndarray, robustness: float, rng: np.random.Generator, *, zero_diag: bool) -> np.ndarray:
    """Add per-draw random PSD jitter scaled by `robustness` to bound worst-case Cov(x) eigenvalues."""
    if robustness <= 0.0:
        return M
    n = M.shape[0]
    rank_j = min(16, n)
    G = rng.standard_normal((n, rank_j))
    J = (G @ G.T) / float(rank_j)
    if zero_diag:
        np.fill_diagonal(J, 0.0)
    off = ~np.eye(n, dtype=bool)
    scale = max(1e-12, float(np.std(M[off])))
    return M + (2.5 * robustness * scale) * J


def _balanced_k_partition_swap(
    Q: np.ndarray,
    sizes: list[int],
    rng: np.random.Generator,
    max_passes: int = 20,
) -> np.ndarray:
    """
    Partition `n` units into `K` mutually balanced blocks of exact `sizes` minimizing
    the total within-block kernel energy `sum_k (1 / mean_s^2) 1_k^T Q 1_k`.
    """
    n = Q.shape[0]
    K = len(sizes)
    labels = np.concatenate([np.full(s, k, dtype=np.int64) for k, s in enumerate(sizes)])
    rng.shuffle(labels)
    inv_s2 = (float(K) / float(n)) ** 2
    S = np.zeros((n, K), dtype=np.float64)
    for k in range(K):
        S[:, k] = Q[:, labels == k].sum(axis=1)
    diagQ = np.diag(Q)

    for _ in range(max_passes):
        improved = False
        pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
        rng.shuffle(pairs)
        for a, b in pairs:
            idx_a = np.where(labels == a)[0]
            idx_b = np.where(labels == b)[0]
            d_ij = diagQ[idx_a, None] + diagQ[None, idx_b] - 2.0 * Q[np.ix_(idx_a, idx_b)]
            delta_a = inv_s2 * (2.0 * (S[idx_b, a][None, :] - S[idx_a, a][:, None]) + d_ij)
            delta_b = inv_s2 * (2.0 * (S[idx_a, b][:, None] - S[idx_b, b][None, :]) + d_ij)
            gain = -(delta_a + delta_b)
            flat = int(np.argmax(gain))
            if float(gain.flat[flat]) <= 1e-12:
                continue
            pa, pb = divmod(flat, len(idx_b))
            i, j = int(idx_a[pa]), int(idx_b[pb])
            labels[i], labels[j] = b, a
            diff_col = Q[:, j] - Q[:, i]
            S[:, a] += diff_col
            S[:, b] -= diff_col
            improved = True
        if not improved:
            break
    return labels


def _draw_unequal_split(
    Q: np.ndarray,
    n_t: int,
    rng: np.random.Generator,
    *,
    polish: bool = True,
    polish_passes: int = 25,
    robustness: float = 0.0,
) -> np.ndarray:
    """
    Draw an exact `(n_t, n - n_t)` unequal split via symmetric `K`-block balanced partitioning
    plus uniform block selection, preserving exact uniform inclusion probability `P(i in T) = n_t / n`.
    """
    n = Q.shape[0]
    n_c = n - n_t
    if robustness >= 1.0 - 1e-12 or not polish:
        x = np.array([1.0] * n_t + [-1.0] * n_c, dtype=np.float64)
        rng.shuffle(x)
        return x

    flip = n_t > n_c
    n_min = min(n_t, n_c)
    frac = Fraction(n_min, n).limit_denominator(10)
    K = max(2, frac.denominator)
    m = max(1, frac.numerator)
    if n // K < 2:
        K = max(2, n // 2)
        m = max(1, min(K - 1, int(round(n_min * K / float(n)))))

    q_b, rem = divmod(n, K)
    sizes = [q_b + 1] * rem + [q_b] * (K - rem)
    rng.shuffle(sizes)

    eff_passes = max(2, int(round(polish_passes * (1.0 - 0.65 * robustness)))) if robustness > 0.0 else min(polish_passes, 20)
    Q_use = _apply_psd_jitter(Q, robustness, rng, zero_diag=False)
    labels = _balanced_k_partition_swap(Q_use, sizes, rng, max_passes=eff_passes)

    chosen = set(rng.choice(K, size=m, replace=False).tolist())
    mask = np.isin(labels, list(chosen))
    cur = int(np.sum(mask))
    if cur < n_min:
        add_idx = rng.choice(np.where(~mask)[0], size=n_min - cur, replace=False)
        mask[add_idx] = True
    elif cur > n_min:
        drop_idx = rng.choice(np.where(mask)[0], size=cur - n_min, replace=False)
        mask[drop_idx] = False

    x = np.where(mask, 1.0, -1.0)
    return -x if flip else x


def _select_weight_matrix(bundle: dict[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "hybrid":
        return bundle["W_hyb"]
    if mode == "rbf":
        return bundle["W_rbf"]
    if mode == "mahal":
        return bundle["W_mah"]
    raise ValueError(f"Unknown mode '{mode}' (expected 'hybrid', 'rbf', or 'mahal')")


def balance_metrics(
    X: np.ndarray,
    x: np.ndarray,
    *,
    treat_frac: float = 0.5,
    weights: np.ndarray | None = None,
    impute: str | None = None,
    _bundle: dict[str, np.ndarray] | None = None,
) -> BalanceMetrics:
    """Compute exact Mahalanobis D_M, L2 mean diff, max |SMD|, and RBF MMD^2 for a balanced split."""
    Z, w_full = _prepare_covariates(X, weights=weights, impute=impute, min_n=4)
    n = Z.shape[0]
    xv = np.asarray(x, dtype=np.float64)
    if xv.shape != (n,):
        raise ValueError(f"x must have shape ({n},), got {xv.shape}")
    if not np.all((xv == 1.0) | (xv == -1.0)):
        raise ValueError("x entries must be strictly in {-1, +1}")
    n_t_obs = int(np.sum(xv > 0))
    if abs(treat_frac - 0.5) < 1e-12:
        allowed_imbal = n % 2
        imbal = abs(int(round(float(np.sum(xv)))))
        if imbal != allowed_imbal:
            raise ValueError(
                f"x must be strictly balanced (|sum| == {allowed_imbal}), got sum={int(round(float(np.sum(xv))))}"
            )
    else:
        n_t_exp, _ = _resolve_target_counts(n, treat_frac)
        if n_t_obs != n_t_exp:
            raise ValueError(f"x has {n_t_obs} treated units, expected {n_t_exp} for treat_frac={treat_frac}")

    mt = xv > 0
    mc = xv < 0
    nt = float(np.sum(mt))
    nc = float(np.sum(mc))
    diff = Z[mt].mean(axis=0) - Z[mc].mean(axis=0)
    l2_imbal = float(np.linalg.norm(diff))
    max_smd = float(np.max(np.abs(diff)))

    if _bundle is not None or n <= 2000:
        bundle = _bundle if _bundle is not None else _build_kernel_bundle(Z, col_weights=w_full)
        d_mahal = float(np.sqrt(max(0.0, float(diff @ (bundle["inv_cov"] @ diff)))))
        w_vec = np.where(mt, 1.0 / nt, -1.0 / nc)
        mmd2 = max(0.0, float(w_vec @ (bundle["K_rbf"] @ w_vec)))
    else:
        p = Z.shape[1]
        cov = np.cov(Z, rowvar=False) if p > 1 else np.array([[float(np.var(Z, ddof=1))]])
        reg = 1e-6 if p < n - 1 else max(0.5, float(p) / float(n))
        inv_cov = np.linalg.inv(np.atleast_2d(cov) + reg * np.eye(p))
        if w_full is not None:
            sw = np.sqrt(w_full)
            inv_cov = (sw[:, None] * inv_cov) * sw[None, :]
        d_mahal = float(np.sqrt(max(0.0, float(diff @ (inv_cov @ diff)))))
        mmd2 = float("nan")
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


def _local_1swap_polish(
    W: np.ndarray,
    x_in: np.ndarray,
    max_passes: int = 25,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    x = x_in.copy()
    Wx = W @ x
    for _ in range(max_passes):
        pos = np.where(x == 1.0)[0]
        neg = np.where(x == -1.0)[0]
        gain_mat = Wx[pos, None] - Wx[None, neg] + 2.0 * W[np.ix_(pos, neg)]
        best_gain = float(np.max(gain_mat))
        if best_gain <= 1e-9:
            break
        if rng is not None:
            ties = np.flatnonzero(gain_mat >= best_gain - 1e-12)
            flat_idx = int(ties[0]) if len(ties) == 1 else int(rng.choice(ties))
        else:
            flat_idx = int(np.argmax(gain_mat))
        pi, nj = divmod(flat_idx, len(neg))
        i, j = int(pos[pi]), int(neg[nj])
        x[i] = -1.0
        x[j] = 1.0
        Wx += -2.0 * W[:, i] + 2.0 * W[:, j]
    return x


def _solve_bisection_sdp_vectors(
    W: np.ndarray,
    rank: int,
    rng: np.random.Generator | None = None,
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
    return_iters: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """
    Deterministic Burer-Monteiro Bisection SDP solver with spectral warm start.

    The initialization uses the top-`rank` eigenvectors of the graph Laplacian `L = diag(W 1) - W`
    with deterministic sign canonicalization (largest-magnitude entry positive), so the returned
    embedding `V` is 100% invariant to `seed` and guarantees cross-seed exchangeability between
    `balance_split` and `randomization_pool`. (`rng` is accepted only for backward compatibility
    and ignored.)
    """
    del rng
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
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
    top_vecs = evecs[:, -top_k:].copy()
    for k in range(top_k):
        pivot = int(np.argmax(np.abs(top_vecs[:, k])))
        if top_vecs[pivot, k] < 0.0:
            top_vecs[:, k] = -top_vecs[:, k]

    V0 = np.zeros((n, r), dtype=np.float64)
    V0[:, :top_k] = top_vecs * np.sqrt(np.maximum(evals[-top_k:], 1e-6))
    V = project(V0, iters=16)

    def obj(X: np.ndarray) -> float:
        return 0.25 * float(np.sum(X * (L @ X)))

    cur = obj(V)
    lam_max = max(1e-9, float(evals[-1]))
    step = 1.5 / lam_max
    iters_run = 0
    for it in range(max_iter):
        iters_run = it + 1
        prev_val = cur
        G = 0.5 * (L @ V)
        G_tan = G - np.sum(G * V, axis=1, keepdims=True) * V
        accepted = False
        s_try = step
        for _ in range(8):
            Vn = project(V + s_try * G_tan, iters=10)
            vn = obj(Vn)
            if vn >= prev_val - 1e-12:
                V = Vn
                cur = vn
                if cur - prev_val >= tol * max(1.0, abs(prev_val)):
                    step = min(s_try * 1.25, 16.0 / lam_max)
                accepted = True
                break
            s_try *= 0.5
        if not accepted:
            break
        if it > 12 and abs(cur - prev_val) < tol * max(1.0, abs(prev_val)):
            break
    V_out = project(V, iters=30)
    if return_iters:
        return V_out, iters_run
    return V_out


def _pad_odd_weight_matrix(W: np.ndarray) -> np.ndarray:
    """Pad an odd-sized weight matrix with one zero-weight dummy node for exact bisection."""
    n = W.shape[0]
    if n % 2 == 0:
        return W
    W_pad = np.zeros((n + 1, n + 1), dtype=np.float64)
    W_pad[:n, :n] = W
    return W_pad


def _draw_one_split(
    W: np.ndarray,
    V: np.ndarray | None,
    rng: np.random.Generator,
    n_draws: int,
    polish: bool,
    *,
    polish_passes: int = 25,
    solver: str = "sdp",
    robustness: float = 0.0,
) -> np.ndarray:
    n = W.shape[0]
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")
    if not np.isfinite(robustness) or not (0.0 <= robustness <= 1.0):
        raise ValueError(f"robustness must be in [0.0, 1.0], got {robustness}")
    if robustness >= 1.0 - 1e-12:
        base = np.array([1.0] * (n // 2) + [-1.0] * (n // 2), dtype=np.float64)
        rng.shuffle(base)
        return base

    W_use = _apply_psd_jitter(W, robustness, rng, zero_diag=True) if robustness > 0.0 else W
    eff_passes = max(3, int(round(polish_passes * (1.0 - 0.65 * robustness)))) if robustness > 0.0 else polish_passes

    if solver == "swap":
        base = np.array([1.0] * (n // 2) + [-1.0] * (n // 2), dtype=np.float64)
        best_c = -1e30
        best_x = base
        for _ in range(n_draws):
            cand = rng.permutation(base)
            c = _cut_value(W_use, cand)
            if c > best_c:
                best_c = c
                best_x = cand
        if polish:
            best_x = _local_1swap_polish(W_use, best_x, max_passes=eff_passes, rng=rng)
        if rng.random() < 0.5:
            best_x = -best_x
        return best_x

    if solver != "sdp" or V is None:
        raise ValueError(f"Unknown solver '{solver}' (expected 'sdp' or 'swap')")

    _, rank = V.shape
    V_use = V
    if robustness > 0.0:
        V_use = V + (1.2 * robustness) * rng.standard_normal(V.shape)
        V_use = V_use - V_use.mean(axis=0, keepdims=True)
        vn = np.linalg.norm(V_use, axis=1, keepdims=True)
        V_use = V_use / np.where(vn > 1e-12, vn, 1.0)

    best_c = -1.0
    best_x = np.ones(n, dtype=np.float64)
    for _ in range(n_draws):
        s = int(rng.integers(0, n))
        u0 = V_use[s].copy()
        u0 /= max(1e-12, float(np.linalg.norm(u0)))
        mu = V_use @ u0
        mu = mu - float(np.mean(mu))
        max_abs = float(np.max(np.abs(mu)))
        if max_abs > 1.0:
            mu = mu / max_abs
        W_res = V_use - np.outer(mu, u0)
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
        x = _greedy_rebalance(W_use, x)
        c = _cut_value(W_use, x)
        if c > best_c:
            best_c = c
            best_x = x

    if polish:
        best_x = _local_1swap_polish(W_use, best_x, max_passes=eff_passes, rng=rng)
    # Global sign flip guarantees exact E[x_i] == 0 for every unit
    if rng.random() < 0.5:
        best_x = -best_x
    return best_x


def _build_block_solver_state(
    Z_block: np.ndarray,
    mode: str,
    rank: int,
    solver: str,
    rng: np.random.Generator | None = None,
    col_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Prepare padded even-sized weight matrix and optional SDP embedding for one stratum/block."""
    del rng
    n_b = Z_block.shape[0]
    is_odd = (n_b % 2) == 1
    bundle = _build_kernel_bundle(Z_block, col_weights=col_weights)
    W_raw = _select_weight_matrix(bundle, mode)
    W = _pad_odd_weight_matrix(W_raw)
    if solver == "sdp":
        V = _solve_bisection_sdp_vectors(W, rank=rank)
    elif solver == "swap":
        V = None
    else:
        raise ValueError(f"Unknown solver '{solver}' (expected 'sdp' or 'swap')")
    return W, V, is_odd


def _draw_from_block(
    W: np.ndarray,
    V: np.ndarray | None,
    is_odd: bool,
    rng: np.random.Generator,
    n_draws: int,
    polish: bool,
    polish_passes: int,
    solver: str,
    robustness: float = 0.0,
) -> np.ndarray:
    x_full = _draw_one_split(
        W,
        V,
        rng=rng,
        n_draws=n_draws,
        polish=polish,
        polish_passes=polish_passes,
        solver=solver,
        robustness=robustness,
    )
    return x_full[:-1] if is_odd else x_full


def _parse_strata(strata: np.ndarray, n: int) -> list[np.ndarray]:
    st = np.asarray(strata)
    if st.shape != (n,):
        raise ValueError(f"strata must have shape ({n},), got {st.shape}")
    labels = np.unique(st)
    return [np.where(st == lbl)[0] for lbl in labels]


def _draw_stratified_split(
    block_states: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]],
    n: int,
    rng: np.random.Generator,
    n_draws: int,
    polish: bool,
    polish_passes: int,
    solver: str,
    robustness: float = 0.0,
) -> np.ndarray:
    """
    Draw one stratified balanced 50/50 split.
    Odd-sized strata have exact |sum(x_s)| == 1; their majority signs are balanced across
    all odd strata so global |sum(x)| == n % 2 while keeping exact E[x_i] == 0.
    """
    x_out = np.empty(n, dtype=np.float64)
    odd_blocks: list[tuple[np.ndarray, np.ndarray]] = []

    for idx, W, V, is_odd in block_states:
        m = len(idx)
        if m == 1:
            x_b = np.array([1.0], dtype=np.float64)
            odd_blocks.append((idx, x_b))
        elif m == 2:
            s = 1.0 if rng.random() < 0.5 else -1.0
            x_out[idx] = np.array([s, -s], dtype=np.float64)
        elif m == 3:
            perm = rng.permutation(np.array([1.0, 1.0, -1.0], dtype=np.float64))
            odd_blocks.append((idx, perm))
        else:
            assert W is not None
            x_b = _draw_from_block(
                W, V, is_odd, rng, n_draws, polish, polish_passes, solver, robustness=robustness
            )
            if is_odd:
                if float(np.sum(x_b)) < 0.0:
                    x_b = -x_b
                odd_blocks.append((idx, x_b))
            else:
                x_out[idx] = x_b

    k_odd = len(odd_blocks)
    if k_odd > 0:
        n_pos = k_odd // 2
        if k_odd % 2 == 1 and rng.random() < 0.5:
            n_pos += 1
        signs = np.array([1.0] * n_pos + [-1.0] * (k_odd - n_pos), dtype=np.float64)
        rng.shuffle(signs)
        for sgn, (idx, x_b) in zip(signs, odd_blocks):
            x_out[idx] = sgn * x_b

    return x_out


def _allocate_strata_treat_counts(groups: list[np.ndarray], n_t_total: int, rng: np.random.Generator) -> list[int]:
    """Apportion `n_t_total` treated units across strata via largest-remainder with random tie-break."""
    n = sum(len(g) for g in groups)
    exact = [len(g) * (n_t_total / float(n)) for g in groups]
    base = [int(np.floor(v)) for v in exact]
    rem = n_t_total - sum(base)
    if rem > 0:
        fracs = np.array([e - b for e, b in zip(exact, base)], dtype=np.float64)
        # Random tie-breaking preserves exact marginal symmetry across identical-size strata
        jitter = rng.uniform(0.0, 1e-9, size=len(groups))
        order = np.argsort(-(fracs + jitter))
        for idx in order[:rem]:
            base[int(idx)] += 1
    return base


def _draw_stratified_unequal_split(
    strata_kernels: list[tuple[np.ndarray, np.ndarray | None]],
    n: int,
    n_t_total: int,
    rng: np.random.Generator,
    polish: bool,
    polish_passes: int,
    robustness: float,
) -> np.ndarray:
    """Draw one stratified unequal split with exact global treated count `n_t_total`."""
    groups = [idx for idx, _ in strata_kernels]
    counts = _allocate_strata_treat_counts(groups, n_t_total, rng)
    x_out = np.empty(n, dtype=np.float64)
    for (idx, Q_b), n_tb in zip(strata_kernels, counts):
        m = len(idx)
        if n_tb <= 0:
            x_out[idx] = -1.0
        elif n_tb >= m:
            x_out[idx] = 1.0
        elif n_tb == 1 or n_tb == m - 1 or Q_b is None:
            xb = np.array([1.0] * n_tb + [-1.0] * (m - n_tb), dtype=np.float64)
            rng.shuffle(xb)
            x_out[idx] = xb
        else:
            x_out[idx] = _draw_unequal_split(
                Q_b, n_tb, rng, polish=polish, polish_passes=polish_passes, robustness=robustness
            )
    return x_out


def balance_split(
    X: np.ndarray,
    *,
    mode: str = "hybrid",
    treat_frac: float = 0.5,
    n_draws: int = 8,
    polish: bool = True,
    polish_passes: int = 25,
    rank: int = 10,
    solver: str = "sdp",
    robustness: float = 0.0,
    weights: np.ndarray | None = None,
    impute: str | None = None,
    strata: np.ndarray | None = None,
    seed: int | None = None,
) -> SplitResult:
    """
    Compute a strictly balanced A/B assignment `x in {-1, +1}^n` minimizing covariate
    imbalance via Bisection SDP + Top-Waterfill rounding (at `treat_frac=0.5`) or symmetric
    `K`-block balanced partitioning (at unequal `treat_frac`, e.g. `0.2`, `0.1`, `0.8`).

    Parameters
    ----------
    X : array-like of shape (n, p)
        Covariate matrix with `n >= 4` (even or odd).
    mode : {"hybrid", "rbf", "mahal"}, default="hybrid"
        - "hybrid": 50/50 RBF-MMD^2 + Mahalanobis-Linear kernel (best for unadjusted DIM at p < n).
        - "rbf": pure RBF-MMD^2 kernel (best with post-experiment CUPED, outliers, or p >= n).
        - "mahal": pure Mahalanobis mean-balance kernel.
    treat_frac : float, default=0.5
        Target treatment fraction in `(0, 1)` (e.g., `0.5`, `0.2`, `0.1`, `0.8`).
        Exact treated count is `round(treat_frac * n)` (requires >= 2 units per arm).
        For unequal `treat_frac`, symmetric `K`-block partitioning preserves exact uniform
        marginal inclusion probability `P(i in T) = treat_frac` with zero outlier avoidance.
    n_draws : int, default=8
        Number of randomized rounding draws (best selected before polish, used at `treat_frac=0.5`).
    polish : bool, default=True
        Apply exact balanced 1-swap local polish after rounding.
    polish_passes : int, default=25
        Maximum 1-swap polish passes per draw.
    rank : int, default=10
        Burer-Monteiro SDP factorization rank (used when `solver="sdp"` and `treat_frac=0.5`).
    solver : {"sdp", "swap"}, default="sdp"
        - "sdp": Bisection SDP + Top-Waterfill rounding (+ optional 1-swap polish).
        - "swap": Fast random-start 1-swap polish on the same kernel matrix (zero `eigh`).
    robustness : float in [0.0, 1.0], default=0.0
        Trade-off knob analogous to Gram-Schmidt Walk's `phi`:
        - `0.0`: maximum covariate balance (lowest `MMD^2` / `D_M`).
        - `0.2..0.6`: adds per-draw PSD kernel jitter to cut worst-case adversarial variance
          `lambda_max(Cov(x))` down toward `~1.4–2.5` while retaining most of the `MMD^2` gain.
        - `1.0`: uniform random assignment (`lambda_max = 1.0`).
    weights : array-like of shape (p,) or None, default=None
        Optional non-negative feature importance weights.
    impute : {None, "median"}, default=None
        If "median", replaces NaNs with column medians and appends missingness indicators.
    strata : array-like of shape (n,) or None, default=None
        Optional hard blocking labels. Solves each stratum independently and balances odd-stratum
        remainders globally. Scales cleanly to `n = 10,000+` when blocks have size `<= 500`.
    seed : int or None
        Random seed for reproducibility.
    """
    t0 = time.perf_counter()
    if not np.isfinite(robustness) or not (0.0 <= robustness <= 1.0):
        raise ValueError(f"robustness must be in [0.0, 1.0], got {robustness}")
    Z, w_full = _prepare_covariates(X, weights=weights, impute=impute, min_n=4)
    n = Z.shape[0]
    n_t, n_c = _resolve_target_counts(n, treat_frac)
    is_50_50 = abs(treat_frac - 0.5) < 1e-12
    rng = np.random.default_rng(seed)

    if strata is None:
        bundle = _build_kernel_bundle(Z, col_weights=w_full)
        if is_50_50:
            W_raw = _select_weight_matrix(bundle, mode)
            is_odd = (n % 2) == 1
            W = _pad_odd_weight_matrix(W_raw)
            if solver == "sdp":
                V = _solve_bisection_sdp_vectors(W, rank=rank)
            elif solver == "swap":
                V = None
            else:
                raise ValueError(f"Unknown solver '{solver}' (expected 'sdp' or 'swap')")
            x = _draw_from_block(
                W, V, is_odd, rng, n_draws, polish, polish_passes, solver, robustness=robustness
            )
        else:
            Q = _select_psd_kernel(bundle, mode)
            x = _draw_unequal_split(
                Q, n_t, rng, polish=polish, polish_passes=polish_passes, robustness=robustness
            )
        metrics = balance_metrics(Z, x, treat_frac=treat_frac, _bundle=bundle)
    else:
        groups = _parse_strata(strata, n)
        if is_50_50:
            block_states: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]] = []
            for idx in groups:
                if len(idx) >= 4:
                    W_b, V_b, is_odd_b = _build_block_solver_state(
                        Z[idx], mode, rank, solver, rng, col_weights=w_full
                    )
                    block_states.append((idx, W_b, V_b, is_odd_b))
                else:
                    block_states.append((idx, None, None, (len(idx) % 2) == 1))
            x = _draw_stratified_split(
                block_states, n, rng, n_draws, polish, polish_passes, solver, robustness=robustness
            )
        else:
            strata_kernels: list[tuple[np.ndarray, np.ndarray | None]] = []
            for idx in groups:
                if len(idx) >= 4:
                    b_sub = _build_kernel_bundle(Z[idx], col_weights=w_full)
                    strata_kernels.append((idx, _select_psd_kernel(b_sub, mode)))
                else:
                    strata_kernels.append((idx, None))
            x = _draw_stratified_unequal_split(
                strata_kernels, n, n_t, rng, polish=polish, polish_passes=polish_passes, robustness=robustness
            )
        metrics = balance_metrics(Z, x, treat_frac=treat_frac, weights=w_full)

    ms = (time.perf_counter() - t0) * 1000.0
    return SplitResult(
        x=x,
        mask_treat=(x > 0),
        mask_control=(x < 0),
        metrics=metrics,
        mode=mode,
        ms=ms,
    )


def balance_multi_arm(
    X: np.ndarray,
    n_arms: int = 4,
    *,
    mode: str = "hybrid",
    n_draws: int = 8,
    polish: bool = True,
    polish_passes: int = 25,
    rank: int = 10,
    solver: str = "sdp",
    weights: np.ndarray | None = None,
    impute: str | None = None,
    seed: int | None = None,
) -> MultiArmResult:
    """
    Compute a balanced `2^k`-arm assignment via recursive Top-Waterfill bisection.

    Parameters
    ----------
    X : array-like of shape (n, p)
        Covariate matrix with `n >= 2 * n_arms`.
    n_arms : int, default=4
        Power of two >= 2 (e.g., 2, 4, 8).
    """
    if n_arms < 2 or (n_arms & (n_arms - 1)) != 0:
        raise ValueError(f"n_arms must be a power of 2 >= 2, got {n_arms}")
    t0 = time.perf_counter()
    Z, w_full = _prepare_covariates(X, weights=weights, impute=impute, min_n=2 * n_arms)
    n = Z.shape[0]
    rng = np.random.default_rng(seed)

    arms = np.zeros(n, dtype=np.int64)
    active_groups: list[tuple[int, np.ndarray]] = [(0, np.arange(n, dtype=np.int64))]
    depth = int(round(np.log2(n_arms)))
    for d in range(depth):
        next_groups: list[tuple[int, np.ndarray]] = []
        bit = 1 << (depth - 1 - d)
        for label, idx in active_groups:
            sub_seed = int(rng.integers(0, 2**31 - 1))
            if len(idx) >= 4:
                res = balance_split(
                    Z[idx],
                    mode=mode,
                    n_draws=n_draws,
                    polish=polish,
                    polish_passes=polish_passes,
                    rank=rank,
                    solver=solver,
                    weights=w_full,
                    seed=sub_seed,
                )
                x_sub = res.x
            else:
                perm = rng.permutation(len(idx))
                x_sub = np.where(perm < len(idx) // 2, 1.0, -1.0)
            left = idx[x_sub < 0]
            right = idx[x_sub > 0]
            next_groups.append((label, left))
            next_groups.append((label | bit, right))
        active_groups = next_groups

    for label, idx in active_groups:
        arms[idx] = label

    bundle = _build_kernel_bundle(Z, col_weights=w_full)
    max_dm = 0.0
    max_mmd2 = 0.0
    for a in range(n_arms):
        ma = arms == a
        na = float(np.sum(ma))
        for b in range(a + 1, n_arms):
            mb = arms == b
            nb = float(np.sum(mb))
            diff = Z[ma].mean(axis=0) - Z[mb].mean(axis=0)
            dm = float(np.sqrt(max(0.0, float(diff @ (bundle["inv_cov"] @ diff)))))
            w_vec = np.zeros(n, dtype=np.float64)
            w_vec[ma] = 1.0 / na
            w_vec[mb] = -1.0 / nb
            mmd2 = max(0.0, float(w_vec @ (bundle["K_rbf"] @ w_vec)))
            max_dm = max(max_dm, dm)
            max_mmd2 = max(max_mmd2, mmd2)

    counts = tuple(int(np.sum(arms == a)) for a in range(n_arms))
    ms = (time.perf_counter() - t0) * 1000.0
    return MultiArmResult(
        arms=arms,
        counts=counts,
        max_pairwise_dm=max_dm,
        max_pairwise_mmd2=max_mmd2,
        mode=mode,
        ms=ms,
    )

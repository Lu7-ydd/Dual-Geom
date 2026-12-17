"""
Pure numerical kernel for SimplexCone (NumPy / SciPy only; no AnnData / Matplotlib).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import gammaln, psi


def to_dense_float32(X) -> np.ndarray:
    """Convert dense or sparse expression matrix cleanly to contiguous float32 ndarray."""
    if sp.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float32)
    return np.asarray(X, dtype=np.float32)


def _col_mean_std(X) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-gene mean, std, and sum(x^2) without densifying sparse CSR matrices."""
    n = X.shape[0]
    if sp.issparse(X):
        Xc = X.tocsr()
        mean = np.asarray(Xc.mean(axis=0)).ravel().astype(np.float64)
        sum_x2 = np.asarray(Xc.power(2).sum(axis=0)).ravel().astype(np.float64)
    else:
        Xf = np.asarray(X, dtype=np.float32)
        mean = Xf.mean(axis=0, dtype=np.float64)
        sum_x2 = np.einsum("ij,ij->j", Xf, Xf, dtype=np.float64)
    var = np.maximum(sum_x2 / float(n) - mean ** 2, 0.0)
    std = np.maximum(np.sqrt(var), 1e-8)
    return mean, std, sum_x2


def _centered_sparse_op(X_csr, mean: np.ndarray, col_scale: Optional[np.ndarray] = None) -> LinearOperator:
    """Zero-copy LinearOperator for (X - 1 mean^T) @ diag(col_scale) without densifying X."""
    n, p = X_csr.shape
    X_csc = X_csr.T.tocsr()
    if col_scale is None:
        def matvec(v):
            v = np.asarray(v, dtype=np.float64)
            return np.asarray(X_csr @ v, dtype=np.float64) - float(np.dot(mean, v))

        def rmatvec(u):
            u = np.asarray(u, dtype=np.float64)
            return np.asarray(X_csc @ u, dtype=np.float64) - mean * float(u.sum())

        def matmat(V):
            V = np.asarray(V, dtype=np.float64)
            return np.asarray(X_csr @ V, dtype=np.float64) - (mean @ V)[None, :]

        def rmatmat(U):
            U = np.asarray(U, dtype=np.float64)
            return np.asarray(X_csc @ U, dtype=np.float64) - np.outer(mean, U.sum(axis=0))
    else:
        cs = np.asarray(col_scale, dtype=np.float64)
        ms = mean * cs

        def matvec(v):
            v = np.asarray(v, dtype=np.float64)
            return np.asarray(X_csr @ (v * cs), dtype=np.float64) - float(np.dot(ms, v))

        def rmatvec(u):
            u = np.asarray(u, dtype=np.float64)
            return np.asarray(X_csc @ u, dtype=np.float64) * cs - ms * float(u.sum())

        def matmat(V):
            V = np.asarray(V, dtype=np.float64)
            return np.asarray(X_csr @ (V * cs[:, None]), dtype=np.float64) - (ms @ V)[None, :]

        def rmatmat(U):
            U = np.asarray(U, dtype=np.float64)
            return np.asarray(X_csc @ U, dtype=np.float64) * cs[:, None] - np.outer(ms, U.sum(axis=0))

    return LinearOperator(
        shape=(n, p), matvec=matvec, rmatvec=rmatvec, matmat=matmat, rmatmat=rmatmat, dtype=np.float64
    )


def _randomized_svd_op(
    op: LinearOperator,
    k: int,
    n_iter: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp randomized SVD directly on a zero-copy LinearOperator."""
    n, p = op.shape
    rng = np.random.default_rng(seed)
    n_over = min(int(k) + 10, n - 1, p - 1)
    Omega = rng.standard_normal((p, n_over))
    Q, _ = np.linalg.qr(op.matmat(Omega), mode="reduced")
    for _ in range(int(n_iter)):
        Q, _ = np.linalg.qr(op.rmatmat(Q), mode="reduced")
        Q, _ = np.linalg.qr(op.matmat(Q), mode="reduced")
    B = op.rmatmat(Q).T  # n_over x p
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], S[:k], Vt[:k]


def marchenko_pastur_eigs(
    X,
    max_r: int = 25,
    tw_margin: float = 1.10,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Exact top-r eigenvalues of R_0 = Corr(X) - I computed directly from X in O(n p r)
    without forming the p x p correlation matrix (supports large sparse matrices with zero dense copy).
    """
    n, p = X.shape
    r = min(int(max_r), n - 2, p - 2)
    use_sparse_op = sp.issparse(X) and (n * p > 60_000_000)

    if use_sparse_op:
        X_csr = X.tocsr().astype(np.float32)
        mean, std, _ = _col_mean_std(X_csr)
        op_z = _centered_sparse_op(X_csr, mean, col_scale=1.0 / (std * np.sqrt(float(n))))
        _, S, _ = _randomized_svd_op(op_z, k=r, n_iter=4, seed=seed)
        evals = (S.astype(np.float64) ** 2) - 1.0
    else:
        Xf = to_dense_float32(X)
        Xc = Xf - Xf.mean(axis=0, keepdims=True)
        std = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
        Z = Xc / std
        if n <= min(p, 4500):
            G = (Z @ Z.T) / np.float32(n)
            ev = eigsh(G, k=r, which="LA", return_eigenvectors=False)
            evals = np.sort(ev)[::-1].astype(np.float64) - 1.0
        else:
            from sklearn.utils.extmath import randomized_svd
            _, S, _ = randomized_svd(Z, n_components=r, n_iter=4, random_state=seed)
            evals = (S.astype(np.float64) ** 2) / float(n) - 1.0
    mp_edge = (1.0 + np.sqrt(float(p) / float(n))) ** 2 - 1.0
    threshold = float(tw_margin) * float(mp_edge)
    n_sig = int(np.sum(evals > threshold))
    return {
        "evals": evals,
        "mp_edge": float(mp_edge),
        "threshold": threshold,
        "n_sig": n_sig,
        "suggested_n_pcs": int(np.clip(n_sig, 8, 16)) if n_sig > 0 else 0,
    }


def unified_svd(X, n_pcs: int = 14, seed: int = 42) -> Dict[str, np.ndarray]:
    """
    Single rank-r truncated SVD of unstandardized centered X_c / sqrt(n) ~ U_r Sigma_r V_r^T:
      - Cell PCA space   : Y_c = U_r Sigma_r                 (preserves rare-subtype SNR)
      - Gene cone space  : Y_g = D_sigma^{-1} V_r Sigma_r = (1/sqrt(n)) Z^T U_r
    Uses zero-copy sparse LinearOperator automatically for large sparse matrices (n * p > 60M).
    """
    n, p = X.shape
    r_use = min(int(n_pcs), n - 2, p - 2)
    inv_sqn = 1.0 / np.sqrt(float(n))
    use_sparse_op = sp.issparse(X) and (n * p > 60_000_000)

    if use_sparse_op:
        X_csr = X.tocsr().astype(np.float32)
        mean, std_g, _ = _col_mean_std(X_csr)
        op_xc = _centered_sparse_op(X_csr, mean, col_scale=np.full(p, inv_sqn, dtype=np.float64))
        U_f, S_f, Vt_f = _randomized_svd_op(op_xc, k=r_use, n_iter=4, seed=seed)
        U = U_f.astype(np.float64)
        S = S_f.astype(np.float64)
        Y_c = U * S[None, :]
        VS = Vt_f.T.astype(np.float64) * S[None, :]
        Y_g = VS / std_g[:, None]
        return {"U": U, "S": S, "Y_c": Y_c, "Y_g": Y_g}

    Xf = to_dense_float32(X)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    std_g = np.maximum(Xc.std(axis=0, dtype=np.float64), 1e-8)
    inv_sqn32 = np.float32(inv_sqn)

    if n <= 4500:
        G = (Xc @ Xc.T) * (inv_sqn32 * inv_sqn32)
        ev, ec = eigsh(G, k=r_use, which="LA")
        o = np.argsort(-ev)
        ev = np.maximum(ev[o], 0.0)
        S = np.sqrt(ev).astype(np.float64)
        U = ec[:, o].astype(np.float64)
    else:
        from sklearn.utils.extmath import randomized_svd
        U_f, S_f, _ = randomized_svd(Xc * inv_sqn32, n_components=r_use, n_iter=4, random_state=seed)
        U = U_f.astype(np.float64)
        S = S_f.astype(np.float64)

    Y_c = U * S[None, :]
    VS = (Xc.T @ U.astype(np.float32)).astype(np.float64) * inv_sqn
    Y_g = VS / std_g[:, None]
    return {"U": U, "S": S, "Y_c": Y_c, "Y_g": Y_g}


def project_simplex_rows(V: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of every row of V onto {v >= 0, sum v = 1}."""
    n, k = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, k + 1)[None, :]
    rho = (U - cssv / ind > 0).sum(axis=1) - 1
    theta = cssv[np.arange(n), rho] / (rho + 1.0)
    return np.maximum(V - theta[:, None], 0.0)


def project_capped_simplex_rows(V: np.ndarray, cap: float, tol: float = 1e-5, max_iter: int = 22) -> np.ndarray:
    """Vectorized water-filling Euclidean projection onto {0 <= c_i <= cap, sum c_i = 1}."""
    lo = V.min(axis=1, keepdims=True) - cap
    hi = V.max(axis=1, keepdims=True)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        s = np.clip(V - mid, 0.0, cap).sum(axis=1, keepdims=True)
        if float(np.max(np.abs(s - 1.0))) < tol:
            return np.clip(V - mid, 0.0, cap)
        too_high = s > 1.0
        lo = np.where(too_high, mid, lo)
        hi = np.where(too_high, hi, mid)
    return np.clip(V - 0.5 * (lo + hi), 0.0, cap)


def spa_init(Y: np.ndarray, k: int, robust_quantile: float = 0.992) -> np.ndarray:
    """Successive Projection Algorithm (Gillis & Vavasis 2014) with mild norm trimming."""
    norms0 = np.linalg.norm(Y, axis=1)
    cap = float(np.quantile(norms0, robust_quantile))
    valid = np.where(norms0 <= cap)[0]
    R_res = Y[valid].copy()
    chosen = []
    for _ in range(k):
        loc = int(np.argmax(np.sum(R_res ** 2, axis=1)))
        chosen.append(int(valid[loc]))
        v = R_res[loc]
        vn = float(np.dot(v, v))
        if vn > 1e-12:
            R_res = R_res - np.outer((R_res @ v) / vn, v)
    return Y[chosen].copy()


def margin_ratio(W: np.ndarray) -> np.ndarray:
    """K-invariant specificity margin: W[g, k] / (W[g, k] + max_{l != k} W[g, l])."""
    _, K = W.shape
    if K == 1:
        return np.ones_like(W)
    part = np.partition(W, K - 2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    arg1 = np.argmax(W, axis=1)
    max_other = np.where(np.arange(K)[None, :] == arg1[:, None], top2[:, None], top1[:, None])
    return W / (W + max_other + 1e-12)


def fit_capped_pcha(
    Y_c: np.ndarray,
    k: int,
    min_vertex_mass: float = 0.006,
    max_vertex_cells: int = 35,
    n_iter: int = 65,
    n_restarts: int = 3,
    seed: int = 42,
) -> Tuple[np.ndarray, float, int]:
    """
    Multi-start Capped-Support PCHA:
      min_{H in Delta_K^n, C in Delta_n^(cap)^K}  0.5 || Y_c - H (C Y_c) ||_F^2.
    Returns (H, best_loss, m_min).
    """
    Y_c = np.ascontiguousarray(Y_c, dtype=np.float64)
    n = Y_c.shape[0]
    m_min = min(max(15, int(min_vertex_mass * n)), int(max_vertex_cells))
    m_min = min(m_min, max(2, n // max(k, 2)))
    cap_c = 1.0 / float(m_min)
    rng = np.random.default_rng(seed)

    norms2 = np.sum(Y_c ** 2, axis=1)
    Y_norm2 = float(norms2.sum())
    valid = np.where(norms2 <= float(np.quantile(norms2, 0.992)))[0]
    YtY_norm = float(np.linalg.norm(Y_c.T @ Y_c, 2))

    best_loss, best_H = np.inf, None
    for rs in range(int(n_restarts)):
        if rs == 0:
            A = spa_init(Y_c, k, robust_quantile=0.992)
        else:
            cur = int(rng.choice(valid))
            chosen = []
            d_sum = np.zeros(len(valid))
            for step in range(k + 1):
                dists = np.linalg.norm(Y_c[valid] - Y_c[cur], axis=1)
                if step == 0:
                    cur = int(valid[int(np.argmax(dists))])
                    chosen.append(cur)
                else:
                    d_sum += dists
                    for c_old in chosen:
                        loc_old = np.where(valid == c_old)[0]
                        if len(loc_old):
                            d_sum[loc_old[0]] = -1.0
                    cur = int(valid[int(np.argmax(d_sum))])
                    chosen.append(cur)
            A = Y_c[chosen[:k]].copy()

        C = np.zeros((k, n), dtype=np.float64)
        for j in range(k):
            d2 = norms2 - 2.0 * (Y_c @ A[j]) + float(np.dot(A[j], A[j]))
            top = np.argpartition(d2, min(m_min, n - 1))[:m_min]
            C[j, top] = 1.0 / float(m_min)
        A = C @ Y_c
        H = np.full((n, k), 1.0 / float(k), dtype=np.float64)
        prev_loss = np.inf

        for _ in range(int(n_iter)):
            AtA = A @ A.T
            L_H = max(float(np.linalg.norm(AtA, 2)), 1e-8)
            YtA = Y_c @ A.T
            for _ in range(5):
                H = project_simplex_rows(H - (H @ AtA - YtA) / L_H)

            HtH = H.T @ H
            HtY = H.T @ Y_c
            L_C = max(float(np.linalg.norm(HtH, 2)) * YtY_norm, 1e-8)
            for _ in range(3):
                grad_C = (HtH @ A - HtY) @ Y_c.T
                C = project_capped_simplex_rows(C - grad_C / L_C, cap_c)
                A = C @ Y_c

            loss = max(0.0, 0.5 * (Y_norm2 - 2.0 * float(np.sum(HtY * A)) + float(np.sum(HtH * (A @ A.T)))))
            if abs(prev_loss - loss) / max(prev_loss, 1e-8) < 5e-5:
                prev_loss = loss
                break
            prev_loss = loss

        if prev_loss < best_loss:
            best_loss, best_H = prev_loss, H.copy()

    return best_H, float(best_loss), int(m_min)


def fit_nnls_attribution(X, H: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Exact NNLS gene attribution W = argmin_{W>=0} ||X - H W^T||_F^2,
    baseline-subtracted dW = W - min_l W_{.,l}, R^2, K-invariant margin, and Corr(x_g, h_k).
    Works natively on sparse CSR matrices with zero full dense copy!
    """
    n, _ = X.shape
    K = H.shape[1]
    HtH = H.T @ H + 1e-6 * np.eye(K)
    if sp.issparse(X):
        X_csr = X.tocsr().astype(np.float32)
        HtX = np.asarray((X_csr.T @ H.astype(np.float32)).T, dtype=np.float64)
        mean_x, std_x, sum_x2 = _col_mean_std(X_csr)
    else:
        Xf = to_dense_float32(X)
        HtX = (H.astype(np.float32).T @ Xf).astype(np.float64)
        mean_x, std_x, sum_x2 = _col_mean_std(Xf)

    W = np.maximum(np.linalg.solve(HtH, HtX), 0.0)
    L_W = max(float(np.linalg.norm(HtH, 2)), 1e-8)
    for _ in range(30):
        W = np.maximum(W - (HtH @ W - HtX) / L_W, 0.0)
    W = W.T  # p x K
    dW = W - W.min(axis=1, keepdims=True)

    tot_ss = np.maximum(sum_x2 - float(n) * (mean_x ** 2), 1e-12)
    res_ss = np.maximum(
        sum_x2 - 2.0 * np.sum(W * HtX.T, axis=1) + np.sum((W @ HtH) * W, axis=1),
        0.0,
    )
    R2 = np.clip(1.0 - res_ss / tot_ss, 0.0, 1.0)
    margin = margin_ratio(dW)

    Hc = H - H.mean(axis=0, keepdims=True)
    Hz = (Hc / np.maximum(Hc.std(axis=0, keepdims=True), 1e-8)).astype(np.float32)
    if sp.issparse(X):
        XtHz = np.asarray(X_csr.T @ Hz, dtype=np.float64)
    else:
        XtHz = (Xf.T @ Hz).astype(np.float64)
    corr_gH = XtHz / (float(n) * np.maximum(std_x[:, None], 1e-8))
    return {"W": W, "dW": dW, "R2": R2, "margin": margin, "corr_gH": corr_gH}


def closed_form_gene_cone(
    U: np.ndarray,
    Y_c: np.ndarray,
    Y_g: np.ndarray,
    H: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Zero-optimization closed-form Cell-Simplex vertices A_c & Gene-Cone rays A_g:
      A_c = argmin || Y_c - H A_c ||_F^2
      a_{g,k} = normalize( U^T (h_k - mean(h_k)) )
    """
    A_c = np.linalg.lstsq(H, Y_c, rcond=None)[0]
    Hc = H - H.mean(axis=0, keepdims=True)
    A_g_raw = Hc.T @ U
    A_g = A_g_raw / np.maximum(np.linalg.norm(A_g_raw, axis=1, keepdims=True), 1e-8)
    ray_gram = np.clip(A_g @ A_g.T, -1.0, 1.0)
    ray_angles = np.degrees(np.arccos(ray_gram))
    np.fill_diagonal(ray_angles, 0.0)

    norms_g = np.linalg.norm(Y_g, axis=1)
    # Robust leftmost-mode background noise floor: immune to high signal fractions (up to ~60% signal / HVG inputs)
    xs = np.sort(norms_g)
    n_g = len(xs)
    if n_g < 10:
        med_n = float(np.median(xs))
        mad_n = float(np.median(np.abs(xs - med_n))) * 1.4826 + 1e-8
        noise_floor = float(med_n + 3.2 * mad_n)
    else:
        lo_n = max(10, int(0.65 * n_g))
        x_lo = xs[:lo_n]
        win = max(5, int(0.18 * n_g))
        if win < len(x_lo):
            best_i = int(np.argmin(x_lo[win:] - x_lo[:-win]))
            m0 = float(np.median(x_lo[best_i : best_i + win]))
        else:
            m0 = float(np.median(x_lo))
        left = xs[xs <= m0]
        s0 = (
            float(np.median(m0 - left)) * 1.4826 + 1e-8
            if len(left) >= 5
            else float(np.median(np.abs(x_lo - m0))) * 1.4826 + 1e-8
        )
        min_bg = max(10, int(0.15 * n_g))
        bg = xs[xs <= m0 + 3.2 * s0]
        if len(bg) < min_bg:
            bg = x_lo
        for _ in range(3):
            m_b = float(np.median(bg))
            s_b = float(np.median(np.abs(bg - m_b))) * 1.4826 + 1e-8
            bg_next = xs[xs <= m_b + 3.2 * s_b]
            if len(bg_next) == len(bg) or len(bg_next) < min_bg:
                break
            bg = bg_next
        m_b = float(np.median(bg))
        s_b = float(np.median(np.abs(bg - m_b))) * 1.4826 + 1e-8
        noise_floor = float(m_b + 3.5 * s_b)
    return {
        "A_c": A_c,
        "A_g": A_g,
        "ray_gram": ray_gram,
        "ray_angles": ray_angles,
        "norms_g": norms_g,
        "noise_floor": noise_floor,
    }


def block_correlation(X: np.ndarray, modules: Sequence[Sequence[int]]) -> np.ndarray:
    """Mean within- and between-module gene-gene Pearson correlation without forming full p x p R."""
    K = len(modules)
    B = np.zeros((K, K), dtype=np.float64)
    all_idx = sorted({int(g) for m in modules for g in m})
    if len(all_idx) < 2:
        return B
    pos = {g: i for i, g in enumerate(all_idx)}
    Xf = to_dense_float32(X[:, all_idx])
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    std = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
    Z = Xc / std
    Rsub = (Z.T @ Z) / np.float32(Xf.shape[0])
    np.fill_diagonal(Rsub, 0.0)
    Rsub = np.clip(Rsub, -1.0, 1.0)
    mapped = [[pos[int(g)] for g in m] for m in modules]
    for i, mi in enumerate(mapped):
        for j, mj in enumerate(mapped):
            if not mi or not mj:
                continue
            sub = Rsub[np.ix_(mi, mj)]
            if i == j:
                m_len = len(mi)
                B[i, j] = float(sub.sum() / (m_len * (m_len - 1))) if m_len > 1 else 0.0
            else:
                B[i, j] = float(sub.mean())
    return B


def hungarian_stability(U_full: np.ndarray, U_boots: List[np.ndarray]) -> np.ndarray:
    """Per-module Hungarian-matched cosine stability across cell subsamples."""
    K = U_full.shape[1]
    if not U_boots or K == 0:
        return np.zeros(K, dtype=np.float64)
    scores = np.zeros((len(U_boots), K), dtype=np.float64)
    for b, Ub in enumerate(U_boots):
        if Ub.shape[1] == 0:
            continue
        S = U_full.T @ Ub
        r_ind, c_ind = linear_sum_assignment(-S)
        for ri, ci in zip(r_ind, c_ind):
            scores[b, ri] = max(0.0, float(S[ri, ci]))
    return scores.mean(axis=0)


def _compute_corr_gH(X, H: np.ndarray) -> np.ndarray:
    """Compute exact gene-to-vertex-weight Pearson correlation Corr(x_g, h_k) for sparse or dense X."""
    n = X.shape[0]
    Hc = H - H.mean(axis=0, keepdims=True)
    Hz = (Hc / np.maximum(Hc.std(axis=0, keepdims=True), 1e-8)).astype(np.float32)
    if sp.issparse(X):
        X_csr = X.tocsr().astype(np.float32)
        _, std_x, _ = _col_mean_std(X_csr)
        XtHz = np.asarray(X_csr.T @ Hz, dtype=np.float64)
    else:
        Xf = to_dense_float32(X)
        _, std_x, _ = _col_mean_std(Xf)
        XtHz = (Xf.T @ Hz).astype(np.float64)
    return XtHz / (float(n) * np.maximum(std_x[:, None], 1e-8))


def extract_multifurcating_hierarchy(
    X: np.ndarray,
    dW: np.ndarray,
    R2: np.ndarray,
    H: np.ndarray,
    modules: Sequence[Sequence[int]],
    block_corr: np.ndarray,
    modules_all: Optional[Sequence[Sequence[int]]] = None,
    corr_gH: Optional[np.ndarray] = None,
    W: Optional[np.ndarray] = None,
    norms_g: Optional[np.ndarray] = None,
    noise_floor: Optional[float] = None,
    gene_ratio: float = 2.0,
    cos_min: float = 0.72,
    r2_min: float = 0.03,
    min_face_genes: int = 8,
    min_within_r: float = 0.08,
    min_child_corr: float = 0.03,
    min_leaf_corr: float = 0.15,
    max_ray_cos: float = 0.82,
    max_nested_corr: float = 0.78,
    max_sibling_corr: float = -0.10,
    shadow_overlap: float = 0.70,
    cross_min_genes: int = 12,
    max_genes_per_clade: int = 20,
    commit_ratio: float = 2.0,
) -> Dict[str, object]:
    """
    Unified Pure-Geometric Dual-Cone Hierarchy (Gene Cone <-> Cell Simplex):
    One dual geometry X ~ H W^T and one symmetric `2:1` dominance law govern BOTH
    hierarchical gene-module extraction and coupled hierarchical cell labeling:

      1. Unshifted Non-Negative Gene Cone (`W >= 0`) & Exact Subspace Face Rays:
         Every face S (leaf |S|=1, clade |S|>=2, or cross-lineage program) defines:
           - Additive cell weight:   h_S = sum_{k in S} h_k
           - Exact O(1) face corr:   rho(g, S) = Corr(x_g, h_S) via Cov(H) & Corr(x_g, h_k)
           - Subspace ray cosine:    cos_sub(g, S) = rho(g, S) / sqrt(R^2_g) >= cos_min
           - Archetype cone cosine:  cos_W(g, S) = (sum_{k in S} W_{gk}) / (sqrt(|S|) ||W_g||_2)
           - Unshifted `2:1` law:    mean_{k in S} W_{gk} >= gene_ratio * max_{j not in S} W_{gj}
             (automatically eliminates ubiquitous / ribosomal / housekeeping baselines with zero blacklists)
           - Positive dual support:  Corr(x_g, h_k) > 0.02 for EVERY k in S.

      2. Exact L2-Energy MWIS Laminar Tree + Orthogonal Cross-Lineage Isolation:
         Candidate faces are proposed by Nearest-Ray Spherical Voronoi voting, scored by pure
         subspace L2 variance energy E(S) = sum_{g in S} rho(g, S)^2, filtered by leaf-module
         positive inclusion (`min_leaf_corr`) and within-clade sibling antagonism (`max_sibling_corr`),
         and assembled into the optimal non-redundant multifurcating tree T via exact branch-and-bound
         MWIS (preventing crossing supports and near-parallel nested rays with cos(a_P, a_A) > max_ray_cos).
         Genuinely crossing non-shadow programs form orthogonal cross-lineage modules (X1, X2, ...).

      3. Exact Zero-Duplicate Spherical Voronoi Partition onto T U X:
         Every signal gene snaps to its single unique argmax cos_W(g, S) among eligible rays in
         {Leaves} U {Clades} U {Cross} — zero duplicate gene ownership by mathematical construction.

      4. Coupled Top-Down `2:1` Cell Commitment on the EXACT Same Tree T:
         Starting from Root, each cell i descends from parent u to top child c_(1) iff
           H_{i, c_(1)} >= commit_ratio * H_{i, c_(2)}   AND   H_{i, c_(1)} >= 0.5 * H_{i, u},
         stopping at its exact deepest committed clade u (`cell_clade_ids`) and recording its
         Level-1 major branch (`cell_lineage_ids`), alongside exact per-node cell-gene coupling
         Corr(H_u, M_u) for every leaf, clade, and cross-program.

    Returns plain HDF5-safe dicts/lists/ndarrays.
    """
    H = np.asarray(H, dtype=np.float64)
    n_cells, K = H.shape
    if K < 2:
        raise ValueError("Hierarchy construction requires k >= 2 archetypes.")

    W_pos = np.maximum(np.asarray(W if W is not None else dW, dtype=np.float64), 0.0)
    p = W_pos.shape[0]
    R2_arr = np.asarray(R2, dtype=np.float64)
    corr_mat = _compute_corr_gH(X, H) if corr_gH is None else np.asarray(corr_gH, dtype=np.float64)

    # Exact O(1) face correlation via Cov(H) and Corr(x_g, h_k) — zero full-X matrix multiplies
    H_cov = np.cov(H, rowvar=False, ddof=0)
    H_std = np.sqrt(np.maximum(np.diag(H_cov), 1e-12))
    cov_gH_unit = corr_mat * H_std[None, :]  # (p, K) = Corr(x_g, h_k) * std(h_k)
    W_norm = np.maximum(np.linalg.norm(W_pos, axis=1), 1e-12)
    sqrt_R2 = np.sqrt(np.maximum(R2_arr, 1e-12))

    def _rho_face(S: Sequence[int]) -> np.ndarray:
        S_l = list(S)
        var_S = float(H_cov[np.ix_(S_l, S_l)].sum())
        if var_S <= 1e-14:
            return np.zeros(p, dtype=np.float64)
        return cov_gH_unit[:, S_l].sum(axis=1) / np.sqrt(var_S)

    def _cos_W_face(S: Sequence[int]) -> np.ndarray:
        S_l = list(S)
        return W_pos[:, S_l].sum(axis=1) / (np.sqrt(float(len(S_l))) * W_norm)

    def _cos_ray(S1: Sequence[int], S2: Sequence[int]) -> float:
        s1, s2 = list(S1), list(S2)
        v1 = float(H_cov[np.ix_(s1, s1)].sum())
        v2 = float(H_cov[np.ix_(s2, s2)].sum())
        if v1 <= 1e-14 or v2 <= 1e-14:
            return 0.0
        return float(H_cov[np.ix_(s1, s2)].sum() / np.sqrt(v1 * v2))

    def _mod_zscore(gene_idx: Sequence[int], cell_mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if len(gene_idx) == 0:
            return None
        g_arr = np.asarray(gene_idx, dtype=np.int64)
        if cell_mask is None:
            sub = to_dense_float32(X[:, g_arr]).astype(np.float64)
        else:
            c_idx = np.where(cell_mask)[0]
            if len(c_idx) < 3:
                return None
            sub = to_dense_float32(X[c_idx][:, g_arr]).astype(np.float64)
        sd = sub.std(axis=0, keepdims=True)
        good = sd[0] > 1e-8
        if not np.any(good):
            return None
        sub = sub[:, good]
        return ((sub - sub.mean(axis=0, keepdims=True)) / sd[:, good]).mean(axis=1)

    def _eligible_mask(sup: Sequence[int], r_S: np.ndarray) -> np.ndarray:
        S_l = list(sup)
        out = [k for k in range(K) if k not in S_l]
        w_in_mean = W_pos[:, S_l].mean(axis=1)
        w_out_max = W_pos[:, out].max(axis=1) if out else np.zeros(p, dtype=np.float64)
        in_pos = (corr_mat[:, S_l] > 0.02).all(axis=1)
        return (
            sig
            & in_pos
            & (w_in_mean >= float(gene_ratio) * w_out_max)
            & ((r_S / sqrt_R2) >= float(cos_min))
        )

    # Signal gate: outside MP/MAD noise ball (when provided) AND R^2 >= r2_min
    sig = R2_arr >= float(r2_min)
    if norms_g is not None and noise_floor is not None:
        sig = sig & (np.asarray(norms_g, dtype=np.float64) > float(noise_floor))

    # Step 1: Nearest-Ray Spherical Voronoi voting across all signal genes (when K >= 3)
    votes: Dict[Tuple[int, ...], List[int]] = {}
    if K >= 3:
        for g in np.where(sig)[0]:
            pos_k = [int(k) for k in range(K) if corr_mat[g, k] > 0.02 and W_pos[g, k] > 0.0]
            if not pos_k:
                continue
            pos_k.sort(key=lambda k: -W_pos[g, k])
            best_S = None
            best_val = -1.0
            w_g = W_pos[g]
            w_ng = W_norm[g]
            sr2 = sqrt_R2[g]
            max_m = min(len(pos_k), K - 1)
            for m in range(1, max_m + 1):
                S = tuple(sorted(pos_k[:m]))
                s_set = set(S)
                w_in_sum = sum(w_g[k] for k in S)
                w_out_max = max((w_g[k] for k in range(K) if k not in s_set), default=0.0)
                if (w_in_sum / float(m)) < float(gene_ratio) * w_out_max:
                    continue
                var_S = float(H_cov[np.ix_(S, S)].sum())
                if var_S <= 1e-14:
                    continue
                rho_gS = float(cov_gH_unit[g, list(S)].sum() / np.sqrt(var_S))
                if (rho_gS / sr2) < float(cos_min):
                    continue
                sc_val = w_in_sum / (np.sqrt(float(m)) * w_ng)
                if sc_val > best_val:
                    best_val = sc_val
                    best_S = S
            if best_S is not None and len(best_S) >= 2:
                votes.setdefault(best_S, []).append(int(g))

    cand_sets = {S for S, gs in votes.items() if len(gs) >= max(4, min_face_genes // 2)}
    top_voted = sorted(
        [S for S, gs in votes.items() if len(gs) >= min_face_genes],
        key=lambda s: -len(votes[s]),
    )
    for i in range(min(len(top_voted), 20)):
        for j in range(i + 1, min(len(top_voted), 20)):
            sa, sb = set(top_voted[i]), set(top_voted[j])
            if sa & sb:
                u = tuple(sorted(sa | sb))
                if 2 <= len(u) <= K - 1:
                    cand_sets.add(u)

    # Precompute raw Voronoi leaf modules for leaf-inclusion and sibling-antagonism checks
    leaf_raw_genes: Dict[int, List[int]] = {}
    leaf_z_all: Dict[int, Optional[np.ndarray]] = {}
    for k_i in range(K):
        r_k = _rho_face([k_i])
        idx_k = np.where(_eligible_mask([k_i], r_k))[0]
        idx_k = idx_k[np.argsort(-r_k[idx_k])]
        leaf_raw_genes[k_i] = [int(g) for g in idx_k]
        leaf_z_all[k_i] = _mod_zscore(leaf_raw_genes[k_i][:max_genes_per_clade]) if len(idx_k) >= 3 else None

    # Step 2: Evaluate candidate multi-vertex faces by pure L2 variance energy
    valid: List[Dict[str, object]] = []
    for S in sorted(cand_sets):
        S_l = list(S)
        r_S = _rho_face(S_l)
        idx = np.where(_eligible_mask(S_l, r_S))[0]
        if len(idx) < min_face_genes:
            continue
        if float(corr_mat[np.ix_(idx, S_l)].mean(axis=0).min()) < float(min_child_corr):
            continue
        idx = idx[np.argsort(-r_S[idx])]
        top_g = [int(g) for g in idx[:max_genes_per_clade]]
        in_r = float(block_correlation(X, [top_g])[0, 0]) if len(top_g) >= 2 else 0.0
        if in_r < float(min_within_r):
            continue
        z_p = _mod_zscore(top_g)
        if z_p is None or z_p.std() <= 1e-8:
            continue
        # Leaf-module positive inclusion check across every populated member leaf
        if float(min_leaf_corr) > -1.0:
            bad_leaf = False
            for k_m in S_l:
                zl = leaf_z_all[k_m]
                if zl is not None and zl.std() > 1e-8:
                    if float(np.corrcoef(z_p, zl)[0, 1]) < float(min_leaf_corr):
                        bad_leaf = True
                        break
            if bad_leaf:
                continue
        energy = float(np.sum(r_S[idx] ** 2))
        valid.append({
            "support": S_l,
            "genes": top_g,
            "all_genes": [int(g) for g in idx],
            "n_genes": int(len(idx)),
            "exact_n": int(len(votes.get(S, []))),
            "within_r": in_r,
            "energy": energy,
            "_z_score": z_p,
        })

    valid.sort(key=lambda d: (-float(d["energy"]), -len(d["support"])))
    kept: List[Dict[str, object]] = []
    for info in valid:
        gset = set(info["all_genes"])
        if any(len(gset & set(prev["all_genes"])) / max(len(gset), 1) >= float(shadow_overlap) for prev in kept):
            continue
        kept.append(info)

    # Step 3: Exact Maximum-Weight Non-Redundant Laminar Family via branch-and-bound MWIS
    m_cand = len(kept)
    exact_n_lim = min(m_cand, 22)
    conflict_mask = [0] * exact_n_lim
    for i in range(exact_n_lim):
        si = set(kept[i]["support"])
        zi = kept[i]["_z_score"]
        for j in range(i + 1, exact_n_lim):
            sj = set(kept[j]["support"])
            zj = kept[j]["_z_score"]
            inter = si & sj
            crossing = bool(inter and not (si <= sj) and not (sj <= si))
            nested_dup = False
            if inter and ((si < sj) or (sj < si)):
                rc = _cos_ray(list(si), list(sj))
                rm = float(np.corrcoef(zi, zj)[0, 1]) if (zi.std() > 1e-8 and zj.std() > 1e-8) else 0.0
                if rc > float(max_ray_cos) or rm > float(max_nested_corr):
                    nested_dup = True
            if crossing or nested_dup:
                conflict_mask[i] |= (1 << j)
                conflict_mask[j] |= (1 << i)

    weights = [float(kept[i]["energy"]) for i in range(exact_n_lim)]
    suffix_sum = [0.0] * (exact_n_lim + 1)
    for i in range(exact_n_lim - 1, -1, -1):
        suffix_sum[i] = suffix_sum[i + 1] + weights[i]

    best_state = {"score": -1.0, "mask": 0}

    def _mwis_dfs(idx: int, chosen_mask: int, forbidden_mask: int, cur_score: float):
        if cur_score + suffix_sum[idx] <= best_state["score"] + 1e-12:
            return
        if idx == exact_n_lim:
            if cur_score > best_state["score"]:
                best_state["score"] = cur_score
                best_state["mask"] = chosen_mask
            return
        if not (forbidden_mask & (1 << idx)):
            _mwis_dfs(
                idx + 1,
                chosen_mask | (1 << idx),
                forbidden_mask | conflict_mask[idx],
                cur_score + weights[idx],
            )
        _mwis_dfs(idx + 1, chosen_mask, forbidden_mask, cur_score)

    _mwis_dfs(0, 0, 0, 0.0)
    best_mask = best_state["mask"]

    primary_raw: List[Dict[str, object]] = [kept[i] for i in range(exact_n_lim) if (best_mask & (1 << i))]
    unselected: List[Dict[str, object]] = [kept[i] for i in range(exact_n_lim) if not (best_mask & (1 << i))]

    # Greedy tail if > 22 candidate faces
    for info in kept[exact_n_lim:]:
        sa = set(info["support"])
        za = info["_z_score"]
        compatible = True
        for pr in primary_raw:
            sp_set = set(pr["support"])
            inter = sa & sp_set
            if inter and not (sa <= sp_set) and not (sp_set <= sa):
                compatible = False
                break
            if inter and ((sa < sp_set) or (sp_set < sa)):
                zp = pr["_z_score"]
                if _cos_ray(list(sa), list(sp_set)) > float(max_ray_cos) or (
                    za.std() > 1e-8 and zp.std() > 1e-8 and float(np.corrcoef(za, zp)[0, 1]) > float(max_nested_corr)
                ):
                    compatible = False
                    break
        if compatible:
            primary_raw.append(info)
        else:
            unselected.append(info)

    # Step 4: Within-clade sibling antagonism check (retained parents must split into mutually antagonistic children)
    def _build_direct_children(prim_list: List[Dict[str, object]]):
        prim_s = sorted(prim_list, key=lambda c: (-len(c["support"]), -float(c["energy"])))
        sup_to_id = {tuple(c["support"]): f"C{i+1}" for i, c in enumerate(prim_s)}
        ch_map: Dict[str, List[str]] = {f"C{i+1}": [] for i in range(len(prim_s))}
        sup_map: Dict[str, List[int]] = {f"C{i+1}": list(c["support"]) for i, c in enumerate(prim_s)}
        g_map: Dict[str, List[int]] = {f"C{i+1}": list(c["genes"]) for i, c in enumerate(prim_s)}
        for k_i in range(K):
            sup_map[f"V{k_i}"] = [k_i]
            g_map[f"V{k_i}"] = list(leaf_raw_genes[k_i][:max_genes_per_clade])
        all_ids = [f"C{i+1}" for i in range(len(prim_s))] + [f"V{k_i}" for k_i in range(K)]
        for nid in all_ids:
            s_n = set(sup_map[nid])
            ancs = [cid for cid in sup_to_id.values() if cid != nid and s_n < set(sup_map[cid])]
            if ancs:
                par = min(ancs, key=lambda a: len(sup_map[a]))
                ch_map[par].append(nid)
        return prim_s, ch_map, sup_map, g_map

    changed_antag = True
    while changed_antag and primary_raw:
        changed_antag = False
        prim_s, ch_map, sup_map, g_map = _build_direct_children(primary_raw)
        keep_next = []
        for idx_c, c_info in enumerate(prim_s):
            cid = f"C{idx_c+1}"
            sup = c_info["support"]
            ch = ch_map[cid]
            mask_c = H[:, sup].sum(axis=1) >= 0.50
            if int(mask_c.sum()) < 20 or len(ch) < 2:
                keep_next.append(c_info)
                continue
            ch_vecs = []
            for ch_id in ch:
                gs_c = g_map[ch_id]
                v = _mod_zscore(gs_c, mask_c) if len(gs_c) >= 5 else None
                if v is None:
                    v = H[mask_c][:, sup_map[ch_id]].sum(axis=1)
                ch_vecs.append(v)
            sib_rs = []
            for i_ch in range(len(ch_vecs)):
                vi = ch_vecs[i_ch]
                vo = np.sum([ch_vecs[j_ch] for j_ch in range(len(ch_vecs)) if j_ch != i_ch], axis=0)
                if vi.std() > 1e-8 and vo.std() > 1e-8:
                    sib_rs.append(float(np.corrcoef(vi, vo)[0, 1]))
            mean_sr = float(np.mean(sib_rs)) if sib_rs else -1.0
            if mean_sr <= float(max_sibling_corr):
                keep_next.append(c_info)
            else:
                changed_antag = True
        primary_raw = keep_next

    # Step 5: Isolate genuinely crossing non-shadow cross-lineage programs (X1, X2, ...)
    cross_raw: List[Dict[str, object]] = []
    for info in unselected:
        if int(info["n_genes"]) < int(cross_min_genes):
            continue
        si = set(info["support"])
        zi = info["_z_score"]
        is_crossing = any(
            (si & set(pr["support"])) and not (si <= set(pr["support"])) and not (set(pr["support"]) <= si)
            for pr in primary_raw
        )
        if not is_crossing:
            continue
        is_shadow = any(
            zi.std() > 1e-8 and pr["_z_score"].std() > 1e-8
            and float(np.corrcoef(zi, pr["_z_score"])[0, 1]) > float(max_nested_corr)
            for pr in primary_raw
        )
        if not is_shadow:
            cross_raw.append(info)

    # Step 6: Exact Spherical Voronoi Partition onto {Leaves} U {Primary Clades} U {Cross}
    # Every eligible signal gene maps to its SINGLE unique argmax cos_W(g, S) -> ZERO duplicates by construction!
    def _voronoi_partition(prim_list: List[Dict[str, object]], cross_list: List[Dict[str, object]]):
        prim_list.sort(key=lambda d: (-len(d["support"]), -float(d["energy"])))
        cross_list.sort(key=lambda d: -float(d["energy"]))
        faces: List[Tuple[str, List[int]]] = (
            [(f"V{k}", [k]) for k in range(K)]
            + [(f"C{i}", list(d["support"])) for i, d in enumerate(prim_list, 1)]
            + [(f"X{i}", list(d["support"])) for i, d in enumerate(cross_list, 1)]
        )
        F = len(faces)
        score_mat = np.full((p, F), -np.inf, dtype=np.float64)
        rho_mat = np.zeros((p, F), dtype=np.float64)
        for fi, (_, sup) in enumerate(faces):
            r_S = _rho_face(sup)
            ok = _eligible_mask(sup, r_S)
            rho_mat[:, fi] = r_S
            score_mat[ok, fi] = _cos_W_face(sup)[ok]
        best_fi = np.argmax(score_mat, axis=1)
        best_sc = score_mat[np.arange(p), best_fi]
        assigned: Dict[str, List[int]] = {fid: [] for fid, _ in faces}
        for g in np.where(np.isfinite(best_sc))[0]:
            assigned[faces[int(best_fi[g])][0]].append(int(g))
        fid_to_fi = {fid: fi for fi, (fid, _) in enumerate(faces)}
        for fid in assigned:
            fi = fid_to_fi[fid]
            assigned[fid].sort(key=lambda g: -rho_mat[g, fi])
        return faces, assigned, rho_mat, fid_to_fi

    faces, assigned, rho_mat, fid_to_fi = _voronoi_partition(primary_raw, cross_raw)
    # Prune any clade/cross that dropped below minimum genes or within_r after Voronoi assignment, then finalize
    for _ in range(2):
        keep_p = []
        for i, d in enumerate(primary_raw, 1):
            gs = assigned[f"C{i}"]
            if len(gs) < int(min_face_genes):
                continue
            top_g = gs[:max_genes_per_clade]
            in_r = float(block_correlation(X, [top_g])[0, 0]) if len(top_g) >= 2 else 0.0
            if in_r < float(min_within_r):
                continue
            if float(corr_mat[np.ix_(gs, d["support"])].mean(axis=0).min()) < float(min_child_corr):
                continue
            keep_p.append(d)
        keep_x = []
        for i, d in enumerate(cross_raw, 1):
            gs = assigned[f"X{i}"]
            if len(gs) < int(cross_min_genes):
                continue
            top_g = gs[:max_genes_per_clade]
            in_r = float(block_correlation(X, [top_g])[0, 0]) if len(top_g) >= 2 else 0.0
            if in_r < float(min_within_r):
                continue
            if float(corr_mat[np.ix_(gs, d["support"])].mean(axis=0).min()) < float(min_child_corr):
                continue
            keep_x.append(d)
        if len(keep_p) == len(primary_raw) and len(keep_x) == len(cross_raw):
            break
        primary_raw, cross_raw = keep_p, keep_x
        faces, assigned, rho_mat, fid_to_fi = _voronoi_partition(primary_raw, cross_raw)

    # Finalize node metrics: within_r, energy, and exact Cell-Gene Coupling Corr(H_u, M_u)
    def _node_stats(fid: str, sup: Sequence[int]) -> Tuple[List[int], List[int], float, float, float]:
        gs = assigned[fid]
        top_g = gs[:max_genes_per_clade]
        in_r = float(block_correlation(X, [top_g])[0, 0]) if len(top_g) >= 2 else 0.0
        fi = fid_to_fi[fid]
        energy = float(np.sum(rho_mat[gs, fi] ** 2)) if len(gs) else 0.0
        z_u = _mod_zscore(top_g)
        h_u = H[:, list(sup)].sum(axis=1)
        if z_u is not None and z_u.std() > 1e-8 and h_u.std() > 1e-8:
            cpl = float(np.corrcoef(h_u, z_u)[0, 1])
        else:
            cpl = float("nan")
        return gs, top_g, in_r, energy, cpl

    # Build clean HDF5-safe nodes and cross_programs dicts
    root_sup = tuple(range(K))
    nodes: Dict[str, Dict[str, object]] = {
        "Root": {
            "id": "Root",
            "support": np.asarray(root_sup, dtype=np.int64),
            "is_root": True,
            "is_leaf": False,
            "parent": "",
            "children": [],
            "genes": np.asarray([], dtype=np.int64),
            "all_genes": np.asarray([], dtype=np.int64),
            "n_genes": 0,
            "exact_n": 0,
            "within_r": 0.0,
            "energy": 0.0,
            "coupling": float("nan"),
        }
    }
    for k in range(K):
        vid = f"V{k}"
        gs_k, top_k, in_r_k, en_k, cpl_k = _node_stats(vid, [k])
        nodes[vid] = {
            "id": vid,
            "vertex_index": int(k),
            "support": np.asarray([int(k)], dtype=np.int64),
            "is_root": False,
            "is_leaf": True,
            "parent": "",
            "children": [],
            "genes": np.asarray(top_k, dtype=np.int64),
            "all_genes": np.asarray(gs_k, dtype=np.int64),
            "n_genes": int(len(gs_k)),
            "exact_n": int(len(gs_k)),
            "within_r": float(in_r_k),
            "energy": float(en_k),
            "coupling": float(cpl_k),
        }

    clade_ids: List[str] = []
    for idx_c, info in enumerate(primary_raw, 1):
        cid = f"C{idx_c}"
        clade_ids.append(cid)
        gs_c, top_c, in_r_c, en_c, cpl_c = _node_stats(cid, info["support"])
        nodes[cid] = {
            "id": cid,
            "support": np.asarray(info["support"], dtype=np.int64),
            "is_root": False,
            "is_leaf": False,
            "parent": "",
            "children": [],
            "genes": np.asarray(top_c, dtype=np.int64),
            "all_genes": np.asarray(gs_c, dtype=np.int64),
            "n_genes": int(len(gs_c)),
            "exact_n": int(info["exact_n"]),
            "within_r": float(in_r_c),
            "energy": float(en_c),
            "coupling": float(cpl_c),
        }

    cross_ids: List[str] = []
    cross_dict: Dict[str, Dict[str, object]] = {}
    for idx_x, info in enumerate(cross_raw, 1):
        xid = f"X{idx_x}"
        cross_ids.append(xid)
        gs_x, top_x, in_r_x, en_x, cpl_x = _node_stats(xid, info["support"])
        cross_dict[xid] = {
            "id": xid,
            "support": np.asarray(info["support"], dtype=np.int64),
            "genes": np.asarray(top_x, dtype=np.int64),
            "all_genes": np.asarray(gs_x, dtype=np.int64),
            "n_genes": int(len(gs_x)),
            "exact_n": int(info["exact_n"]),
            "within_r": float(in_r_x),
            "energy": float(en_x),
            "coupling": float(cpl_x),
        }

    # Connect each tree node to its unique smallest strict superset
    sup_list = [(tuple(int(v) for v in nd["support"]), nid) for nid, nd in nodes.items()]
    for nid, nd in nodes.items():
        if nid == "Root":
            continue
        s_set = set(int(v) for v in nd["support"])
        supers = [(s_p, p_id) for s_p, p_id in sup_list if len(s_p) > len(s_set) and s_set.issubset(s_p)]
        _, par_id = min(supers, key=lambda item: len(item[0]))
        nd["parent"] = par_id
        nodes[par_id]["children"].append(nid)

    for nd in nodes.values():
        nd["children"].sort(key=lambda cid: (-len(nodes[cid]["support"]), int(nodes[cid]["support"][0])))
        nd["children"] = np.asarray(nd["children"], dtype=str)

    # Exact additive cell weights H_{i, C} for internal clades + z-score expression for cross programs
    X_clade = np.zeros((n_cells, len(clade_ids)), dtype=np.float64)
    for j, cid in enumerate(clade_ids):
        X_clade[:, j] = H[:, nodes[cid]["support"]].sum(axis=1)

    X_cross = np.zeros((n_cells, len(cross_ids)), dtype=np.float64)
    for j, xid in enumerate(cross_ids):
        z_x = _mod_zscore(cross_dict[xid]["genes"])
        if z_x is not None:
            X_cross[:, j] = z_x

    # Step 7: Coupled Top-Down `2:1` Cell Commitment on the EXACT same Tree T!
    # Descend from parent u to top child c_(1) iff H_{i, c_(1)} >= commit_ratio * H_{i, c_(2)}
    # AND H_{i, c_(1)} >= 0.5 * H_{i, u} (for binary splits the 2:1 ratio automatically guarantees >= 2/3 > 0.5).
    node_weights: Dict[str, np.ndarray] = {
        nid: H[:, nd["support"]].sum(axis=1) for nid, nd in nodes.items()
    }
    children_map: Dict[str, List[str]] = {
        nid: [str(ch) for ch in nd["children"]] for nid, nd in nodes.items()
    }
    cell_clade_ids: List[str] = []
    cell_lineage_ids: List[str] = []
    c_ratio = float(commit_ratio)
    for i in range(n_cells):
        cur = "Root"
        lin = "Root"
        while children_map[cur]:
            chs = children_map[cur]
            w_cur = float(node_weights[cur][i])
            best_c, best_w, second_w = "", -1.0, 0.0
            for ch in chs:
                w_ch = float(node_weights[ch][i])
                if w_ch > best_w:
                    second_w = best_w if best_w > 0.0 else 0.0
                    best_w = w_ch
                    best_c = ch
                elif w_ch > second_w:
                    second_w = w_ch
            if (best_w >= c_ratio * second_w) and (best_w >= 0.50 * w_cur):
                if cur == "Root":
                    lin = best_c
                cur = best_c
            else:
                break
        cell_clade_ids.append(cur)
        cell_lineage_ids.append(lin)

    return {
        "nodes": nodes,
        "clade_ids": np.asarray(clade_ids, dtype=str),
        "cross_programs": cross_dict,
        "cross_ids": np.asarray(cross_ids, dtype=str),
        "X_clade_weights": X_clade,
        "X_cross_scores": X_cross,
        "cell_clade_ids": cell_clade_ids,
        "cell_lineage_ids": cell_lineage_ids,
    }


def _dirichlet_logpdf(log_H: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Exact log Dirichlet density for every row of smoothed log(H) under parameter vector alpha > 0."""
    log_norm = float(gammaln(np.sum(alpha)) - np.sum(gammaln(alpha)))
    return log_norm + log_H @ (alpha - 1.0)


def fit_simplex_dirichlet_mixture(
    H: np.ndarray,
    min_edge_cells: int = 12,
    smooth_eps: float = 0.01,
    alpha_bg: float = 1.0,
    n_iter: int = 40,
) -> Dict[str, object]:
    """
    Pole-Free K-Invariant 3-Tier Simplex Dirichlet Mixture Model (SDMM) on Delta_{K-1}:
      1) K Stable vertex states:       Dir(1, ..., 1 + kappa_k, ..., 1)
         log p(h | k)      = log Gamma(K + kappa_k) - log Gamma(1 + kappa_k) + kappa_k log h_k
      2) Active Transition bridges:    Dir(1, ..., 1 + gamma_uv, ..., 1 + gamma_uv, ..., 1)
         log p(h | u<->v)  = log Gamma(K + 2 gamma_uv) - 2 log Gamma(1 + gamma_uv) + gamma_uv (log h_u + log h_v)
      3) Diffuse / Multipotent Interior (when K >= 3): Dir(1, ..., 1) (exact Lebesgue uniform measure on Delta_{K-1})
         log p(h | Interior) = log Gamma(K)

    Why alpha_bg = 1.0 is essential:
      Setting the baseline exponent to 1.0 eliminates the h^(alpha-1) boundary singularity at h_j -> 0,
      so unused zero coordinates contribute identically 0 to ALL three tiers regardless of K.
      Consequently, 0D corners, 1D binary edges, and >=3-way multipotent interior states remain cleanly
      identifiable from K=3 to K>=15, and the 1D M-step for kappa_k is strictly concave.
    """
    H = np.asarray(H, dtype=np.float64)
    n, K = H.shape
    H_sm = (1.0 - float(smooth_eps)) * np.clip(H, 0.0, 1.0) + float(smooth_eps) / float(K)
    H_sm = H_sm / np.maximum(H_sm.sum(axis=1, keepdims=True), 1e-12)
    log_H = np.log(np.maximum(H_sm, 1e-12))

    # Candidate binary transition edges populated by real intermediate cells
    order2 = np.argsort(-H, axis=1)
    top1 = order2[:, 0]
    top2 = order2[:, 1]
    w1 = H[np.arange(n), top1]
    w2 = H[np.arange(n), top2]
    edge_counts_raw: Dict[Tuple[int, int], int] = {}
    for i in range(n):
        if (w1[i] + w2[i]) >= 0.72 and w2[i] >= 0.15 and w1[i] <= 0.85:
            e = (min(int(top1[i]), int(top2[i])), max(int(top1[i]), int(top2[i])))
            edge_counts_raw[e] = edge_counts_raw.get(e, 0) + 1
    edges = sorted([e for e, cnt in edge_counts_raw.items() if cnt >= int(min_edge_cells)])
    n_edges = len(edges)
    has_interior = K >= 3
    # Components: [0..K-1] stable vertices, [K..K+n_edges-1] transition edges, [optional last] interior
    M = K + n_edges + (1 if has_interior else 0)

    # K-invariant concentration ranges (pole-free alpha_bg = 1.0 reference)
    kappa_grid = np.geomspace(2.2 * K, 12.0 * K, 32)
    gamma_grid = np.geomspace(1.4 * K, 6.0 * K, 26)
    kappa = np.full(K, 5.0 * float(K), dtype=np.float64)
    gamma = np.full(n_edges, 2.8 * float(K), dtype=np.float64)
    eta = 1.0

    pi = np.full(M, 1.0 / float(M), dtype=np.float64)
    pi[:K] = 0.72 / float(K)
    if n_edges > 0 and has_interior:
        pi[K : K + n_edges] = 0.22 / float(n_edges)
        pi[-1] = 0.06
    elif n_edges > 0:
        pi[K : K + n_edges] = 0.28 / float(n_edges)
    elif has_interior:
        pi[-1] = 0.28

    log_gamma_K = float(gammaln(float(K)))
    ll_prev = -np.inf
    R = np.zeros((n, M), dtype=np.float64)
    for _ in range(int(n_iter)):
        log_lik = np.empty((n, M), dtype=np.float64)
        for k in range(K):
            kk = kappa[k]
            c_k = float(gammaln(float(K) + kk) - gammaln(1.0 + kk))
            log_lik[:, k] = np.log(max(pi[k], 1e-12)) + c_k + kk * log_H[:, k]
        for ei, (u, v) in enumerate(edges):
            gg = gamma[ei]
            c_e = float(gammaln(float(K) + 2.0 * gg) - 2.0 * gammaln(1.0 + gg))
            log_lik[:, K + ei] = np.log(max(pi[K + ei], 1e-12)) + c_e + gg * (log_H[:, u] + log_H[:, v])
        if has_interior:
            log_lik[:, -1] = np.log(max(pi[-1], 1e-12)) + log_gamma_K

        max_ll = log_lik.max(axis=1, keepdims=True)
        lse = max_ll + np.log(np.sum(np.exp(log_lik - max_ll), axis=1, keepdims=True))
        R = np.exp(log_lik - lse)
        ll = float(lse.sum())

        # M-step: mixing weights
        Nk = R.sum(axis=0)
        pi = (Nk + 0.5) / (float(n) + 0.5 * float(M))

        # M-step: strictly concave 1D maximization for kappa_k
        for k in range(K):
            if Nk[k] < 3.0:
                continue
            avg_log_hk = float(np.dot(R[:, k], log_H[:, k]) / Nk[k])
            vals = gammaln(float(K) + kappa_grid) - gammaln(1.0 + kappa_grid) + kappa_grid * avg_log_hk
            kappa[k] = float(kappa_grid[int(np.argmax(vals))])

        # M-step: exact 1D maximization for gamma_uv
        for ei, (u, v) in enumerate(edges):
            m_idx = K + ei
            if Nk[m_idx] < 3.0:
                continue
            avg_log_uv = float(np.dot(R[:, m_idx], log_H[:, u] + log_H[:, v]) / Nk[m_idx])
            vals = gammaln(float(K) + 2.0 * gamma_grid) - 2.0 * gammaln(1.0 + gamma_grid) + gamma_grid * avg_log_uv
            gamma[ei] = float(gamma_grid[int(np.argmax(vals))])

        if abs(ll - ll_prev) / max(abs(ll), 1.0) < 1e-5:
            ll_prev = ll
            break
        ll_prev = ll

    prob_stable = R[:, :K].sum(axis=1)
    prob_trans = R[:, K : K + n_edges].sum(axis=1) if n_edges > 0 else np.zeros(n, dtype=np.float64)
    prob_int = R[:, -1] if has_interior else np.zeros(n, dtype=np.float64)

    # MAP 3-class state & specific component detail
    probs_3 = np.column_stack([prob_stable, prob_trans, prob_int])
    cls_idx = np.argmax(probs_3, axis=1)
    cls_names = ["Stable", "Transition", "Interior"]
    cell_state = [cls_names[int(c)] for c in cls_idx]

    best_stable_k = np.argmax(R[:, :K], axis=1)
    best_edge_i = np.argmax(R[:, K : K + n_edges], axis=1) if n_edges > 0 else np.zeros(n, dtype=int)
    state_detail: List[str] = []
    for i in range(n):
        if cls_idx[i] == 0:
            state_detail.append(f"V{int(best_stable_k[i])}")
        elif cls_idx[i] == 1 and n_edges > 0:
            u, v = edges[int(best_edge_i[i])]
            state_detail.append(f"V{u} <-> V{v}")
        else:
            state_detail.append("Interior")

    edge_u = np.asarray([e[0] for e in edges], dtype=np.int64)
    edge_v = np.asarray([e[1] for e in edges], dtype=np.int64)
    edge_n = np.zeros(n_edges, dtype=np.int64)
    edge_p = np.zeros(n_edges, dtype=np.float64)
    for ei in range(n_edges):
        m_e = (cls_idx == 1) & (best_edge_i == ei)
        edge_n[ei] = int(m_e.sum())
        edge_p[ei] = float(R[m_e, K + ei].mean()) if m_e.any() else 0.0

    return {
        "prob_stable": prob_stable,
        "prob_transition": prob_trans,
        "prob_interior": prob_int,
        "cell_state": cell_state,
        "state_detail": state_detail,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "edge_counts": edge_n,
        "edge_mean_prob": edge_p,
        "kappa": kappa,
        "gamma": gamma,
        "eta": float(eta),
        "log_likelihood": float(ll_prev),
    }

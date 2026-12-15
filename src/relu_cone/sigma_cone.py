"""Tempered Covariance-Warped Initialization (SigmaCone-Init) and Sinkhorn/Bias MoE Calibration.

Strict zero-leakage contract: fit_train_geometry and router calibration take ONLY training
slices and return frozen parameters applied unchanged to blind holdouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from relu_cone.packing import normalize_rows


@dataclass(frozen=True)
class TrainStreamGeometry:
    """Frozen training-only mean, Ledoit-Wolf regularized covariance, and spectral diagnostics."""

    mean: np.ndarray  # shape (d,)
    eigvecs: np.ndarray  # shape (d, d), columns are eigenvectors
    eigvals: np.ndarray  # shape (d,), strictly positive sorted descending
    shrinkage_alpha: float
    eff_rank: float
    top16_var_pct: float
    cond_number: float
    raw_median_cos: float
    centered_median_cos: float


def _sample_median_pairwise_cos(X: np.ndarray, max_samples: int = 512, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.choice(n, size=min(n, max_samples), replace=False)
    U = normalize_rows(X[idx])
    G = U @ U.T
    iu, ju = np.triu_indices(U.shape[0], k=1)
    return float(np.median(G[iu, ju]))


def fit_train_geometry(X_train: np.ndarray, eps_floor: float = 1e-6) -> TrainStreamGeometry:
    """Fit mean and Ledoit-Wolf analytical-shrinkage covariance strictly on X_train.

    Using Ledoit-Wolf shrinkage guarantees positive-definiteness and collapses cleanly
    to the identity on isotropic N(0, I) controls without Marchenko-Pastur overfitting.
    """
    X = np.asarray(X_train, dtype=np.float64)
    n, d = X.shape
    if n < 4:
        raise ValueError(f"Need >= 4 training vectors, got {n}")

    raw_med = _sample_median_pairwise_cos(X)
    mu = np.mean(X, axis=0)
    Xc = X - mu
    cen_med = _sample_median_pairwise_cos(Xc)

    # Empirical covariance S = Xc^T Xc / n
    S = (Xc.T @ Xc) / float(n)
    tr_s = float(np.trace(S))
    mu_iso = tr_s / float(d)

    # Ledoit-Wolf (2004) analytical shrinkage toward mu_iso * I_d:
    # delta^2 = ||S - mu_iso I||_F^2 / d
    # beta^2 = (1 / (n^2 d)) sum_i ||x_i x_i^T - S||_F^2
    diff_iso = S - mu_iso * np.eye(d, dtype=np.float64)
    delta_sq = float(np.sum(diff_iso * diff_iso)) / float(d)
    row_norm_sq = np.sum(Xc * Xc, axis=1)
    # sum_i ||x_i x_i^T||_F^2 = sum_i ||x_i||^4; ||S||_F^2 = sum(S^2)
    s_frob_sq = float(np.sum(S * S))
    beta_num = float(np.mean(row_norm_sq * row_norm_sq)) - s_frob_sq
    beta_sq = max(0.0, beta_num / float(n * d))
    alpha = 1.0 if delta_sq <= 1e-18 else float(np.clip(beta_sq / delta_sq, 0.0, 1.0))

    Sigma = (1.0 - alpha) * S + alpha * mu_iso * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    # Sort descending and enforce strict positivity floor
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], eps_floor * max(mu_iso, 1.0))
    eigvecs = eigvecs[:, order]

    # Effective rank (Roy & Vetterli 2007: exp(H(p)))
    p = eigvals / float(np.sum(eigvals))
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))
    top16 = float(100.0 * np.sum(eigvals[: min(16, d)]) / float(np.sum(eigvals)))
    cond = float(eigvals[0] / eigvals[-1])

    return TrainStreamGeometry(
        mean=mu,
        eigvecs=eigvecs,
        eigvals=eigvals,
        shrinkage_alpha=alpha,
        eff_rank=eff_rank,
        top16_var_pct=top16,
        cond_number=cond,
        raw_median_cos=raw_med,
        centered_median_cos=cen_med,
    )


def sigma_cone_init(
    U_iso: np.ndarray,
    geom: TrainStreamGeometry,
    gamma: float = 0.5,
) -> np.ndarray:
    """Apply tempered covariance warp d_i^{(0)} = Sigma_tr^{gamma/2} u_i / ||Sigma_tr^{gamma/2} u_i||_2.

    At gamma = 0.0, returns unit-normalized U_iso identically (zero distortion).
    """
    U = normalize_rows(U_iso)
    if gamma == 0.0:
        return U
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"Expected gamma in [0, 1], got {gamma}")
    # Scale normalized eigenvalues for numerical invariance
    eig_scaled = geom.eigvals / float(np.mean(geom.eigvals))
    half_pow = np.power(eig_scaled, 0.5 * gamma)
    # Sigma^{gamma/2} U^T = Q diag(half_pow) Q^T U^T
    proj = U @ geom.eigvecs  # (N, d)
    warped = (proj * half_pow[None, :]) @ geom.eigvecs.T
    return normalize_rows(warped)


def calibrate_router_bias(
    W: np.ndarray,
    X_train_centered: np.ndarray,
    *,
    top_k: int = 1,
    n_iters: int = 80,
    lr: float = 0.08,
    use_sinkhorn_init: bool = True,
    sinkhorn_temp: float = 0.15,
    sinkhorn_iters: int = 30,
) -> np.ndarray:
    """Fit frozen auxiliary-loss-free load-balancing bias b in R^E strictly on X_train_centered.

    Combines an optional entropic Sinkhorn dual-potential warm start with exact discrete
    Top-k auxiliary-loss-free dual ascent (DeepSeek-V3 style) so anisotropic token streams
    achieve near-uniform expert load and zero dead experts while leaving the key geometry W
    (and its positive coherence s^+) intact.
    """
    Wn = normalize_rows(W)
    X = normalize_rows(X_train_centered)
    n_tok = X.shape[0]
    n_exp = Wn.shape[0]
    scores = X @ Wn.T  # (n_tok, E)

    bias = np.zeros(n_exp, dtype=np.float64)
    if use_sinkhorn_init:
        # Entropic optimal transport log-domain Sinkhorn on (scores / temp):
        # finds dual column potentials v_j balancing column sums to n_tok / n_exp
        log_k = scores / max(sinkhorn_temp, 1e-4)
        u = np.zeros(n_tok, dtype=np.float64)
        v = np.zeros(n_exp, dtype=np.float64)
        target_col = np.log(float(n_tok) / float(n_exp))
        for _ in range(sinkhorn_iters):
            row_m = np.max(log_k + v[None, :], axis=1)
            lse_row = row_m + np.log(np.sum(np.exp(log_k + v[None, :] - row_m[:, None]), axis=1))
            u = -lse_row
            col_m = np.max(log_k + u[:, None], axis=0)
            lse_col = col_m + np.log(np.sum(np.exp(log_k + u[:, None] - col_m[None, :]), axis=0))
            v = target_col - lse_col
        bias = sinkhorn_temp * (v - float(np.mean(v)))

    target_load = float(n_tok * top_k) / float(n_exp)
    best_bias = bias.copy()
    best_peak = float("inf")

    for it in range(n_iters):
        adj = scores + bias[None, :]
        if top_k == 1:
            idx = np.argmax(adj, axis=1)
            counts = np.bincount(idx, minlength=n_exp).astype(np.float64)
        else:
            topk_idx = np.argpartition(adj, -top_k, axis=1)[:, -top_k:]
            counts = np.bincount(topk_idx.ravel(), minlength=n_exp).astype(np.float64)
        peak = float(np.max(counts) / max(target_load, 1e-12))
        if peak < best_peak:
            best_peak = peak
            best_bias = bias.copy()
        if peak <= 1.05:
            break
        err = (target_load - counts) / max(target_load, 1.0)
        step = lr * (0.85 ** (it / 20.0))
        bias = bias + step * np.clip(err, -2.0, 2.0)
        bias -= float(np.mean(bias))

    return best_bias

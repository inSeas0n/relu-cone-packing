"""Riemannian spherical-code packing and streaming Gram coherence auditing.

Implements exact algebraic codes (simplex, cross-polytope) and tangent-space
Riemannian optimizers on (S^{d-1})^N for:
  - random (isotropic baseline)
  - sym_welch (symmetric |<u_i, u_j>| repulsion)
  - one_sided (asymmetric one-sided log-sum-exp repulsion)
  - asym_s_bound (one-sided + bounded negative coherence s^-)
  - avoid_ab ((a,b)-avoiding one-sided packing)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

PackMode = Literal["random", "sym_welch", "one_sided", "asym_s_bound", "avoid_ab"]


@dataclass(frozen=True)
class GramAuditStats:
    """Exact pairwise Gram-matrix coherence statistics."""

    n: int
    d: int
    max_s_plus: float
    max_s_minus: float
    p999_s_plus: float
    p99_s_plus: float
    neg_pair_frac: float
    dup_pairs_gt_08: int
    band_violations: int
    max_norm_err: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "n": self.n,
            "d": self.d,
            "max_s_plus": self.max_s_plus,
            "max_s_minus": self.max_s_minus,
            "p999_s_plus": self.p999_s_plus,
            "p99_s_plus": self.p99_s_plus,
            "neg_pair_frac": self.neg_pair_frac,
            "dup_pairs_gt_08": self.dup_pairs_gt_08,
            "band_violations": self.band_violations,
            "max_norm_err": self.max_norm_err,
        }


def normalize_rows(U: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Project rows onto the unit sphere S^{d-1}."""
    arr = np.asarray(U, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def cross_polytope(d: int) -> np.ndarray:
    """Return the exact 2d Cross-Polytope unit dictionary (s^+ = 0, s^- = 1)."""
    eye = np.eye(d, dtype=np.float64)
    return np.vstack([eye, -eye])


def regular_simplex(d: int) -> np.ndarray:
    """Return exact (d + 1) regular simplex vertices in R^d with s^+ = -1/d."""
    # Construct (d+1) vertices in zero-sum hyperplane of R^{d+1}, then QR-project to R^d
    M = (d + 1) * np.eye(d + 1, dtype=np.float64) - np.ones((d + 1, d + 1), dtype=np.float64)
    # Orthonormal basis for hyperplane sum(x)=0 via Helmert matrix
    H = np.zeros((d, d + 1), dtype=np.float64)
    for k in range(d):
        H[k, : k + 1] = 1.0
        H[k, k + 1] = -(k + 1)
        H[k] /= np.linalg.norm(H[k])
    V = M @ H.T
    return normalize_rows(V)


def gram_audit(
    U: np.ndarray,
    a_band: float | None = None,
    b_band: float | None = None,
    tile_size: int = 1024,
) -> GramAuditStats:
    """Streaming tiled exact Gram-matrix coherence audit in O(tile_size^2) memory."""
    arr = np.asarray(U, dtype=np.float64)
    n, d = arr.shape
    if n < 2:
        raise ValueError("Need at least 2 vectors for Gram audit")
    norms = np.linalg.norm(arr, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    unit = arr / np.maximum(norms[:, None], 1e-12)

    max_pos = -1.0
    max_neg = -1.0
    neg_count = 0
    dup_count = 0
    band_viol = 0
    total_pairs = (n * (n - 1)) // 2

    # Exact quantile for moderate N (<= 4096) or deterministic high-precision histogram for large N
    exact_quant = n <= 4096
    all_vals_chunks: list[np.ndarray] = []
    hist_bins = 20001
    hist = np.zeros(hist_bins, dtype=np.int64) if not exact_quant else None

    for i0 in range(0, n, tile_size):
        i1 = min(n, i0 + tile_size)
        Ui = unit[i0:i1]
        for j0 in range(i0, n, tile_size):
            j1 = min(n, j0 + tile_size)
            G = Ui @ unit[j0:j1].T
            if i0 == j0:
                iu, ju = np.triu_indices(i1 - i0, k=1)
                vals = G[iu, ju]
            else:
                vals = G.ravel()
            if vals.size == 0:
                continue
            max_pos = max(max_pos, float(np.max(vals)))
            max_neg = max(max_neg, float(np.max(-vals)))
            neg_count += int(np.sum(vals < 0.0))
            dup_count += int(np.sum(vals > 0.8))
            if a_band is not None and b_band is not None:
                band_viol += int(np.sum((vals > a_band) & (vals < b_band)))
            if exact_quant:
                all_vals_chunks.append(vals)
            elif hist is not None:
                clipped = np.clip(vals, -1.0, 1.0)
                idx = np.rint((clipped + 1.0) * 0.5 * (hist_bins - 1)).astype(np.int64)
                hist += np.bincount(idx, minlength=hist_bins)

    if exact_quant:
        all_vals = np.concatenate(all_vals_chunks)
        p999 = float(np.quantile(all_vals, 0.999))
        p99 = float(np.quantile(all_vals, 0.99))
    else:
        if hist is None:
            raise RuntimeError("Histogram buffer unexpectedly absent")
        cdf = np.cumsum(hist) / float(total_pairs)
        idx999 = int(np.searchsorted(cdf, 0.999))
        idx99 = int(np.searchsorted(cdf, 0.99))
        p999 = -1.0 + 2.0 * min(idx999, hist_bins - 1) / (hist_bins - 1)
        p99 = -1.0 + 2.0 * min(idx99, hist_bins - 1) / (hist_bins - 1)

    return GramAuditStats(
        n=n,
        d=d,
        max_s_plus=max_pos,
        max_s_minus=max_neg,
        p999_s_plus=p999,
        p99_s_plus=p99,
        neg_pair_frac=float(neg_count) / float(total_pairs),
        dup_pairs_gt_08=dup_count,
        band_violations=band_viol,
        max_norm_err=max_norm_err,
    )


def pack_spherical_code(
    n: int,
    d: int,
    mode: PackMode = "one_sided",
    *,
    seed: int = 0,
    steps: int = 450,
    lr: float = 0.25,
    beta_start: float = 8.0,
    beta_end: float = 48.0,
    s_minus_max: float = 0.35,
    a_band: float = -0.92,
    b_band: float = -0.30,
    lam_neg: float = 150.0,
    lam_gap: float = 150.0,
    init_U: np.ndarray | None = None,
) -> np.ndarray:
    """Optimize N unit vectors in R^d on (S^{d-1})^N via Riemannian gradient descent with momentum.

    Minimizes the exact Pillar II smooth + band-avoidance energy:
      E(U) = (1/beta) log sum_{i!=j} exp(beta <u_i, u_j>)
           + lam_gap * sum_{i!=j} ReLU((b-a)/2 - |<u_i, u_j> - (a+b)/2|)^2
           + lam_neg * sum_{i!=j} ReLU(-<u_i, u_j> - s_minus_max)^2
    (or symmetric log-sum-exp of +-<u_i, u_j> when mode == 'sym_welch').
    """
    rng = np.random.default_rng(seed)
    if init_U is not None:
        U = normalize_rows(init_U.copy())
    else:
        U = normalize_rows(rng.standard_normal((n, d)))

    if mode == "random" or steps <= 0:
        return U

    V = np.zeros_like(U)
    eye_mask = np.eye(n, dtype=bool)
    mid_ab = 0.5 * (a_band + b_band)
    half_ab = 0.5 * (b_band - a_band)
    momentum = 0.80

    for step in range(steps):
        frac = step / max(1, steps - 1)
        beta = beta_start * ((beta_end / beta_start) ** frac)
        step_lr = lr * (0.5 * (1.0 + np.cos(np.pi * frac)) * 0.85 + 0.15)

        G = U @ U.T
        np.fill_diagonal(G, -1e9 if mode != "sym_welch" else 0.0)

        if mode == "sym_welch":
            abs_G = np.abs(G)
            abs_G[eye_mask] = -1e9
            m = float(np.max(abs_G))
            # Smooth log-sum-exp over both +G and -G
            W_pos = np.exp(beta * (G - m))
            W_neg = np.exp(beta * (-G - m))
            W_pos[eye_mask] = 0.0
            W_neg[eye_mask] = 0.0
            Z = float(np.sum(W_pos) + np.sum(W_neg)) + 1e-30
            dE_dG = (W_pos - W_neg) / Z
        else:
            m = float(np.max(G))
            W = np.exp(beta * (G - m))
            W[eye_mask] = 0.0
            Z = float(np.sum(W)) + 1e-30
            dE_dG = W / Z

            if mode == "asym_s_bound":
                # Penalty: lam_neg * mean ReLU(-G - s_minus_max)^2 (scaled consistently with W/Z)
                G_clean = G.copy()
                G_clean[eye_mask] = 0.0
                viol = np.maximum(0.0, -G_clean - s_minus_max)
                dE_dG = dE_dG - (2.0 * lam_neg / float(n * n)) * viol
            elif mode == "avoid_ab":
                # Penalty: lam_gap * mean ReLU(half_ab - |G - mid_ab|)^2
                G_clean = G.copy()
                G_clean[eye_mask] = 1.0
                diff = G_clean - mid_ab
                abs_diff = np.abs(diff)
                viol = np.maximum(0.0, half_ab - abs_diff)
                push_dir = np.where(diff >= 0.0, 1.0, -1.0)
                dE_dG = dE_dG - (2.0 * lam_gap / float(n * n)) * viol * push_dir

        # Euclidean gradient: dE/dU_i = 2 * sum_j dE_dG_{ij} u_j (scaled cleanly)
        grad = (2.0 * n) * (dE_dG @ U)
        # Tangent-space projection: g_i <- g_i - <g_i, u_i> u_i
        proj = np.sum(grad * U, axis=1, keepdims=True)
        grad_tan = grad - proj * U
        # Clip per-vector gradient norm for rock-solid convergence at high beta
        gnorm = np.linalg.norm(grad_tan, axis=1, keepdims=True)
        grad_tan = grad_tan / np.maximum(1.0, gnorm)

        V = momentum * V - step_lr * grad_tan
        U = normalize_rows(U + V)

    return U

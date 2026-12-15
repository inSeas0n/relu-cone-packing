"""Statistical inference (paired cluster bootstrap) and cryptographic hashing helpers."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def paired_cluster_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Paired cluster bootstrap for delta = mean(values_a - values_b).

    Deduplicates cluster IDs by aggregating per-cluster means before resampling
    clusters with replacement, preventing pseudo-replication across correlated tokens
    in the same document block.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching 1D non-empty arrays, got {a.shape} and {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite values in bootstrap input")

    diff = a - b
    if cluster_ids is None:
        cluster_diffs = diff
    else:
        cids = np.asarray(cluster_ids)
        if cids.shape != diff.shape:
            raise ValueError("cluster_ids must match values shape")
        _, inv = np.unique(cids, return_inverse=True)
        counts = np.bincount(inv).astype(np.float64)
        sums = np.bincount(inv, weights=diff)
        cluster_diffs = sums / counts

    n_clusters = int(cluster_diffs.size)
    obs = float(np.mean(cluster_diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = np.mean(cluster_diffs[idx], axis=1)

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact Monte Carlo +1 smoothing for one-sided and two-sided bootstrap p-values
    p_le_zero = float((np.sum(boot_means <= 0.0) + 1) / (n_boot + 1))
    p_ge_zero = float((np.sum(boot_means >= 0.0) + 1) / (n_boot + 1))
    p_two_sided = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))

    return {
        "n_obs": int(diff.size),
        "n_clusters": n_clusters,
        "n_boot": int(n_boot),
        "mean_diff": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_a_less_b": p_ge_zero,
        "p_a_greater_b": p_le_zero,
        "p_two_sided": p_two_sided,
    }

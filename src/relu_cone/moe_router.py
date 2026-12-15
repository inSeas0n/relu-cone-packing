"""Overcomplete Top-k MoE Router key-table geometry and load-balance evaluation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from relu_cone.packing import gram_audit, normalize_rows, pack_spherical_code
from relu_cone.sigma_cone import (
    TrainStreamGeometry,
    calibrate_router_bias,
    fit_train_geometry,
    sigma_cone_init,
)

RouterMode = Literal[
    "random",
    "orthogonal_hash",
    "sym_welch",
    "iso_one_sided",
    "iso_one_sided_sinkhorn_bias",
    "sigma_cone_uncal",
    "sigma_cone_sinkhorn_bias",
]


def build_orthogonal_hash_keys(n_experts: int, d: int, seed: int) -> np.ndarray:
    """Stacked Haar-orthogonal QR blocks (canonical structured baseline when E > d)."""
    rng = np.random.default_rng(seed)
    blocks: list[np.ndarray] = []
    remaining = n_experts
    while remaining > 0:
        G = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(G)
        take = min(d, remaining)
        blocks.append(Q[:take])
        remaining -= take
    return normalize_rows(np.vstack(blocks))


def build_router_keys(
    n_experts: int,
    d: int,
    mode: RouterMode,
    *,
    geom: TrainStreamGeometry | None = None,
    gamma: float = 0.5,
    seed: int = 0,
    pack_steps: int = 350,
) -> np.ndarray:
    """Construct unit-norm overcomplete router keys W in R^{E x d}."""
    if mode == "random":
        rng = np.random.default_rng(seed)
        return normalize_rows(rng.standard_normal((n_experts, d)))
    if mode == "orthogonal_hash":
        return build_orthogonal_hash_keys(n_experts, d, seed=seed)
    if mode == "sym_welch":
        return pack_spherical_code(n_experts, d, mode="sym_welch", seed=seed, steps=pack_steps)
    iso = pack_spherical_code(n_experts, d, mode="one_sided", seed=seed, steps=pack_steps)
    if mode in ("iso_one_sided", "iso_one_sided_sinkhorn_bias"):
        return iso
    if geom is None:
        return iso
    return sigma_cone_init(iso, geom, gamma=gamma)


def evaluate_moe_router(
    W: np.ndarray,
    X_holdout_centered: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    top_k: int = 1,
    noise_sigmas: tuple[float, ...] = (0.05, 0.15, 0.25),
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate router key-table geometry, margins, noise stability, and load balance on holdout."""
    Wn = normalize_rows(W)
    X = normalize_rows(X_holdout_centered)
    n_tok, d = X.shape
    n_exp = Wn.shape[0]
    b = np.zeros(n_exp, dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)

    scores = X @ Wn.T + b[None, :]
    # Top-1 and Top-2 margins
    part = np.partition(scores, -3, axis=1)
    top1_vals = part[:, -1]
    top2_vals = part[:, -2]
    top3_vals = part[:, -3]
    mean_top1_margin = float(np.mean(top1_vals - top2_vals))
    mean_top2_margin = float(np.mean(top2_vals - top3_vals))

    # Load balance metrics
    if top_k == 1:
        top1_idx = np.argmax(scores, axis=1)
        counts = np.bincount(top1_idx, minlength=n_exp).astype(np.float64)
    else:
        top1_idx = np.argmax(scores, axis=1)
        topk_idx = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        counts = np.bincount(topk_idx.ravel(), minlength=n_exp).astype(np.float64)

    total_assign = float(n_tok * top_k)
    probs = counts / max(total_assign, 1.0)
    nz = probs > 0.0
    entropy = float(-np.sum(probs[nz] * np.log(probs[nz])))
    norm_entropy = entropy / float(np.log(n_exp))
    dead_experts = int(np.sum(counts == 0))
    mean_load = total_assign / float(n_exp)
    peak_load_ratio = float(np.max(counts) / max(mean_load, 1e-12))

    # Routing stability under additive token noise
    rng = np.random.default_rng(seed + 777)
    stability: dict[str, float] = {}
    for sig in noise_sigmas:
        noise = rng.standard_normal(X.shape) * (sig / np.sqrt(float(d)))
        X_noisy = normalize_rows(X + noise)
        noisy_top1 = np.argmax(X_noisy @ Wn.T + b[None, :], axis=1)
        stability[f"sigma_{sig:.2f}"] = float(np.mean(noisy_top1 == top1_idx))

    g_stats = gram_audit(Wn)
    return {
        "n_experts": n_exp,
        "d": d,
        "top_k": top_k,
        "router_s_plus": g_stats.max_s_plus,
        "router_s_minus": g_stats.max_s_minus,
        "router_p999_s_plus": g_stats.p999_s_plus,
        "mean_top1_margin": mean_top1_margin,
        "mean_top2_margin": mean_top2_margin,
        "norm_load_entropy": norm_entropy,
        "dead_experts": dead_experts,
        "peak_load_ratio": peak_load_ratio,
        "routing_stability": stability,
    }


def benchmark_router_modes(
    X_train: np.ndarray,
    X_holdout: np.ndarray,
    n_experts: int,
    *,
    top_k: int = 1,
    gamma: float = 0.5,
    seeds: tuple[int, ...] = (0, 1, 2),
    pack_steps: int = 350,
    modes: tuple[RouterMode, ...] = (
        "random",
        "orthogonal_hash",
        "sym_welch",
        "iso_one_sided",
        "iso_one_sided_sinkhorn_bias",
        "sigma_cone_uncal",
        "sigma_cone_sinkhorn_bias",
    ),
) -> dict[str, Any]:
    """Run multi-seed sealed blind-holdout benchmark across all MoE router key modes."""
    geom = fit_train_geometry(X_train)
    X_tr_c = np.asarray(X_train, dtype=np.float64) - geom.mean
    X_ho_c = np.asarray(X_holdout, dtype=np.float64) - geom.mean
    d = X_tr_c.shape[1]

    per_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    for s in seeds:
        for mode in modes:
            W = build_router_keys(
                n_experts,
                d,
                mode,
                geom=geom,
                gamma=gamma,
                seed=s,
                pack_steps=pack_steps,
            )
            bias = None
            if mode in ("iso_one_sided_sinkhorn_bias", "sigma_cone_sinkhorn_bias"):
                bias = calibrate_router_bias(W, X_tr_c, top_k=top_k, use_sinkhorn_init=True)
            res = evaluate_moe_router(W, X_ho_c, bias=bias, top_k=top_k, seed=s)
            res["seed"] = s
            per_mode[mode].append(res)

    summary: dict[str, dict[str, Any]] = {}
    for mode, runs in per_mode.items():
        summary[mode] = {
            "router_s_plus_mean": float(np.mean([r["router_s_plus"] for r in runs])),
            "mean_top1_margin_mean": float(np.mean([r["mean_top1_margin"] for r in runs])),
            "norm_load_entropy_mean": float(np.mean([r["norm_load_entropy"] for r in runs])),
            "dead_experts_mean": float(np.mean([r["dead_experts"] for r in runs])),
            "peak_load_ratio_mean": float(np.mean([r["peak_load_ratio"] for r in runs])),
            "stability_015_mean": float(
                np.mean([r["routing_stability"]["sigma_0.15"] for r in runs])
            ),
            "runs": runs,
        }
    return {
        "n_experts": n_experts,
        "d": d,
        "top_k": top_k,
        "train_eff_rank": geom.eff_rank,
        "train_top16_var_pct": geom.top16_var_pct,
        "modes": summary,
    }

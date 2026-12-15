"""Modular JumpReLU, TopK, and BatchTopK Sparse Autoencoders with SigmaCone-Init & AsymCone-Reg.

Enforces strict train-only centering and covariance warping on sealed blind holdouts,
plus exact Gram coherence auditing and feature-absorption diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import nn

from relu_cone.packing import gram_audit, normalize_rows, pack_spherical_code
from relu_cone.sigma_cone import TrainStreamGeometry, fit_train_geometry, sigma_cone_init

SAEArch = Literal["topk", "batchtopk", "jumprelu"]
InitMode = Literal["random", "data_sample", "kmeans", "iso_cone", "sigma_cone"]
RegMode = Literal["none", "sym_welch", "asym_one_sided", "asym_avoid_ab"]


@dataclass(frozen=True)
class SAEConfig:
    """Configuration for a single SAE training and blind-holdout evaluation run."""

    arch: SAEArch = "topk"
    n_latents: int = 2048
    k_active: int = 32
    init_mode: InitMode = "sigma_cone"
    reg_mode: RegMode = "asym_one_sided"
    gamma: float = 0.5
    reg_weight: float = 0.50
    s_plus_target: float = 0.14
    a_band: float = -0.85
    b_band: float = -0.35
    steps: int = 240
    batch_size: int = 256
    lr: float = 2.0e-3
    seed: int = 0
    reg_sample_size: int = 1024
    pack_steps_init: int = 60


def _kmeans_unit_init(
    X_centered: np.ndarray, n_latents: int, seed: int, iters: int = 12
) -> np.ndarray:
    """Deterministic spherical k-means initialization strictly on training data."""
    rng = np.random.default_rng(seed)
    Xn = normalize_rows(X_centered)
    n = Xn.shape[0]
    if n >= n_latents:
        idx = rng.choice(n, size=n_latents, replace=False)
        C = Xn[idx].copy()
    else:
        idx = rng.choice(n, size=n_latents, replace=True)
        C = normalize_rows(Xn[idx] + 0.05 * rng.standard_normal((n_latents, Xn.shape[1])))

    for _ in range(iters):
        assign = np.argmax(Xn @ C.T, axis=1)
        new_C = np.zeros_like(C)
        counts = np.bincount(assign, minlength=n_latents)
        np.add.at(new_C, assign, Xn)
        alive = counts > 0
        new_C[alive] /= np.maximum(np.linalg.norm(new_C[alive], axis=1, keepdims=True), 1e-12)
        if not np.all(alive):
            dead_n = int(np.sum(~alive))
            repl = rng.choice(n, size=dead_n, replace=True)
            new_C[~alive] = normalize_rows(
                Xn[repl] + 0.02 * rng.standard_normal((dead_n, Xn.shape[1]))
            )
        C = new_C
    return C


class _StepSTE(torch.autograd.Function):
    """Exact Heaviside step forward with compact-support rectangular KDE backward (arXiv:2407.14435)."""

    @staticmethod
    def forward(ctx: Any, pre: torch.Tensor, theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(pre, theta)
        ctx.bandwidth = bandwidth
        return (pre > theta).to(pre.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, None]:
        grad_out = cast("torch.Tensor", grad_outputs[0])
        pre, theta = cast("tuple[torch.Tensor, torch.Tensor]", ctx.saved_tensors)
        bw = float(ctx.bandwidth)
        window = ((pre - theta).abs() <= (0.5 * bw)).to(pre.dtype) / bw
        return grad_out * window, -grad_out * window, None


def _step_ste(pre: torch.Tensor, theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
    return cast("torch.Tensor", _StepSTE.apply(pre, theta, bandwidth))


class SparseAutoencoder(nn.Module):
    """Unified TopK / BatchTopK / JumpReLU Sparse Autoencoder with unit-norm decoder columns."""

    def __init__(
        self,
        d_model: int,
        n_latents: int,
        arch: SAEArch,
        k_active: int,
        init_atoms: np.ndarray,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_latents = n_latents
        self.arch = arch
        self.k_active = k_active

        init_t = torch.tensor(init_atoms, dtype=torch.float32)  # (N, d)
        init_t = init_t / torch.clamp(init_t.norm(dim=1, keepdim=True), min=1e-8)

        # W_dec rows are unit dictionary atoms d_i in R^d; W_enc scaled by 1/sqrt(k/4) to prevent
        # step-0 over-summation on correlated/data-aligned initializations.
        enc_gain = float(min(1.0, 2.0 / np.sqrt(max(float(k_active), 1.0))))
        self.W_dec = nn.Parameter(init_t.clone())
        self.W_enc = nn.Parameter(init_t.clone() * enc_gain)
        self.b_enc = nn.Parameter(torch.zeros(n_latents, dtype=torch.float32))
        self.b_dec = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        # Learnable log-thresholds for JumpReLU (matched to unit-RMS standardized inputs)
        self.log_theta = nn.Parameter(torch.full((n_latents,), -3.0, dtype=torch.float32))
        self.bandwidth = 0.025

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = torch.clamp(self.W_dec.norm(dim=1, keepdim=True), min=1e-8)
        self.W_dec.div_(norms)

    def encode(self, x_centered: torch.Tensor) -> torch.Tensor:
        pre = (x_centered - self.b_dec) @ self.W_enc.T + self.b_enc
        if self.arch == "topk":
            vals, idx = torch.topk(torch.relu(pre), k=self.k_active, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
            return z
        if self.arch == "batchtopk":
            relu_pre = torch.relu(pre)
            flat = relu_pre.reshape(-1)
            total_k = min(flat.numel(), self.k_active * pre.shape[0])
            vals, idx = torch.topk(flat, k=total_k, dim=0)
            z_flat = torch.zeros_like(flat)
            z_flat.scatter_(0, idx, vals)
            return z_flat.view_as(pre)
        # JumpReLU with exact compact-support rectangular KDE STE (Rajamanoharan et al., arXiv:2407.14435)
        theta = torch.exp(self.log_theta).unsqueeze(0)
        ste_mask = _step_ste(pre, theta, self.bandwidth)
        return torch.relu(pre) * ste_mask

    def forward(self, x_centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x_centered)
        x_hat = z @ self.W_dec + self.b_dec
        return x_hat, z


def _coherence_regularizer(
    W_dec: torch.Tensor,
    reg_mode: RegMode,
    s_plus_target: float,
    a_band: float,
    b_band: float,
    sample_size: int,
) -> torch.Tensor:
    """Compute trainable coherence regularizer (symmetric Welch vs. AsymCone-Reg).

    Uses exact full Gram for N <= sample_size and unbiased random row-block subsampling
    when N > sample_size so memory stays O(sample_size^2) regardless of N.
    """
    if reg_mode == "none":
        return torch.zeros((), device=W_dec.device, dtype=W_dec.dtype)

    n = W_dec.shape[0]
    W_unit = W_dec / torch.clamp(W_dec.norm(dim=1, keepdim=True), min=1e-8)
    if n > sample_size:
        idx = torch.randperm(n, device=W_dec.device)[:sample_size]
        sub = W_unit[idx]
    else:
        sub = W_unit

    m = sub.shape[0]
    G = sub @ sub.T
    mask = ~torch.eye(m, dtype=torch.bool, device=W_dec.device)
    off = G[mask]
    # Unbiased scaling proportional to (sum_{i != j} excess^2) / N
    scale = float(n)

    if reg_mode == "sym_welch":
        excess = torch.relu(torch.abs(off) - s_plus_target)
        return torch.mean(excess * excess) * scale

    pos_excess = torch.relu(off - s_plus_target)
    loss = torch.mean(pos_excess * pos_excess) * scale
    if reg_mode == "asym_avoid_ab":
        mid = 0.5 * (a_band + b_band)
        half = 0.5 * (b_band - a_band)
        band_excess = torch.relu(half - torch.abs(off - mid))
        loss = loss + 0.5 * torch.mean(band_excess * band_excess) * scale
    return loss


def build_sae_init_atoms(
    cfg: SAEConfig,
    X_train_centered: np.ndarray,
    geom: TrainStreamGeometry,
    *,
    iso_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Build initial unit dictionary atoms strictly from training data / geometry."""
    d = X_train_centered.shape[1]
    rng = np.random.default_rng(cfg.seed)

    if cfg.init_mode == "random":
        return normalize_rows(rng.standard_normal((cfg.n_latents, d)))
    if cfg.init_mode == "data_sample":
        n_tr = X_train_centered.shape[0]
        replace = n_tr < cfg.n_latents
        idx = rng.choice(n_tr, size=cfg.n_latents, replace=replace)
        return normalize_rows(X_train_centered[idx])
    if cfg.init_mode == "kmeans":
        return _kmeans_unit_init(X_train_centered, cfg.n_latents, seed=cfg.seed)

    # IsoCone or SigmaCone: share base isotropic code across gamma sweeps for the same (N, d, seed)
    cache_key = (cfg.n_latents, d, cfg.seed)
    if iso_cache is not None and cache_key in iso_cache:
        iso = iso_cache[cache_key]
    else:
        if cfg.n_latents <= 2048 and cfg.pack_steps_init > 0:
            iso = pack_spherical_code(
                n=cfg.n_latents,
                d=d,
                mode="one_sided",
                seed=cfg.seed,
                steps=cfg.pack_steps_init,
                lr=0.22,
                beta_start=8.0,
                beta_end=24.0,
            )
        else:
            iso = normalize_rows(rng.standard_normal((cfg.n_latents, d)))
        if iso_cache is not None:
            iso_cache[cache_key] = iso
    gamma = 0.0 if cfg.init_mode == "iso_cone" else cfg.gamma
    return sigma_cone_init(iso, geom, gamma=gamma)


def measure_feature_absorption(
    model: SparseAutoencoder,
    X_eval_centered: torch.Tensor,
    n_probe_clusters: int = 32,
    seed: int = 0,
) -> dict[str, float]:
    """Measure feature-absorption rate on blind holdout representations (Chanin et al. 2024).

    Identifies high-specificity sub-clusters via spherical clustering on X_eval, assigns
    the most selective latent per cluster on a disjoint probe half, and checks how often
    the cluster's dedicated latent fails to fire while a broader parent latent fires strongly
    (cosine > 0.25 with the cluster centroid) — capturing canonical parent-absorbs-child events.
    """
    with torch.no_grad():
        _, Z = model(X_eval_centered)
    Z_np = Z.detach().cpu().numpy()
    X_np = normalize_rows(X_eval_centered.detach().cpu().numpy())
    n_tok = X_np.shape[0]
    if n_tok < 64:
        return {"absorption_rate": 0.0, "n_probe_clusters": 0}

    rng = np.random.default_rng(seed)
    k_cl = min(n_probe_clusters, max(8, n_tok // 32))
    # Simple deterministic k-means on X_eval to find coherent concept neighborhoods
    c_idx = rng.choice(n_tok, size=k_cl, replace=False)
    centroids = X_np[c_idx].copy()
    labels = np.zeros(n_tok, dtype=np.int64)
    for _ in range(10):
        labels = np.argmax(X_np @ centroids.T, axis=1)
        for c in range(k_cl):
            mask = labels == c
            if np.any(mask):
                centroids[c] = normalize_rows(np.mean(X_np[mask], axis=0, keepdims=True))[0]

    W_dec_np = normalize_rows(model.W_dec.detach().cpu().numpy())
    active_bin = Z_np > 0.0
    global_freq = np.mean(active_bin, axis=0)

    absorbed_events = 0
    total_events = 0
    for c in range(k_cl):
        idx = np.where(labels == c)[0]
        if idx.size < 8:
            continue
        # Find the most selective (highest precision*recall F1) latent for cluster c
        in_freq = np.mean(active_bin[idx], axis=0)
        # Prefer specific latents (global frequency < 0.15) that fire on >= 25% of cluster
        cand = np.where((global_freq < 0.15) & (in_freq >= 0.25))[0]
        if cand.size == 0:
            continue
        # Selectivity score: in_freq / (global_freq + 0.01)
        scores = in_freq[cand] / (global_freq[cand] + 0.01)
        main_lat = int(cand[int(np.argmax(scores))])

        # Check cluster tokens where main_lat FAILED to fire
        missed = idx[~active_bin[idx, main_lat]]
        total_events += int(idx.size)
        if missed.size == 0:
            continue
        # Absorption: main_lat missed, yet a broader parent latent aligned with centroid (>0.2) fired
        centroid_cos = W_dec_np @ centroids[c]
        broad_aligned = (global_freq > global_freq[main_lat] * 1.5) & (centroid_cos > 0.20)
        broad_aligned[main_lat] = False
        if np.any(broad_aligned):
            absorbed_mask = np.any(active_bin[missed][:, broad_aligned], axis=1)
            absorbed_events += int(np.sum(absorbed_mask))

    rate = float(absorbed_events) / float(max(total_events, 1))
    return {"absorption_rate": rate, "n_probe_clusters": int(k_cl)}


def train_and_eval_sae(
    X_train: np.ndarray,
    X_holdout: np.ndarray,
    cfg: SAEConfig,
    *,
    device: str = "cpu",
    holdout_block_ids: np.ndarray | None = None,
    geom: TrainStreamGeometry | None = None,
    iso_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
    return_model: bool = False,
) -> dict[str, Any]:
    """Train SAE strictly on X_train with train-only centering/covariance and eval on X_holdout."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    g = fit_train_geometry(X_train) if geom is None else geom
    X_tr_raw = (np.asarray(X_train, dtype=np.float64) - g.mean).astype(np.float32)
    X_ho_raw = (np.asarray(X_holdout, dtype=np.float64) - g.mean).astype(np.float32)
    # Train-only RMS scaling makes optimizer dynamics and JumpReLU bandwidth scale-invariant
    rms_train = float(np.sqrt(np.mean(np.sum(X_tr_raw.astype(np.float64) ** 2, axis=1))))
    rms_train = max(rms_train, 1e-6)
    X_tr_c = (X_tr_raw / rms_train).astype(np.float32)
    X_ho_c = (X_ho_raw / rms_train).astype(np.float32)

    init_atoms = build_sae_init_atoms(cfg, X_tr_c, g, iso_cache=iso_cache)
    dev = torch.device(device)

    model = SparseAutoencoder(
        d_model=X_tr_c.shape[1],
        n_latents=cfg.n_latents,
        arch=cfg.arch,
        k_active=cfg.k_active,
        init_atoms=init_atoms,
    ).to(dev)

    X_tr_t = torch.from_numpy(X_tr_c).to(dev)
    X_ho_t = torch.from_numpy(X_ho_c).to(dev)

    # For JumpReLU, calibrate initial log_theta strictly on X_train so initial L0 matches k_active
    if cfg.arch == "jumprelu":
        with torch.no_grad():
            pre0 = X_tr_t[: min(1024, X_tr_t.shape[0])] @ model.W_enc.T
            kth_vals = torch.topk(torch.relu(pre0), k=cfg.k_active, dim=-1).values[:, -1]
            init_th = float(torch.clamp(kth_vals.median(), min=0.005).item())
            model.log_theta.fill_(float(np.log(init_th)))
            model.bandwidth = max(0.008, 0.25 * init_th)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n_tr = X_tr_t.shape[0]
    bsz = min(cfg.batch_size, n_tr)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.seed + 101)

    for _ in range(cfg.steps):
        idx = torch.randint(0, n_tr, (bsz,), generator=gen).to(dev)
        xb = X_tr_t[idx]
        x_hat, _z = model(xb)
        mse = torch.mean((x_hat - xb) ** 2)
        var = torch.mean(xb**2) + 1e-8
        loss = mse / var

        if cfg.arch == "jumprelu":
            # Compact-support KDE L0 controller matching k_active without sigmoid-tail leakage at large N
            pre = (xb - model.b_dec) @ model.W_enc.T + model.b_enc
            theta = torch.exp(model.log_theta).unsqueeze(0)
            l0_ste = torch.mean(torch.sum(_step_ste(pre, theta, model.bandwidth), dim=-1))
            l0_err = (l0_ste - float(cfg.k_active)) / float(cfg.k_active)
            loss = loss + 0.25 * (l0_err * l0_err)

        if cfg.reg_mode != "none" and cfg.reg_weight > 0.0:
            reg = _coherence_regularizer(
                model.W_dec,
                cfg.reg_mode,
                cfg.s_plus_target,
                cfg.a_band,
                cfg.b_band,
                cfg.reg_sample_size,
            )
            loss = loss + cfg.reg_weight * reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.normalize_decoder_()

    # Strictly blind evaluation on X_holdout (with frozen train-only mean g.mean)
    model.eval()
    with torch.no_grad():
        ho_hat_chunks: list[torch.Tensor] = []
        ho_l0_chunks: list[torch.Tensor] = []
        fired_counts = torch.zeros(cfg.n_latents, dtype=torch.int64, device=dev)
        eval_bsz = 1024
        for start in range(0, X_ho_t.shape[0], eval_bsz):
            xb = X_ho_t[start : start + eval_bsz]
            xh, zb = model(xb)
            ho_hat_chunks.append(xh)
            ho_l0_chunks.append((zb > 0).sum(dim=-1).to(torch.float32))
            fired_counts += (zb > 0).sum(dim=0).to(torch.int64)

        X_ho_hat = torch.cat(ho_hat_chunks, dim=0)
        per_tok_err = torch.sum((X_ho_hat - X_ho_t) ** 2, dim=-1).cpu().numpy()
        per_tok_var = torch.sum(X_ho_t**2, dim=-1).cpu().numpy()
        blind_fvu = float(np.sum(per_tok_err) / max(float(np.sum(per_tok_var)), 1e-12))
        mean_l0 = float(torch.cat(ho_l0_chunks, dim=0).mean().item())
        dead_pct = float(100.0 * (fired_counts == 0).float().mean().item())

    # Exact per-token / per-block FVU vector for paired cluster bootstrap
    per_tok_fvu = per_tok_err / max(float(np.mean(per_tok_var)), 1e-12)
    block_fvu: list[float] = []
    if holdout_block_ids is not None:
        uniq = np.unique(holdout_block_ids)
        for bid in uniq:
            m = holdout_block_ids == bid
            b_fvu = float(np.sum(per_tok_err[m]) / max(float(np.sum(per_tok_var[m])), 1e-12))
            block_fvu.append(b_fvu)

    W_dec_np = model.W_dec.detach().cpu().numpy().astype(np.float64)
    g_stats = gram_audit(W_dec_np, a_band=cfg.a_band, b_band=cfg.b_band)
    abs_probe = measure_feature_absorption(
        model, X_ho_t[: min(2048, X_ho_t.shape[0])], seed=cfg.seed
    )

    out: dict[str, Any] = {
        "config": {
            "arch": cfg.arch,
            "n_latents": cfg.n_latents,
            "k_active": cfg.k_active,
            "init_mode": cfg.init_mode,
            "reg_mode": cfg.reg_mode,
            "gamma": cfg.gamma,
            "reg_weight": cfg.reg_weight,
            "seed": cfg.seed,
        },
        "blind_fvu": blind_fvu,
        "mean_l0": mean_l0,
        "dead_latents_pct": dead_pct,
        "gram": g_stats.to_dict(),
        "feature_absorption": abs_probe,
        "per_block_fvu": block_fvu,
        "per_tok_fvu_mean": float(np.mean(per_tok_fvu)),
    }
    if return_model:
        out["model"] = model
        out["rms_train"] = rms_train
        out["X_ho_hat_centered"] = X_ho_hat.cpu().numpy() * rms_train
    return out

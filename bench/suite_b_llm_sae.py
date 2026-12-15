#!/usr/bin/env python3
"""Suite B: Real LLM Sparse Autoencoders (JumpReLU / TopK / BatchTopK) on sealed blind holdouts.

Supports:
  - Phase 0 CPU falsification (--mode cpu-phase0, Qwen/Qwen2.5-0.5B L12, 0 B GPU)
  - Phase 2 Gated sm_89 GPU multi-model suite (Qwen2.5-1.5B, Qwen2.5-7B, SmolLM2-1.7B
    on WikiText-2 & FineWeb-Edu at 4x..16x) with --stop-file / --wall-budget-sec rc=3 checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from relu_cone.sae import SAEArch, SAEConfig, SparseAutoencoder, train_and_eval_sae
from relu_cone.sigma_cone import TrainStreamGeometry, fit_train_geometry
from relu_cone.stats import paired_cluster_bootstrap, sha256_bytes

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "results" / "holdout_manifests"


@dataclass(frozen=True)
class SAEJobSpec:
    """Typed specification for one Suite B model/layer/arch/expansion cell."""

    job_id: str
    model_id: str
    manifest: Path
    layer: int
    arch: SAEArch
    expansion: int
    k_active: int
    steps: int
    seeds: tuple[int, ...]
    max_train_docs: int
    max_holdout_docs: int
    max_seq_len: int
    dtype: str
    harvest_on_cpu: bool = False


def load_verified_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load a pre-sealed blind-holdout manifest and verify its SHA-256 integrity."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    claimed = raw.pop("manifest_sha256")
    computed = sha256_bytes(json.dumps(raw, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    if claimed != computed:
        raise RuntimeError(
            f"Sealed holdout manifest tampered ({manifest_path}): {claimed} != {computed}"
        )
    raw["manifest_sha256"] = claimed
    return raw


@torch.no_grad()
def harvest_residual_stream(
    model_id: str,
    manifest: dict[str, Any],
    layer_idx: int,
    *,
    device: str = "cpu",
    max_seq_len: int = 128,
    max_train_docs: int = 64,
    max_holdout_docs: int = 64,
    dtype_str: str = "float32",
) -> dict[str, Any]:
    """Harvest layer `layer_idx` residual-stream activations dropping first-k attention-sink tokens."""
    drop_k = int(manifest["drop_first_k_tokens"])
    tok: Any = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok is None:
        raise RuntimeError(f"Failed to load tokenizer for {model_id}")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    torch_dtype = torch.bfloat16 if (dtype_str == "bfloat16" and device != "cpu") else torch.float32
    lm: Any = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch_dtype,
    ).to(device)
    lm.eval()

    def _run_docs(docs: list[str], cap: int) -> tuple[np.ndarray, np.ndarray, list[torch.Tensor]]:
        acts: list[np.ndarray] = []
        block_ids: list[np.ndarray] = []
        token_batches: list[torch.Tensor] = []
        for b_idx, text in enumerate(docs[:cap]):
            enc = tok(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_seq_len,
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] <= drop_k + 4:
                continue
            out = lm(input_ids=input_ids, output_hidden_states=True, use_cache=False)
            h = (
                out.hidden_states[layer_idx + 1][0, drop_k:, :]
                .detach()
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            acts.append(h)
            block_ids.append(np.full(h.shape[0], b_idx, dtype=np.int64))
            token_batches.append(input_ids.cpu())
        return np.vstack(acts), np.concatenate(block_ids), token_batches

    X_tr, tr_blocks, _ = _run_docs(manifest["train_docs"], max_train_docs)
    X_ho, ho_blocks, ho_token_batches = _run_docs(manifest["blind_holdout_docs"], max_holdout_docs)

    return {
        "X_train": X_tr,
        "train_block_ids": tr_blocks,
        "X_holdout": X_ho,
        "holdout_block_ids": ho_blocks,
        "ho_token_batches": ho_token_batches,
        "lm": lm,
        "drop_k": drop_k,
        "d_model": int(X_tr.shape[1]),
    }


@torch.no_grad()
def evaluate_lm_clean_and_mean_ce(
    lm: Any,
    mu_train: np.ndarray,
    layer_idx: int,
    token_batches: list[torch.Tensor],
    *,
    drop_k: int = 2,
    device: str = "cpu",
    max_eval_batches: int = 24,
) -> tuple[float, float, int]:
    """Compute baseline clean CE and mean-ablation CE once per layer."""
    dev = torch.device(device)
    mu_t = torch.tensor(mu_train, dtype=torch.float32, device=dev)
    target_layer = lm.model.layers[layer_idx]
    ce_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    batches = token_batches[:max_eval_batches]

    clean_sum = 0.0
    zero_sum = 0.0
    total_toks = 0

    def _seq_ce(logits: torch.Tensor, ids: torch.Tensor) -> tuple[float, int]:
        shift_logits = logits[:, drop_k:-1, :].contiguous().to(torch.float32)
        shift_labels = ids[:, drop_k + 1 :].contiguous()
        loss = float(
            ce_fn(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1)).item()
        )
        return loss, int(shift_labels.numel())

    for ids_cpu in batches:
        ids = ids_cpu.to(dev)
        out_clean = lm(input_ids=ids, use_cache=False)
        l_clean, n_tok = _seq_ce(out_clean.logits, ids)
        clean_sum += l_clean
        total_toks += n_tok

        def _mean_hook(_mod: Any, _inp: Any, output: Any) -> Any:
            h = output[0] if isinstance(output, tuple) else output
            h_new = h.clone()
            h_new[:, drop_k:, :] = mu_t.to(h.dtype)
            if isinstance(output, tuple):
                return (h_new, *output[1:])
            return h_new

        h2 = target_layer.register_forward_hook(_mean_hook)
        try:
            out_zero = lm(input_ids=ids, use_cache=False)
            l_zero, _ = _seq_ce(out_zero.logits, ids)
            zero_sum += l_zero
        finally:
            h2.remove()

    denom = max(total_toks, 1)
    return clean_sum / denom, zero_sum / denom, total_toks


@torch.no_grad()
def evaluate_lm_delta_ce(
    lm: Any,
    sae: SparseAutoencoder,
    mu_train: np.ndarray,
    layer_idx: int,
    token_batches: list[torch.Tensor],
    *,
    rms_train: float = 1.0,
    drop_k: int = 2,
    device: str = "cpu",
    max_eval_batches: int = 24,
    baseline_ce: tuple[float, float, int] | None = None,
) -> dict[str, float]:
    """Measure downstream LM Cross-Entropy loss recovery (delta-CE) on blind holdout blocks."""
    dev = torch.device(device)
    mu_t = torch.tensor(mu_train, dtype=torch.float32, device=dev)
    target_layer = lm.model.layers[layer_idx]
    ce_fn = torch.nn.CrossEntropyLoss(reduction="sum")

    if baseline_ce is None:
        ce_clean, ce_mean, total_toks = evaluate_lm_clean_and_mean_ce(
            lm,
            mu_train,
            layer_idx,
            token_batches,
            drop_k=drop_k,
            device=device,
            max_eval_batches=max_eval_batches,
        )
    else:
        ce_clean, ce_mean, total_toks = baseline_ce

    batches = token_batches[:max_eval_batches]
    patched_loss_sum = 0.0

    for ids_cpu in batches:
        ids = ids_cpu.to(dev)

        def _sae_hook(_mod: Any, _inp: Any, output: Any) -> Any:
            h = output[0] if isinstance(output, tuple) else output
            h_f32 = h.to(torch.float32)
            sl = h_f32[:, drop_k:, :]
            b, s, d = sl.shape
            centered = (sl.reshape(-1, d) - mu_t) / rms_train
            recon, _ = sae(centered)
            patched_sl = (recon * rms_train + mu_t).reshape(b, s, d).to(h.dtype)
            h_new = h.clone()
            h_new[:, drop_k:, :] = patched_sl
            if isinstance(output, tuple):
                return (h_new, *output[1:])
            return h_new

        h1 = target_layer.register_forward_hook(_sae_hook)
        try:
            out_patch = lm(input_ids=ids, use_cache=False)
            shift_logits = out_patch.logits[:, drop_k:-1, :].contiguous().to(torch.float32)
            shift_labels = ids[:, drop_k + 1 :].contiguous()
            patched_loss_sum += float(
                ce_fn(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1)).item()
            )
        finally:
            h1.remove()

    ce_patch = patched_loss_sum / max(total_toks, 1)
    delta_ce = ce_patch - ce_clean
    ce_recovered_pct = 100.0 * (1.0 - delta_ce / max(ce_mean - ce_clean, 1e-8))
    return {
        "ce_clean": ce_clean,
        "ce_patched": ce_patch,
        "ce_mean_ablation": ce_mean,
        "delta_ce": delta_ce,
        "ce_recovered_pct": ce_recovered_pct,
        "eval_tokens": total_toks,
    }


def _baseline_specs(
    n_latents: int,
    k_active: int,
    arch: SAEArch,
    steps: int,
    lr: float,
    reg_w: float,
) -> list[tuple[str, SAEConfig]]:
    """Standardized baseline + ablation matrix for Suite B."""
    s_targ = 0.10 if n_latents >= 4096 else 0.12
    pack_steps = 80 if n_latents <= 2048 else 0
    return [
        (
            "Random_Init_NoReg",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="random",
                reg_mode="none",
                gamma=0.0,
                reg_weight=0.0,
                steps=steps,
                lr=lr,
                pack_steps_init=0,
            ),
        ),
        (
            "DataSample_Init_NoReg",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="data_sample",
                reg_mode="none",
                gamma=0.0,
                reg_weight=0.0,
                steps=steps,
                lr=lr,
                pack_steps_init=0,
            ),
        ),
        (
            "KMeans_Init_NoReg",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="kmeans",
                reg_mode="none",
                gamma=0.0,
                reg_weight=0.0,
                steps=steps,
                lr=lr,
                pack_steps_init=0,
            ),
        ),
        (
            "Random_SymWelchReg",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="random",
                reg_mode="sym_welch",
                gamma=0.0,
                reg_weight=reg_w,
                s_plus_target=s_targ,
                steps=steps,
                lr=lr,
                pack_steps_init=0,
            ),
        ),
        (
            "IsoCone_AsymReg_g0",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="iso_cone",
                reg_mode="asym_one_sided",
                gamma=0.0,
                reg_weight=reg_w,
                s_plus_target=s_targ,
                steps=steps,
                lr=lr,
                pack_steps_init=pack_steps,
            ),
        ),
        (
            "SigmaCone_AsymReg_g025",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="sigma_cone",
                reg_mode="asym_one_sided",
                gamma=0.25,
                reg_weight=reg_w,
                s_plus_target=s_targ,
                steps=steps,
                lr=lr,
                pack_steps_init=pack_steps,
            ),
        ),
        (
            "SigmaCone_AsymReg_g05",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="sigma_cone",
                reg_mode="asym_one_sided",
                gamma=0.50,
                reg_weight=reg_w,
                s_plus_target=s_targ,
                steps=steps,
                lr=lr,
                pack_steps_init=pack_steps,
            ),
        ),
        (
            "SigmaCone_AsymReg_g075",
            SAEConfig(
                arch=arch,
                n_latents=n_latents,
                k_active=k_active,
                init_mode="sigma_cone",
                reg_mode="asym_one_sided",
                gamma=0.75,
                reg_weight=reg_w,
                s_plus_target=s_targ,
                steps=steps,
                lr=lr,
                pack_steps_init=pack_steps,
            ),
        ),
    ]


def _check_budget_or_stop(
    t_start: float,
    wall_budget_sec: float | None,
    stop_file: Path | None,
) -> bool:
    if stop_file is not None and stop_file.exists():
        return True
    return wall_budget_sec is not None and (time.perf_counter() - t_start) >= wall_budget_sec


def _summarize_cell(
    job: SAEJobSpec,
    manifest_sha: str,
    d_model: int,
    n_train: int,
    n_holdout: int,
    n_holdout_blocks: int,
    geom: TrainStreamGeometry,
    peak_vram_mib: float,
    per_method: dict[str, list[dict[str, Any]]],
    interrupted: bool,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name, runs in per_method.items():
        if not runs:
            continue
        ce_runs = [r["lm_ce"] for r in runs if "lm_ce" in r]
        summary[name] = {
            "n_seeds": len(runs),
            "blind_fvu_mean": float(np.mean([r["blind_fvu"] for r in runs])),
            "blind_fvu_std": float(np.std([r["blind_fvu"] for r in runs])),
            "mean_l0": float(np.mean([r["mean_l0"] for r in runs])),
            "dead_latents_pct_mean": float(np.mean([r["dead_latents_pct"] for r in runs])),
            "max_s_plus_mean": float(np.mean([r["gram"]["max_s_plus"] for r in runs])),
            "p999_s_plus_mean": float(np.mean([r["gram"]["p999_s_plus"] for r in runs])),
            "neg_pair_frac_mean": float(np.mean([r["gram"]["neg_pair_frac"] for r in runs])),
            "dup_pairs_gt_08_mean": float(np.mean([r["gram"]["dup_pairs_gt_08"] for r in runs])),
            "absorption_rate_mean": float(
                np.mean([r["feature_absorption"]["absorption_rate"] for r in runs])
            ),
            "delta_ce": float(np.mean([c["delta_ce"] for c in ce_runs])) if ce_runs else None,
            "ce_recovered_pct": (
                float(np.mean([c["ce_recovered_pct"] for c in ce_runs])) if ce_runs else None
            ),
        }

    bootstraps: dict[str, Any] = {}
    sc_runs = per_method.get("SigmaCone_AsymReg_g05")
    if sc_runs:
        sc_blocks = np.mean(
            [np.asarray(r["per_block_fvu"], dtype=np.float64) for r in sc_runs],
            axis=0,
        )
        for base_name in (
            "Random_Init_NoReg",
            "Random_SymWelchReg",
            "IsoCone_AsymReg_g0",
            "DataSample_Init_NoReg",
        ):
            b_runs = per_method.get(base_name)
            if b_runs:
                b_blocks = np.mean(
                    [np.asarray(r["per_block_fvu"], dtype=np.float64) for r in b_runs],
                    axis=0,
                )
                if sc_blocks.shape == b_blocks.shape and sc_blocks.size >= 4:
                    bootstraps[f"SigmaCone_g05_vs_{base_name}"] = paired_cluster_bootstrap(
                        sc_blocks, b_blocks, n_boot=5000, seed=20261215
                    )

    return {
        "model_id": job.model_id,
        "manifest": job.manifest.name,
        "manifest_sha256": manifest_sha,
        "layer_idx": job.layer,
        "arch": job.arch,
        "d_model": d_model,
        "expansion": job.expansion,
        "n_latents": d_model * job.expansion,
        "k_active": job.k_active,
        "n_train_tokens": n_train,
        "n_holdout_tokens": n_holdout,
        "n_holdout_blocks": n_holdout_blocks,
        "train_geometry": {
            "eff_rank": geom.eff_rank,
            "eff_rank_pct": 100.0 * geom.eff_rank / float(d_model),
            "top16_var_pct": geom.top16_var_pct,
            "cond_number": geom.cond_number,
            "shrinkage_alpha": geom.shrinkage_alpha,
            "raw_median_cos": geom.raw_median_cos,
            "centered_median_cos": geom.centered_median_cos,
        },
        "peak_vram_mib": peak_vram_mib,
        "summary": summary,
        "bootstraps": bootstraps,
        "per_method_runs": per_method,
        "partial": interrupted,
    }


def run_job(
    job: SAEJobSpec,
    device: str,
    *,
    t_start: float,
    wall_budget_sec: float | None,
    stop_file: Path | None,
    existing_runs: dict[str, list[dict[str, Any]]] | None,
) -> tuple[dict[str, Any], bool]:
    """Execute one typed SAEJobSpec cell with strict train-only stats and optional CPU harvest."""
    manifest = load_verified_manifest(job.manifest)
    harvest_dev = "cpu" if job.harvest_on_cpu else device
    harvest = harvest_residual_stream(
        job.model_id,
        manifest,
        job.layer,
        device=harvest_dev,
        max_seq_len=job.max_seq_len,
        max_train_docs=job.max_train_docs,
        max_holdout_docs=job.max_holdout_docs,
        dtype_str="float32" if job.harvest_on_cpu else job.dtype,
    )
    X_tr = harvest["X_train"]
    X_ho = harvest["X_holdout"]
    ho_blocks = harvest["holdout_block_ids"]
    d_model = int(harvest["d_model"])
    n_latents = d_model * job.expansion
    lm = harvest["lm"]
    ho_toks = harvest["ho_token_batches"]
    drop_k = int(harvest["drop_k"])

    # For CPU-harvested 7B models, free LM immediately before GPU SAE training (keeps VRAM <= 12 GiB)
    eval_ce = not job.harvest_on_cpu
    if job.harvest_on_cpu:
        del lm
        lm = None
        gc.collect()

    geom = fit_train_geometry(X_tr)
    ce_batches = 12 if device == "cpu" else 24
    baseline_ce = (
        evaluate_lm_clean_and_mean_ce(
            lm,
            geom.mean,
            job.layer,
            ho_toks,
            drop_k=drop_k,
            device=device,
            max_eval_batches=ce_batches,
        )
        if (eval_ce and lm is not None)
        else None
    )
    iso_cache: dict[tuple[int, int, int], np.ndarray] = {}
    specs = _baseline_specs(
        n_latents=n_latents,
        k_active=job.k_active,
        arch=job.arch,
        steps=job.steps,
        lr=2.0e-3,
        reg_w=0.50,
    )

    per_method: dict[str, list[dict[str, Any]]] = (
        dict(existing_runs) if existing_runs is not None else {}
    )
    interrupted = False

    for name, base_cfg in specs:
        runs = per_method.setdefault(name, [])
        done_seeds = {int(r["config"]["seed"]) for r in runs}
        for s in job.seeds:
            if s in done_seeds:
                continue
            if _check_budget_or_stop(t_start, wall_budget_sec, stop_file):
                interrupted = True
                break
            cfg = SAEConfig(
                arch=base_cfg.arch,
                n_latents=base_cfg.n_latents,
                k_active=base_cfg.k_active,
                init_mode=base_cfg.init_mode,
                reg_mode=base_cfg.reg_mode,
                gamma=base_cfg.gamma,
                reg_weight=base_cfg.reg_weight,
                s_plus_target=base_cfg.s_plus_target,
                a_band=base_cfg.a_band,
                b_band=base_cfg.b_band,
                steps=base_cfg.steps,
                batch_size=256 if device == "cpu" else 512,
                lr=base_cfg.lr,
                seed=s,
                reg_sample_size=1024 if device == "cpu" else 2048,
                pack_steps_init=40 if device == "cpu" else base_cfg.pack_steps_init,
            )
            need_model = eval_ce and (s == job.seeds[0])
            res = train_and_eval_sae(
                X_tr,
                X_ho,
                cfg,
                device=device,
                holdout_block_ids=ho_blocks,
                geom=geom,
                iso_cache=iso_cache,
                return_model=need_model,
            )
            if need_model and lm is not None and "model" in res:
                ce_info = evaluate_lm_delta_ce(
                    lm,
                    res.pop("model"),
                    geom.mean,
                    job.layer,
                    ho_toks,
                    rms_train=float(res.pop("rms_train", 1.0)),
                    drop_k=drop_k,
                    device=device,
                    max_eval_batches=ce_batches,
                    baseline_ce=baseline_ce,
                )
                res.pop("X_ho_hat_centered", None)
                res["lm_ce"] = ce_info
            else:
                res.pop("model", None)
                res.pop("rms_train", None)
                res.pop("X_ho_hat_centered", None)
            runs.append(res)
        if interrupted:
            break

    if lm is not None:
        del lm
    gc.collect()
    peak_vram_mib = 0.0
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        torch.cuda.empty_cache()

    cell = _summarize_cell(
        job=job,
        manifest_sha=str(manifest["manifest_sha256"]),
        d_model=d_model,
        n_train=int(X_tr.shape[0]),
        n_holdout=int(X_ho.shape[0]),
        n_holdout_blocks=int(np.unique(ho_blocks).size),
        geom=geom,
        peak_vram_mib=peak_vram_mib,
        per_method=per_method,
        interrupted=interrupted,
    )
    return cell, interrupted


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Suite B real LLM SAE benchmarks.")
    ap.add_argument("--mode", choices=["cpu-phase0", "gpu-phase2"], default="cpu-phase0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--wall-budget-sec", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    wt_manifest = MANIFEST_DIR / "wikitext2_manifest.json"
    fw_manifest = MANIFEST_DIR / "fineweb_edu_manifest.json"
    primary_manifest = fw_manifest if fw_manifest.exists() else wt_manifest

    if args.mode == "cpu-phase0":
        device = "cpu"
        out_path = args.out or (ROOT / "results" / "suite_b_cpu_qwen05b.json")
        jobs = [
            SAEJobSpec(
                job_id="qwen05b_L12_wikitext2_topk_2x",
                model_id="Qwen/Qwen2.5-0.5B",
                manifest=wt_manifest,
                layer=12,
                arch="topk",
                expansion=2,
                k_active=32,
                steps=220,
                seeds=(0, 1, 2),
                max_train_docs=40,
                max_holdout_docs=40,
                max_seq_len=96,
                dtype="float32",
            ),
            SAEJobSpec(
                job_id="qwen05b_L12_wikitext2_jumprelu_2x",
                model_id="Qwen/Qwen2.5-0.5B",
                manifest=wt_manifest,
                layer=12,
                arch="jumprelu",
                expansion=2,
                k_active=32,
                steps=220,
                seeds=(0, 1, 2),
                max_train_docs=40,
                max_holdout_docs=40,
                max_seq_len=96,
                dtype="float32",
            ),
        ]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU mode requested but torch.cuda.is_available() is False")
        device = "cuda:0"
        torch.cuda.reset_peak_memory_stats()
        out_path = args.out or (ROOT / "results" / "suite_b_gpu_sae.json")
        jobs = [
            SAEJobSpec(
                job_id="qwen15b_L12_fineweb_batchtopk_4x",
                model_id="Qwen/Qwen2.5-1.5B",
                manifest=primary_manifest,
                layer=12,
                arch="batchtopk",
                expansion=4,
                k_active=48,
                steps=320,
                seeds=(0, 1, 2),
                max_train_docs=80,
                max_holdout_docs=60,
                max_seq_len=128,
                dtype="bfloat16",
            ),
            SAEJobSpec(
                job_id="qwen15b_L12_fineweb_jumprelu_4x",
                model_id="Qwen/Qwen2.5-1.5B",
                manifest=primary_manifest,
                layer=12,
                arch="jumprelu",
                expansion=4,
                k_active=48,
                steps=320,
                seeds=(0, 1, 2),
                max_train_docs=80,
                max_holdout_docs=60,
                max_seq_len=128,
                dtype="bfloat16",
            ),
            SAEJobSpec(
                job_id="qwen15b_L12_wikitext2_batchtopk_8x",
                model_id="Qwen/Qwen2.5-1.5B",
                manifest=wt_manifest,
                layer=12,
                arch="batchtopk",
                expansion=8,
                k_active=48,
                steps=320,
                seeds=(0, 1, 2),
                max_train_docs=80,
                max_holdout_docs=60,
                max_seq_len=128,
                dtype="bfloat16",
            ),
            SAEJobSpec(
                job_id="qwen15b_L6_wikitext2_batchtopk_16x",
                model_id="Qwen/Qwen2.5-1.5B",
                manifest=wt_manifest,
                layer=6,
                arch="batchtopk",
                expansion=16,
                k_active=48,
                steps=280,
                seeds=(0, 1, 2),
                max_train_docs=72,
                max_holdout_docs=54,
                max_seq_len=128,
                dtype="bfloat16",
            ),
            SAEJobSpec(
                job_id="smollm2_17b_L12_fineweb_batchtopk_4x",
                model_id="HuggingFaceTB/SmolLM2-1.7B",
                manifest=primary_manifest,
                layer=12,
                arch="batchtopk",
                expansion=4,
                k_active=48,
                steps=320,
                seeds=(0, 1, 2),
                max_train_docs=80,
                max_holdout_docs=60,
                max_seq_len=128,
                dtype="bfloat16",
            ),
            SAEJobSpec(
                job_id="smollm2_17b_L12_wikitext2_jumprelu_4x",
                model_id="HuggingFaceTB/SmolLM2-1.7B",
                manifest=wt_manifest,
                layer=12,
                arch="jumprelu",
                expansion=4,
                k_active=48,
                steps=320,
                seeds=(0, 1, 2),
                max_train_docs=80,
                max_holdout_docs=60,
                max_seq_len=128,
                dtype="bfloat16",
            ),
            SAEJobSpec(
                job_id="qwen7b_L20_wikitext2_batchtopk_4x",
                model_id="Qwen/Qwen2.5-7B",
                manifest=wt_manifest,
                layer=20,
                arch="batchtopk",
                expansion=4,
                k_active=64,
                steps=300,
                seeds=(0, 1, 2),
                max_train_docs=40,
                max_holdout_docs=36,
                max_seq_len=96,
                dtype="float32",
                harvest_on_cpu=True,
            ),
        ]

    state: dict[str, Any] = {"mode": args.mode, "device": device, "cells": {}}
    if args.resume and out_path.exists():
        state = json.loads(out_path.read_text(encoding="utf-8"))

    interrupted_any = False
    for job in jobs:
        existing_cell = state["cells"].get(job.job_id)
        if existing_cell and not existing_cell.get("partial", False):
            print(f"[SKIP DONE] {job.job_id}")
            continue
        cell, interrupted = run_job(
            job,
            device,
            t_start=t_start,
            wall_budget_sec=args.wall_budget_sec,
            stop_file=args.stop_file,
            existing_runs=existing_cell["per_method_runs"] if existing_cell else None,
        )
        state["cells"][job.job_id] = cell
        state["wall_sec"] = round(time.perf_counter() - t_start, 2)
        state["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")

        print(
            f"=== {job.job_id} (peak_vram={cell['peak_vram_mib']:.1f} MiB, partial={interrupted}) ==="
        )
        for mname, ms in cell["summary"].items():
            dce = f" dCE={ms['delta_ce']:.4f}" if ms["delta_ce"] is not None else ""
            print(
                f"  {mname:24s} FVU={ms['blind_fvu_mean']:.4f} "
                f"dead={ms['dead_latents_pct_mean']:5.2f}% "
                f"s+={ms['max_s_plus_mean']:.3f} abs={ms['absorption_rate_mean']:.3f}{dce}"
            )
        if interrupted:
            interrupted_any = True
            break

    if interrupted_any:
        print("CHECKPOINTED cleanly (rc=3) due to stop-file or wall-budget.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

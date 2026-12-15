#!/usr/bin/env python3
"""Suite C: Overcomplete Top-k MoE Router key-table geometry & Sinkhorn/bias calibration."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from bench.suite_b_llm_sae import harvest_residual_stream, load_verified_manifest

from relu_cone.moe_router import benchmark_router_modes

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "results" / "holdout_manifests"


def run_suite_c(
    *,
    mode: str = "cpu",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Suite C overcomplete Top-1 / Top-2 MoE router geometry benchmarks."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "suite": "Suite_C_MoE_Router",
        "mode": mode,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "isotropic_sweeps": {},
        "llm_sweeps": {},
    }

    # 1. Isotropic synthetic token streams (E > d)
    iso_grid = [(64, 128, 1), (128, 256, 1), (128, 256, 2)]
    if mode == "gpu":
        iso_grid.extend([(128, 512, 1), (256, 512, 1), (256, 512, 2)])

    for d, n_exp, top_k in iso_grid:
        rng = np.random.default_rng(1000 + d + n_exp + top_k)
        X_tr = rng.standard_normal((4000, d))
        X_ho = rng.standard_normal((4000, d))
        key = f"iso_d{d}_E{n_exp}_top{top_k}"
        results["isotropic_sweeps"][key] = benchmark_router_modes(
            X_tr,
            X_ho,
            n_experts=n_exp,
            top_k=top_k,
            gamma=0.5,
            seeds=(0, 1, 2),
            pack_steps=320 if n_exp <= 256 else 220,
        )

    # 2. Real centered LLM hidden states (strictly sealed train/holdout splits)
    wt_manifest = load_verified_manifest(MANIFEST_DIR / "wikitext2_manifest.json")
    model_id = "Qwen/Qwen2.5-0.5B" if mode == "cpu" else "Qwen/Qwen2.5-1.5B"
    dev = "cpu" if mode == "cpu" else "cuda:0"
    harvest = harvest_residual_stream(
        model_id,
        wt_manifest,
        layer_idx=12,
        device=dev,
        max_seq_len=96 if mode == "cpu" else 128,
        max_train_docs=48 if mode == "cpu" else 80,
        max_holdout_docs=48 if mode == "cpu" else 60,
        dtype_str="float32" if mode == "cpu" else "bfloat16",
    )
    X_tr_full = harvest["X_train"].astype(np.float64)
    X_ho_full = harvest["X_holdout"].astype(np.float64)
    del harvest["lm"]

    # Deterministic random orthogonal projection to router projection dims d in {64, 128, 256}
    # (standard MoE router input projection W_proj: R^{d_model} -> R^{d_router})
    llm_grid = [(64, 128, 1), (128, 256, 1), (128, 256, 2)]
    if mode == "gpu":
        llm_grid.extend([(128, 512, 1), (256, 512, 1), (256, 512, 2)])

    for d_r, n_exp, top_k in llm_grid:
        rng = np.random.default_rng(4242 + d_r)
        G = rng.standard_normal((X_tr_full.shape[1], d_r))
        Q, _ = np.linalg.qr(G)
        X_tr_r = X_tr_full @ Q
        X_ho_r = X_ho_full @ Q
        key = f"llm_{model_id.split('/')[-1]}_d{d_r}_E{n_exp}_top{top_k}"
        results["llm_sweeps"][key] = benchmark_router_modes(
            X_tr_r,
            X_ho_r,
            n_experts=n_exp,
            top_k=top_k,
            gamma=0.5,
            seeds=(0, 1, 2),
            pack_steps=320 if n_exp <= 256 else 220,
        )

    results["wall_sec"] = round(time.perf_counter() - t0, 2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Suite C overcomplete MoE router benchmarks.")
    ap.add_argument("--mode", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or (ROOT / "results" / f"suite_c_moe_{args.mode}.json")
    rep = run_suite_c(mode=args.mode, out_path=out)
    print(f"Suite C ({args.mode}) complete in {rep['wall_sec']:.1f}s -> {out}")
    for section in ("isotropic_sweeps", "llm_sweeps"):
        for k, cell in rep[section].items():
            print(f"=== {k} (eff_rank={cell['train_eff_rank']:.1f}) ===")
            for mname, ms in cell["modes"].items():
                print(
                    f"  {mname:26s} s+={ms['router_s_plus_mean']:.4f} "
                    f"margin={ms['mean_top1_margin_mean']:.4f} "
                    f"H={ms['norm_load_entropy_mean']:.4f} "
                    f"dead={ms['dead_experts_mean']:4.1f} "
                    f"peak={ms['peak_load_ratio_mean']:.2f}x "
                    f"stab={ms['stability_015_mean']:.3f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

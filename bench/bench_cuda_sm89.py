#!/usr/bin/env python3
"""Phase 2: Dynamic sm_89 CUDA NVRTC compilation, 100,000-vector CUDA-vs-CPU parity,
and tiled N = 8k..32k Gram repulsion + fused JumpReLU/BatchTopK throughput benchmarks.

MUST ONLY be executed after confirming RTX 4070 Ti SUPER quiescence (Wall 1).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from relu_cone.cuda_nvrtc import CudaNvrtcRunner, audit_cuda_source
from relu_cone.native import asym_cone_grad_native, jumprelu_encode_native
from relu_cone.packing import normalize_rows

ROOT = Path(__file__).resolve().parents[1]


def run_100k_cuda_vs_cpu_parity(runner: CudaNvrtcRunner) -> dict[str, Any]:
    """Verify <= 1e-6 float32 parity and 0 exact support mismatches across 100,000 vectors."""
    n_vec, n_lat, d = 100_000, 64, 37
    rng = np.random.default_rng(20261215)
    W = normalize_rows(rng.standard_normal((n_lat, d))).astype(np.float32)
    W[1] = -W[0]
    W[2] = normalize_rows((W[0] + 1e-3 * rng.standard_normal(d))[None, :])[0].astype(np.float32)
    b = (0.02 * rng.standard_normal(n_lat)).astype(np.float32)
    theta = (0.18 + 0.04 * np.abs(rng.standard_normal(n_lat))).astype(np.float32)

    X = normalize_rows(rng.standard_normal((n_vec, d))).astype(np.float32)
    X[0] = W[0]
    X[1] = -W[0]
    X[2] = 0.0
    X[3] = (1e-6 * rng.standard_normal(d)).astype(np.float32)

    chunk = 10_000
    max_z_err_avx512 = 0.0
    max_z_err_scalar = 0.0
    mask_mis_avx512 = 0
    mask_mis_scalar = 0

    for off in range(0, n_vec, chunk):
        Xc = X[off : off + chunk]
        z_gpu, m_gpu = runner.jumprelu_encode(Xc, W, b, theta)
        z_a5, m_a5 = jumprelu_encode_native(Xc, W, b, theta, isa="avx512")
        z_sc, m_sc = jumprelu_encode_native(Xc, W, b, theta, isa="scalar")

        max_z_err_avx512 = max(max_z_err_avx512, float(np.max(np.abs(z_gpu - z_a5))))
        max_z_err_scalar = max(max_z_err_scalar, float(np.max(np.abs(z_gpu - z_sc))))
        mask_mis_avx512 += int(np.sum(m_gpu != m_a5))
        mask_mis_scalar += int(np.sum(m_gpu != m_sc))

    # Tiled Gram repulsion gradient parity across normal & non-multiple dims (d = 32, 63, 128)
    grad_parity: dict[str, Any] = {}
    for dg in (32, 63, 128):
        U = normalize_rows(rng.standard_normal((256, dg))).astype(np.float32)
        U[1] = -U[0]
        g_gpu = runner.asym_cone_grad(U, beta=20.0, lam_gap=10.0, lam_neg=5.0)
        g_a5 = asym_cone_grad_native(U, beta=20.0, lam_gap=10.0, lam_neg=5.0, isa="avx512")
        g_sc = asym_cone_grad_native(U, beta=20.0, lam_gap=10.0, lam_neg=5.0, isa="scalar")
        grad_parity[f"n256_d{dg}"] = {
            "max_err_vs_avx512": float(np.max(np.abs(g_gpu - g_a5))),
            "max_err_vs_scalar": float(np.max(np.abs(g_gpu - g_sc))),
        }

    # BatchTopK fused kernel parity against CPU float32 thresholded reference
    tau_b = 0.22
    zb_gpu, mb_gpu = runner.batchtopk_encode(X[:4096], W, b, tau_b)
    zb_cpu, mb_cpu = jumprelu_encode_native(
        X[:4096], W, b, np.full(n_lat, tau_b, dtype=np.float32), isa="avx512"
    )
    btk_err = float(np.max(np.abs(zb_gpu - zb_cpu)))
    btk_mis = int(np.sum(mb_gpu != mb_cpu))

    passed = (
        max_z_err_avx512 <= 1e-6
        and max_z_err_scalar <= 1e-6
        and mask_mis_avx512 == 0
        and mask_mis_scalar == 0
        and btk_err <= 1e-6
        and btk_mis == 0
        and all(v["max_err_vs_avx512"] <= 1e-6 for v in grad_parity.values())
    )
    return {
        "passed": passed,
        "n_vec": n_vec,
        "n_lat": n_lat,
        "d": d,
        "jumprelu_max_err_vs_avx512": max_z_err_avx512,
        "jumprelu_max_err_vs_scalar": max_z_err_scalar,
        "jumprelu_mask_mismatches_vs_avx512": mask_mis_avx512,
        "jumprelu_mask_mismatches_vs_scalar": mask_mis_scalar,
        "batchtopk_max_err_vs_avx512": btk_err,
        "batchtopk_mask_mismatches_vs_avx512": btk_mis,
        "grad_parity": grad_parity,
    }


def benchmark_sm89_kernels(runner: CudaNvrtcRunner) -> dict[str, Any]:
    """Benchmark tiled N = 8k..32k Gram repulsion & fused JumpReLU/BatchTopK kernels on sm_89."""
    rng = np.random.default_rng(4242)
    grad_sweeps: list[dict[str, Any]] = []

    # Tiled O(N*d) Gram repulsion sweep from N = 4k through N = 32k (dense N x N would need 4 GiB!)
    for n, d in ((4096, 128), (8192, 128), (16384, 128), (32768, 128), (8192, 512)):
        U = normalize_rows(rng.standard_normal((n, d))).astype(np.float32)
        # Warmup to lock P0 clocks
        _ = runner.asym_cone_grad(U, beta=20.0, lam_gap=8.0, lam_neg=4.0)
        reps = 3 if n >= 16384 else 5
        times_ms: list[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = runner.asym_cone_grad(U, beta=20.0, lam_gap=8.0, lam_neg=4.0)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times_ms))
        # 3 passes of N^2 dot products + 1 axpy pass ~ 8 * N^2 * d FLOPs
        gflops = (8.0 * float(n) * float(n) * float(d)) / (med_ms * 1e6)
        dense_gram_mib = (float(n) * float(n) * 4.0) / (1024.0 * 1024.0)
        tiled_vram_mib = (2.0 * float(n) * float(d) * 4.0) / (1024.0 * 1024.0)
        grad_sweeps.append(
            {
                "n": n,
                "d": d,
                "median_ms": round(med_ms, 3),
                "effective_gflops": round(gflops, 2),
                "tiled_vram_mib": round(tiled_vram_mib, 2),
                "avoided_dense_gram_mib": round(dense_gram_mib, 2),
                "vram_reduction_x": round(dense_gram_mib / max(tiled_vram_mib, 1e-6), 1),
            }
        )

    # Fused JumpReLU / BatchTopK encoder throughput benchmark vs AVX-512 CPU
    enc_sweeps: list[dict[str, Any]] = []
    for n_vec, n_lat, d in ((2048, 2048, 128), (2048, 8192, 128), (1024, 16384, 256)):
        X = normalize_rows(rng.standard_normal((n_vec, d))).astype(np.float32)
        W = normalize_rows(rng.standard_normal((n_lat, d))).astype(np.float32)
        b = np.zeros(n_lat, dtype=np.float32)
        th = np.full(n_lat, 0.25, dtype=np.float32)
        # Warmup GPU
        _ = runner.jumprelu_encode(X, W, b, th)
        _ = runner.batchtopk_encode(X, W, b, 0.25)

        t_jr: list[float] = []
        t_btk: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = runner.jumprelu_encode(X, W, b, th)
            t_jr.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            _ = runner.batchtopk_encode(X, W, b, 0.25)
            t_btk.append((time.perf_counter() - t0) * 1000.0)

        cpu_ms: float | None = None
        if n_vec == 2048 and n_lat == 2048 and d == 128:
            t_cpu: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = jumprelu_encode_native(X, W, b, th, isa="avx512")
                t_cpu.append((time.perf_counter() - t0) * 1000.0)
            cpu_ms = float(np.median(t_cpu))

        med_jr = float(np.median(t_jr))
        med_btk = float(np.median(t_btk))
        enc_sweeps.append(
            {
                "n_vec": n_vec,
                "n_lat": n_lat,
                "d": d,
                "jumprelu_sm89_ms": round(med_jr, 3),
                "batchtopk_sm89_ms": round(med_btk, 3),
                "avx512_cpu_ms": round(cpu_ms, 3) if cpu_ms is not None else None,
                "sm89_vs_avx512_speedup": round(cpu_ms / med_jr, 2) if cpu_ms is not None else None,
            }
        )

    return {"tiled_gram_grad": grad_sweeps, "fused_sparse_encode": enc_sweeps}


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile, verify, and benchmark sm_89 NVRTC kernels.")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "cuda_sm89_bench.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    static_audit = audit_cuda_source()
    if not static_audit["ok"]:
        raise RuntimeError(f"CUDA static audit failed: {static_audit}")

    with CudaNvrtcRunner(arch="compute_89") as runner:
        parity = run_100k_cuda_vs_cpu_parity(runner)
        if not parity["passed"]:
            raise RuntimeError(f"CUDA 100k parity FAILED: {parity}")
        bench = benchmark_sm89_kernels(runner)
        ptx_bytes = len(runner.ptx)

    report = {
        "status": "PASS",
        "arch": "compute_89",
        "ptx_bytes": ptx_bytes,
        "static_audit": static_audit,
        "parity_100k": parity,
        "benchmarks": bench,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"PASS sm_89 NVRTC ({ptx_bytes} B PTX): 100k parity max_err={parity['jumprelu_max_err_vs_avx512']:.3e}, "
        f"mask_mismatches={parity['jumprelu_mask_mismatches_vs_avx512']}"
    )
    for row in bench["tiled_gram_grad"]:
        print(
            f"  [GramGrad] N={row['n']:5d} d={row['d']:3d}: {row['median_ms']:7.2f} ms "
            f"({row['effective_gflops']:6.1f} GFLOP/s, VRAM {row['tiled_vram_mib']:.1f} MiB vs dense {row['avoided_dense_gram_mib']:.1f} MiB)"
        )
    for row in bench["fused_sparse_encode"]:
        sp_s = (
            f" ({row['sm89_vs_avx512_speedup']}x vs AVX-512)"
            if row["sm89_vs_avx512_speedup"]
            else ""
        )
        print(
            f"  [Encode] B={row['n_vec']} N={row['n_lat']:5d} d={row['d']:3d}: "
            f"JumpReLU={row['jumprelu_sm89_ms']:.2f} ms, BatchTopK={row['batchtopk_sm89_ms']:.2f} ms{sp_s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

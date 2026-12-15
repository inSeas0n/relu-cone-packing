"""CUDA NVRTC static audit and optional GPU parity test (skips cleanly at 0 B GPU)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from relu_cone.cuda_nvrtc import CudaNvrtcRunner, audit_cuda_source
from relu_cone.native import asym_cone_grad_native, jumprelu_encode_native, native_available
from relu_cone.packing import normalize_rows


def _gpu_test_enabled() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        return False
    return os.environ.get("RELU_CONE_RUN_CUDA_TESTS", "0") == "1"


def test_zero_header_cuda_static_contract() -> None:
    aud = audit_cuda_source()
    assert aud["ok"] is True
    assert aud["include_count"] == 0


@pytest.mark.skipif(
    not (_gpu_test_enabled() and native_available()),
    reason="Set RELU_CONE_RUN_CUDA_TESTS=1 on quiescent GPU to run live sm_89 NVRTC parity",
)
def test_cuda_sm89_vs_avx512_parity() -> None:
    rng = np.random.default_rng(2026)
    U = normalize_rows(rng.standard_normal((256, 64))).astype(np.float32)
    U[1] = -U[0]

    X = normalize_rows(rng.standard_normal((2000, 37))).astype(np.float32)
    W = normalize_rows(rng.standard_normal((64, 37))).astype(np.float32)
    W[1] = -W[0]
    X[0] = W[0]
    X[1] = -W[0]
    X[2] = 0.0
    b = (0.02 * rng.standard_normal(64)).astype(np.float32)
    theta = (0.18 + 0.04 * np.abs(rng.standard_normal(64))).astype(np.float32)

    g_cpu = asym_cone_grad_native(U, beta=20.0, lam_gap=8.0, lam_neg=4.0, isa="avx512")
    z_cpu, m_cpu = jumprelu_encode_native(X, W, b, theta, isa="avx512")

    with CudaNvrtcRunner() as runner:
        g_gpu = runner.asym_cone_grad(U, beta=20.0, lam_gap=8.0, lam_neg=4.0)
        z_gpu, m_gpu = runner.jumprelu_encode(X, W, b, theta)

    assert float(np.max(np.abs(g_cpu - g_gpu))) <= 1e-6
    assert float(np.max(np.abs(z_cpu - z_gpu))) <= 1e-6
    assert int(np.sum(m_cpu != m_gpu)) == 0

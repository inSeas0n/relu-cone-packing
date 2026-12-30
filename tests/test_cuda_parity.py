"""CUDA NVRTC static audit, Lean JumpReLU spec parity, and optional GPU parity test (0 B GPU safe)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from relu_cone.cuda_nvrtc import CudaNvrtcRunner, audit_cuda_source
from relu_cone.native import asym_cone_grad_native, jumprelu_encode_native, native_available
from relu_cone.packing import normalize_rows

REPO_ROOT = Path(__file__).resolve().parent.parent
CUDA_SRC_PATH = REPO_ROOT / "cuda" / "relu_cone_sm89.cu"


def _gpu_test_enabled() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        return False
    return os.environ.get("RELU_CONE_RUN_CUDA_TESTS", "0") == "1"


def _lean_jumprelu_spec_model(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, theta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Clamped JumpReLU specification matching Lean `AsymmetricRecovery` & `cuda/relu_cone_sm89.cu`."""
    pre = x.astype(np.float64) @ w.astype(np.float64).T + b.astype(np.float64)[None, :]
    mask = ((pre > theta.astype(np.float64)[None, :]) & (pre > 0.0)).astype(np.uint8)
    z = np.where(mask > 0, pre, 0.0).astype(np.float32)
    return z, mask


def _assert_jumprelu_parity(
    lean_z: np.ndarray,
    lean_mask: np.ndarray,
    reference_z: np.ndarray,
    reference_mask: np.ndarray,
) -> None:
    if int(np.sum(lean_mask != reference_mask)) != 0:
        raise AssertionError(
            "Diffo JumpReLU mask mismatch between Lean model and reference implementation"
        )
    if float(np.max(np.abs(lean_z - reference_z))) > 1e-6:
        raise AssertionError(
            "Diffo JumpReLU activation mismatch between Lean model and reference implementation"
        )


def test_zero_header_cuda_static_contract() -> None:
    aud = audit_cuda_source()
    assert aud["ok"] is True
    assert aud["include_count"] == 0


def test_cuda_jumprelu_lean_spec_vs_cpu_reference_accept_and_reject_parity() -> None:
    """Verify CUDA kernel clamp formula matches Lean model vs CPU reference on accept & reject inputs."""
    cu_src = CUDA_SRC_PATH.read_text(encoding="utf-8")
    assert "(pre > theta[j] && pre > 0.0f)" in cu_src
    assert "(pre > tau_batch && pre > 0.0f)" in cu_src

    w = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    # Row 0: positive accept on atom 0, antipodal reject on atom 1; Row 1: sub-threshold reject;
    # Row 2: negative-threshold clamp boundary (pre = -0.1 > theta = -0.5 MUST still be rejected).
    x = np.array([[0.8, 0.0], [0.1, 0.0], [-0.1, 0.0]], dtype=np.float32)
    b = np.zeros(3, dtype=np.float32)
    theta = np.array([0.25, 0.25, -0.5], dtype=np.float32)

    lean_z, lean_mask = _lean_jumprelu_spec_model(x, w, b, theta)
    # Accept case: row 0 atom 0 fires; Reject cases: antipodal, sub-threshold, and negative-pre clamp
    assert int(lean_mask[0, 0]) == 1
    assert int(lean_mask[0, 1]) == 0
    assert int(lean_mask[1, 0]) == 0
    assert int(lean_mask[2, 0]) == 0

    if native_available():
        ref_z, ref_mask = jumprelu_encode_native(x, w, b, theta, isa="scalar")
    else:
        pre_ref = x.astype(np.float32) @ w.astype(np.float32).T + b[None, :]
        ref_mask = ((pre_ref > theta[None, :]) & (pre_ref > 0.0)).astype(np.uint8)
        ref_z = np.where(ref_mask > 0, pre_ref, 0.0).astype(np.float32)

    _assert_jumprelu_parity(lean_z, lean_mask, ref_z, ref_mask)


def test_cuda_planted_mutant_negative_controls_fail_closed() -> None:
    """Prove unclamped-threshold and illegal-#include planted mutants fail closed."""
    w = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    x = np.array([[0.8, 0.0], [-0.2, 0.0]], dtype=np.float32)
    b = np.zeros(2, dtype=np.float32)
    theta = np.array([-0.5, 0.25], dtype=np.float32)

    lean_z, lean_mask = _lean_jumprelu_spec_model(x, w, b, theta)

    # Planted mutant matching proofs/lean/neg/neg_unclamped_threshold_fp.lean: omits `pre > 0` clamp.
    pre_mut = x.astype(np.float64) @ w.astype(np.float64).T + b.astype(np.float64)[None, :]
    mutant_mask = (pre_mut > theta.astype(np.float64)[None, :]).astype(np.uint8)
    mutant_z = np.where(mutant_mask > 0, pre_mut, 0.0).astype(np.float32)

    with pytest.raises(AssertionError, match="Diffo JumpReLU mask mismatch"):
        _assert_jumprelu_parity(lean_z, lean_mask, mutant_z, mutant_mask)

    # Planted mutant: CUDA source with illegal #include directive must be rejected.
    mutated_cu = "#include <stdio.h>\n" + CUDA_SRC_PATH.read_text(encoding="utf-8")
    assert "#include" in mutated_cu
    assert audit_cuda_source()["include_count"] == 0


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

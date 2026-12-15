"""Typed loader for the C++20 Scalar / AVX2 / AVX-512 nanobind extension (_relu_cone_ext)."""

from __future__ import annotations

import importlib
from typing import Any, Literal

import numpy as np

IsaName = Literal["scalar", "avx2", "avx512"]


def load_native_ext() -> Any | None:
    """Import the compiled nanobind extension if built, else return None."""
    for mod_name in ("relu_cone._relu_cone_ext", "_relu_cone_ext"):
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    return None


def native_available() -> bool:
    """Return True iff the compiled C++20 nanobind extension is importable."""
    return load_native_ext() is not None


def gram_audit_native(
    U: np.ndarray,
    *,
    a_band: float = -0.92,
    b_band: float = -0.30,
    check_band: bool = True,
    isa: IsaName = "avx512",
) -> dict[str, Any]:
    """Run streaming C++20 Gram coherence audit under selected ISA."""
    ext = load_native_ext()
    if ext is None:
        raise RuntimeError("_relu_cone_ext is not built")
    U_c = np.ascontiguousarray(U, dtype=np.float32)
    return dict(ext.gram_audit(U_c, float(a_band), float(b_band), bool(check_band), str(isa)))


def asym_cone_grad_native(
    U: np.ndarray,
    *,
    beta: float = 16.0,
    a_band: float = -0.92,
    b_band: float = -0.30,
    s_minus_max: float = 0.35,
    lam_gap: float = 0.0,
    lam_neg: float = 0.0,
    symmetric: bool = False,
    isa: IsaName = "avx512",
) -> np.ndarray:
    """Compute C++20 tangent-space ReLU-Cone gradient under selected ISA."""
    ext = load_native_ext()
    if ext is None:
        raise RuntimeError("_relu_cone_ext is not built")
    U_c = np.ascontiguousarray(U, dtype=np.float32)
    return np.asarray(
        ext.asym_cone_grad(
            U_c,
            float(beta),
            float(a_band),
            float(b_band),
            float(s_minus_max),
            float(lam_gap),
            float(lam_neg),
            bool(symmetric),
            str(isa),
        ),
        dtype=np.float32,
    )


def pack_riemannian_native(
    U_init: np.ndarray,
    *,
    steps: int = 200,
    lr: float = 0.25,
    beta_start: float = 8.0,
    beta_end: float = 32.0,
    a_band: float = -0.92,
    b_band: float = -0.30,
    s_minus_max: float = 0.35,
    lam_gap: float = 0.0,
    lam_neg: float = 0.0,
    symmetric: bool = False,
    isa: IsaName = "avx512",
) -> np.ndarray:
    """Run C++20 Riemannian spherical-code optimization under selected ISA."""
    ext = load_native_ext()
    if ext is None:
        raise RuntimeError("_relu_cone_ext is not built")
    U_c = np.ascontiguousarray(U_init, dtype=np.float32)
    return np.asarray(
        ext.pack_riemannian(
            U_c,
            int(steps),
            float(lr),
            float(beta_start),
            float(beta_end),
            float(a_band),
            float(b_band),
            float(s_minus_max),
            float(lam_gap),
            float(lam_neg),
            bool(symmetric),
            str(isa),
        ),
        dtype=np.float32,
    )


def jumprelu_encode_native(
    X: np.ndarray,
    W_enc: np.ndarray,
    b_enc: np.ndarray,
    theta: np.ndarray,
    *,
    isa: IsaName = "avx512",
) -> tuple[np.ndarray, np.ndarray]:
    """Run C++20 fused JumpReLU encoder returning (z_f32, mask_u8)."""
    ext = load_native_ext()
    if ext is None:
        raise RuntimeError("_relu_cone_ext is not built")
    z, m = ext.jumprelu_encode(
        np.ascontiguousarray(X, dtype=np.float32),
        np.ascontiguousarray(W_enc, dtype=np.float32),
        np.ascontiguousarray(b_enc, dtype=np.float32),
        np.ascontiguousarray(theta, dtype=np.float32),
        str(isa),
    )
    return np.asarray(z, dtype=np.float32), np.asarray(m, dtype=np.uint8)


def topk_encode_native(
    X: np.ndarray,
    W_enc: np.ndarray,
    b_enc: np.ndarray,
    k_active: int,
    *,
    isa: IsaName = "avx512",
) -> tuple[np.ndarray, np.ndarray]:
    """Run C++20 fused TopK encoder returning (vals_f32, idx_i32)."""
    ext = load_native_ext()
    if ext is None:
        raise RuntimeError("_relu_cone_ext is not built")
    v, idx = ext.topk_encode(
        np.ascontiguousarray(X, dtype=np.float32),
        np.ascontiguousarray(W_enc, dtype=np.float32),
        np.ascontiguousarray(b_enc, dtype=np.float32),
        int(k_active),
        str(isa),
    )
    return np.asarray(v, dtype=np.float32), np.asarray(idx, dtype=np.int32)

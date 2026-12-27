"""Tests for spherical packing, Gram auditing, and C++20 Scalar/AVX2/AVX-512 parity."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from relu_cone.cuda_nvrtc import audit_cuda_source
from relu_cone.native import (
    asym_cone_grad_native,
    gram_audit_native,
    jumprelu_encode_native,
    native_available,
    pack_riemannian_native,
    topk_encode_native,
)
from relu_cone.packing import (
    cross_polytope,
    gram_audit,
    normalize_rows,
    pack_spherical_code,
    regular_simplex,
)


def test_exact_algebraic_codes() -> None:
    cp = cross_polytope(8)
    g_cp = gram_audit(cp)
    assert cp.shape == (16, 8)
    assert g_cp.max_s_plus <= 1e-12
    assert abs(g_cp.max_s_minus - 1.0) <= 1e-12

    sx = regular_simplex(8)
    g_sx = gram_audit(sx)
    assert sx.shape == (9, 8)
    assert abs(g_sx.max_s_plus - (-1.0 / 8.0)) <= 1e-12


def test_one_sided_beats_sym_welch_coherence() -> None:
    U_sym = pack_spherical_code(64, 16, mode="sym_welch", seed=0, steps=200)
    U_one = pack_spherical_code(64, 16, mode="one_sided", seed=0, steps=200)
    assert gram_audit(U_one).max_s_plus < gram_audit(U_sym).max_s_plus - 0.03


def test_cuda_source_has_zero_includes() -> None:
    aud = audit_cuda_source()
    assert aud["ok"] is True
    assert aud["include_count"] == 0
    assert aud["missing_kernels"] == []


@pytest.mark.skipif(not native_available(), reason="_relu_cone_ext native module not built")
def test_cpp_cross_isa_python_reference_parity() -> None:
    rng = np.random.default_rng(2026)
    n_vec, n_lat, d = 2000, 64, 37
    X = normalize_rows(rng.standard_normal((n_vec, d))).astype(np.float32)
    W = normalize_rows(rng.standard_normal((n_lat, d))).astype(np.float32)
    # Antipodal, collinear, zero extremes
    W[1] = -W[0]
    X[0] = W[0]
    X[1] = -W[0]
    X[2] = 0.0
    b = (0.02 * rng.standard_normal(n_lat)).astype(np.float32)
    theta = (0.18 + 0.04 * np.abs(rng.standard_normal(n_lat))).astype(np.float32)

    z_sc, m_sc = jumprelu_encode_native(X, W, b, theta, isa="scalar")
    z_a2, m_a2 = jumprelu_encode_native(X, W, b, theta, isa="avx2")
    z_a5, m_a5 = jumprelu_encode_native(X, W, b, theta, isa="avx512")

    assert float(np.max(np.abs(z_sc - z_a2))) <= 1e-6
    assert float(np.max(np.abs(z_sc - z_a5))) <= 1e-6
    assert int(np.sum(m_sc != m_a2)) == 0
    assert int(np.sum(m_sc != m_a5)) == 0

    # Compare against NumPy float64 reference
    pre_ref = X.astype(np.float64) @ W.astype(np.float64).T + b.astype(np.float64)[None, :]
    m_ref = ((pre_ref > theta.astype(np.float64)[None, :]) & (pre_ref > 0.0)).astype(np.uint8)
    z_ref = np.where(m_ref > 0, pre_ref, 0.0).astype(np.float32)
    assert float(np.max(np.abs(z_a5 - z_ref))) <= 1e-6
    assert int(np.sum(m_a5 != m_ref)) == 0

    # TopK cross-ISA parity
    tv_sc, ti_sc = topk_encode_native(X, W, b, k_active=8, isa="scalar")
    tv_a5, ti_a5 = topk_encode_native(X, W, b, k_active=8, isa="avx512")
    assert float(np.max(np.abs(tv_sc - tv_a5))) <= 1e-6
    assert int(np.sum(ti_sc != ti_a5)) == 0

    # Gradient & Gram audit parity
    g_sc = asym_cone_grad_native(W, beta=20.0, lam_gap=8.0, lam_neg=4.0, isa="scalar")
    g_a5 = asym_cone_grad_native(W, beta=20.0, lam_gap=8.0, lam_neg=4.0, isa="avx512")
    assert float(np.max(np.abs(g_sc - g_a5))) <= 1e-6

    ga_sc = gram_audit_native(W, isa="scalar")
    ga_a5 = gram_audit_native(W, isa="avx512")
    assert abs(float(ga_sc["max_s_plus"]) - float(ga_a5["max_s_plus"])) <= 1e-6
    assert ga_sc["band_violations"] == ga_a5["band_violations"]

    U_packed = pack_riemannian_native(W, steps=20, lr=0.2, isa="avx512")
    assert gram_audit_native(U_packed, isa="avx512")["max_s_plus"] < ga_a5["max_s_plus"]


def test_invalid_inputs_and_perturbed_witness_rejected() -> None:
    """Verify reject/negative boundary conditions and exact-zero drift on algebraic codes."""
    with pytest.raises(ValueError, match="at least 2 vectors"):
        gram_audit(np.ones((1, 8), dtype=np.float64))

    cp = cross_polytope(8)
    g_clean = gram_audit(cp)
    max_abs_drift = abs(g_clean.max_s_plus - 0.0)
    assert max_abs_drift == 0.0

    # Adversarial perturbation breaks exact zero-coherence orthogonality and must be rejected.
    cp_perturbed = cp.copy()
    cp_perturbed[0, 1] += 0.25
    cp_perturbed = normalize_rows(cp_perturbed)
    g_bad = gram_audit(cp_perturbed)
    rejected = g_bad.max_s_plus > 1e-2
    assert rejected is True


def _lean_cross_polytope_spec_accepts(u: np.ndarray, s_plus_bound: float) -> bool:
    """Lean `AsymmetricRecovery.cross_polytope_universal` / `simplex_universal` upper-coherence predicate."""
    gram = u @ u.T
    off_diag = gram[~np.eye(u.shape[0], dtype=bool)]
    return bool(float(np.max(off_diag)) <= s_plus_bound + 1e-12)


def _assert_packing_model_reference_parity(
    cases: list[tuple[str, np.ndarray, float, bool]],
    reference_max_s_plus: Callable[[np.ndarray], float],
) -> None:
    for case_id, u, bound, expected_accept in cases:
        lean_ok = _lean_cross_polytope_spec_accepts(u, bound)
        assert lean_ok is expected_accept, f"Lean model mismatch on {case_id}"
        ref_val = float(reference_max_s_plus(u))
        ref_ok = ref_val <= bound + 1e-12
        if ref_ok != lean_ok:
            raise AssertionError(
                f"Diffo packing parity mismatch on {case_id}: lean={lean_ok} != reference={ref_ok} (s+={ref_val})"
            )


def test_lean_model_vs_reference_accept_reject_and_planted_mutant_negative_control() -> None:
    """Verify Lean algebraic-code model vs `gram_audit` reference parity and fail-closed mutant rejection."""
    cp = cross_polytope(8)
    sx = regular_simplex(8)
    cp_bad = cp.copy()
    cp_bad[0, 1] += 0.25
    cp_bad = normalize_rows(cp_bad)

    cases: list[tuple[str, np.ndarray, float, bool]] = [
        ("accept_cross_polytope_d8", cp, 0.0, True),
        ("accept_regular_simplex_d8", sx, -1.0 / 8.0, True),
        ("reject_perturbed_cross_polytope", cp_bad, 0.0, False),
    ]

    _assert_packing_model_reference_parity(cases, lambda u: gram_audit(u).max_s_plus)

    # Planted mutant: defective reference using min(off-diag) instead of max(off-diag) MUST fail closed.
    def _mutant_min_coherence_reference(u: np.ndarray) -> float:
        gram = u @ u.T
        off_diag = gram[~np.eye(u.shape[0], dtype=bool)]
        return float(np.min(off_diag))

    with pytest.raises(AssertionError, match="reject_perturbed_cross_polytope"):
        _assert_packing_model_reference_parity(cases, _mutant_min_coherence_reference)

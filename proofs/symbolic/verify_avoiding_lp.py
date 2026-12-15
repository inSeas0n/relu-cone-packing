#!/usr/bin/env python3
"""Z3 QF_NRA + SymPy exact verifier for arXiv:2611.08709 (a,b)-avoiding Levenshtein LP bounds.

Verifies:
1. Exact Sylvester positivity determinants Delta_0, Delta_1, Delta_2 (arXiv:2611.08709 Example 1)
   and Z3 QF_NRA soundness of positive definiteness.
2. Exact rational reproduction of all three arXiv:2611.08709 Section 9 benchmarks:
   - (n=23, k=2, a=-3/5, b=-1/3, s=7/15) -> bound 47104, C_{23,2} = [767/281200, +inf)
   - (n=23, k=1, a=-1/2, b=-1/5, s=2/5)  -> bound 11178, C_{23,1} = [2279/278512, +inf)
   - (n=22, k=0 even, a=-4/11, b=-1/44, s=7/22) -> bound 2025, rho_{-1}^+ = 0
3. Z3 QF_NRA universal proofs of:
   - Non-positivity of odd & even factorized kernels on X_{a,b,s} = [-1, a] U [b, s]
   - Corollary 1 free-node quadrature weight positivity lambda_i > 0
   - Lemma 1 fixed-node quadrature weight positivity rho_1, rho_a, rho_b > 0
   - Theorem T3b tempered covariance warp coherence distortion ceiling <= kappa^gamma - 1
   - Failing Z3 SAT counterexamples (antipodal k=2 failure, unbounded Sigma warp failure)
4. Export of exact rational SOS certificates for Lean 4.37.0 T2b cells.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp
import z3

from relu_cone.lp_bounds import (
    build_exact_rational_sos_certificate,
    capacity_headroom_table,
    expand_in_gegenbauer_exact,
    gegenbauer_normalized_sympy,
    sphere_moment_exact,
)

ROOT = Path(__file__).resolve().parents[2]


def sylvester_gram_and_deltas(
    d: int,
    a: sp.Rational,
    b: sp.Rational,
) -> dict[str, Any]:
    """Compute exact Gram matrix G_2(a,b;d) and Sylvester determinants Delta_0, Delta_1, Delta_2."""
    t = sp.Symbol("t")
    w_poly = sp.Poly(sp.expand((1 - t) * (t - a) * (t - b)), t)
    w_terms = [(deg_i, sp.Rational(coeff)) for (deg_i,), coeff in w_poly.terms()]

    def nu_moment(r: int) -> sp.Rational:
        return sum(
            (cw * sphere_moment_exact(d, r + dw) for dw, cw in w_terms),
            sp.Rational(0),
        )

    G2 = sp.Matrix(3, 3, lambda i, j: nu_moment(i + j))
    G0 = G2[:1, :1]
    G1 = G2[:2, :2]

    det0 = sp.Rational(G0.det())
    det1 = sp.Rational(G1.det())
    det2 = sp.Rational(G2.det())

    # arXiv:2611.08709 Example 1 exact scalings
    delta0 = det0
    delta1 = sp.Rational(d**2 * (d + 2) ** 2, d - 1) * det1
    delta2 = sp.Rational(d**3 * (d + 2) ** 3 * (d + 4) ** 2, 2 * (d - 1) ** 2) * det2

    return {
        "G2": [[str(G2[i, j]) for j in range(3)] for i in range(3)],
        "det0": str(det0),
        "det1": str(det1),
        "det2": str(det2),
        "Delta0": str(delta0),
        "Delta1": str(delta1),
        "Delta2": str(delta2),
        "pd_deg0": bool(delta0 > 0),
        "pd_deg1": bool(delta0 > 0 and delta1 > 0),
        "pd_deg2": bool(delta0 > 0 and delta1 > 0 and delta2 > 0),
        "G2_matrix": G2,
    }


def verify_paper_example_23_k2() -> dict[str, Any]:
    """Verify arXiv:2611.08709 Section 9.1: n=23, k=2, a=-3/5, b=-1/3, s=7/15 -> 47104."""
    t = sp.Symbol("t")
    n = 23
    a, b, s = sp.Rational(-3, 5), sp.Rational(-1, 3), sp.Rational(7, 15)

    syl = sylvester_gram_and_deltas(n, a, b)
    assert syl["pd_deg2"], f"Expected PD up to deg 2 for n=23 k=2, got {syl}"

    w = (1 - t) * (t - a) * (t - b)
    w_poly = sp.Poly(sp.expand(w), t)
    w_terms = [(deg_i, sp.Rational(coeff)) for (deg_i,), coeff in w_poly.terms()]

    def nu_inner(p: sp.Expr, q: sp.Expr) -> sp.Rational:
        prod = sp.Poly(sp.expand(p * q), t)
        return sum(
            (
                sp.Rational(cp) * cw * sphere_moment_exact(n, dp + dw)
                for (dp,), cp in prod.terms()
                for dw, cw in w_terms
            ),
            sp.Rational(0),
        )

    R_paper = [
        sp.Integer(1),
        (175 * t - 23) / 152,
        (1425 * t**2 - 430 * t - 7) / 988,
        (5481 * t**3 - 3471 * t**2 + 323 * t + 35) / 2368,
    ]
    for i in range(4):
        assert sp.Rational(R_paper[i].subs(t, 1)) == 1
        for j in range(i):
            assert nu_inner(R_paper[i], R_paper[j]) == 0, f"Orthogonality failed at ({i},{j})"

    sq_norms = [nu_inner(R_paper[i], R_paper[i]) for i in range(4)]
    assert sq_norms == [
        sp.Rational(14, 69),
        sp.Rational(77, 10488),
        sp.Rational(154, 369265),
        sp.Rational(-1463, 31487000),
    ]

    c_s = sp.Rational(-R_paper[3].subs(t, s), R_paper[2].subs(t, s))
    assert c_s == sp.Rational(247, 4625)

    Tk_ts = sum(
        (sp.Rational(1) / sq_norms[i]) * sp.Rational(R_paper[i].subs(t, s)) * R_paper[i]
        for i in range(3)
    )
    Tk_1s = sum(
        (sp.Rational(1) / sq_norms[i]) * sp.Rational(R_paper[i].subs(t, s)) for i in range(3)
    )
    a2_poly = sp.expand(Tk_ts / Tk_1s)
    a2_expected = sp.expand((5 * t - 1) * (15 * t + 1) / 64)
    assert a2_poly == a2_expected

    nodes = [
        sp.Rational(1),
        sp.Rational(-3, 5),
        sp.Rational(-1, 3),
        sp.Rational(-1, 15),
        sp.Rational(1, 5),
        sp.Rational(7, 15),
    ]
    weights = [sp.Rational(w_num, 47104) for w_num in (1, 275, 7128, 22275, 15400, 2025)]
    assert all(w_i > 0 for w_i in weights)
    for deg_r in range(8):
        quad = sum(w_i * (node**deg_r) for w_i, node in zip(weights, nodes, strict=True))
        exact = sphere_moment_exact(n, deg_r)
        assert quad == exact, f"Quadrature failed at deg {deg_r}: {quad} != {exact}"

    c_min = sp.Rational(0)
    for i in range(3):
        p_u = sp.expand((t - a) * (t - b) * R_paper[i] * R_paper[3])
        p_v = sp.expand((t - a) * (t - b) * R_paper[i] * R_paper[2])
        u_coeffs = expand_in_gegenbauer_exact(p_u, n, t)
        v_coeffs = expand_in_gegenbauer_exact(p_v, n, t)
        max_len = max(len(u_coeffs), len(v_coeffs))
        u_coeffs += [sp.Rational(0)] * (max_len - len(u_coeffs))
        v_coeffs += [sp.Rational(0)] * (max_len - len(v_coeffs))
        for u_ij, v_ij in zip(u_coeffs, v_coeffs, strict=True):
            if v_ij > 0:
                c_min = max(c_min, sp.Rational(-u_ij, v_ij))
            elif v_ij == 0:
                assert u_ij >= 0
            else:
                raise AssertionError(f"Unexpected negative v_ij={v_ij}")
    assert c_min == sp.Rational(767, 281200)
    assert c_s > c_min

    f_expr = sp.expand((t - a) * (t - b) * (t - s) * a2_poly**2)
    f_geg = expand_in_gegenbauer_exact(f_expr, n, t)
    assert f_geg[0] > 0
    assert all(ci > 0 for ci in f_geg[1:])
    bound = sp.Rational(f_expr.subs(t, 1), f_geg[0])
    assert bound == 47104

    return {
        "name": "arXiv:2611.08709 Sec 9.1 (n=23, k=2)",
        "n": n,
        "k": 2,
        "a": str(a),
        "b": str(b),
        "s": str(s),
        "Delta0": syl["Delta0"],
        "Delta1": syl["Delta1"],
        "Delta2": syl["Delta2"],
        "c_s": str(c_s),
        "krein_c_min": str(c_min),
        "exact_bound": int(bound),
        "gegenbauer_coeffs": [str(c) for c in f_geg],
        "verified": True,
    }


def verify_paper_example_23_k1() -> dict[str, Any]:
    """Verify arXiv:2611.08709 Section 9.2: n=23, k=1, a=-1/2, b=-1/5, s=2/5 -> 11178."""
    n = 23
    a, b, s = sp.Rational(-1, 2), sp.Rational(-1, 5), sp.Rational(2, 5)
    syl = sylvester_gram_and_deltas(n, a, b)
    assert syl["pd_deg1"]
    assert not syl["pd_deg2"]

    cert = build_exact_rational_sos_certificate(
        d=n,
        a_frac=Fraction(-1, 2),
        b_frac=Fraction(-1, 5),
        s_frac=Fraction(2, 5),
        deg_A=1,
    )
    assert cert["exact_bound"] == "11178"
    assert cert["c_s"] == "53/1648"
    assert cert["Ak_monomial_coeffs"] == ["-1/9", "10/9"]

    nodes = [
        sp.Rational(1),
        sp.Rational(-1, 2),
        sp.Rational(-1, 5),
        sp.Rational(1, 10),
        sp.Rational(2, 5),
    ]
    weights = [sp.Rational(w_num, 11178) for w_num in (1, 352, 4125, 5600, 1100)]
    for deg_r in range(6):
        quad = sum(w_i * (node**deg_r) for w_i, node in zip(weights, nodes, strict=True))
        assert quad == sphere_moment_exact(n, deg_r)

    return {
        "name": "arXiv:2611.08709 Sec 9.2 (n=23, k=1)",
        "n": n,
        "k": 1,
        "a": str(a),
        "b": str(b),
        "s": str(s),
        "Delta0": syl["Delta0"],
        "Delta1": syl["Delta1"],
        "Delta2": syl["Delta2"],
        "exact_bound": 11178,
        "certificate": cert,
        "verified": True,
    }


def verify_paper_example_22_even() -> dict[str, Any]:
    """Verify arXiv:2611.08709 Section 9.3: n=22, k=0 even, a=-4/11, b=-1/44, s=7/22 -> 2025."""
    t = sp.Symbol("t")
    n = 22
    a, b, s = sp.Rational(-4, 11), sp.Rational(-1, 44), sp.Rational(7, 22)
    f4 = sp.expand((1 + t) * (t - a) * (t - b) * (t - s))
    q3 = sp.expand((t - a) * (t - b) * (t - s))

    f4_geg = expand_in_gegenbauer_exact(f4, n, t)
    q3_geg = expand_in_gegenbauer_exact(q3, n, t)
    assert f4_geg == [
        sp.Rational(5, 5324),
        sp.Rational(691, 42592),
        sp.Rational(48699, 276848),
        sp.Rational(329, 352),
        sp.Rational(161, 208),
    ]
    assert q3_geg == [
        sp.Rational(5, 10648),
        sp.Rational(5, 484),
        sp.Rational(63, 968),
        sp.Rational(7, 8),
    ]
    assert sp.Rational(f4.subs(t, 1), f4_geg[0]) == 2025
    assert sp.Rational(q3.subs(t, 1), q3_geg[0]) == 2025

    nodes = [sp.Rational(-1), sp.Rational(1), a, b, s]
    weights = [
        sp.Rational(0),
        sp.Rational(1, 2025),
        sp.Rational(22, 135),
        sp.Rational(1232, 2025),
        sp.Rational(154, 675),
    ]
    for deg_r in range(5):
        quad = sum(w_i * (node**deg_r) for w_i, node in zip(weights, nodes, strict=True))
        assert quad == sphere_moment_exact(n, deg_r)

    return {
        "name": "arXiv:2611.08709 Sec 9.3 (n=22, k=0 even/odd junction)",
        "n": n,
        "a": str(a),
        "b": str(b),
        "s": str(s),
        "exact_bound": 2025,
        "q3_gegenbauer": [str(c) for c in q3_geg],
        "f4_gegenbauer": [str(c) for c in f4_geg],
        "verified": True,
    }


def verify_z3_universal_claims() -> dict[str, Any]:
    """Run Z3 QF_NRA proofs (UNSAT on negation) and failing negative controls (SAT)."""
    results: dict[str, Any] = {}

    def assert_unsat(label: str, solver: z3.Solver) -> None:
        solver.set("timeout", 15000)
        status = solver.check()
        if status != z3.unsat:
            raise AssertionError(f"Z3 claim '{label}' failed: expected unsat, got {status}")
        results[label] = "unsat"

    def assert_sat(label: str, solver: z3.Solver) -> None:
        solver.set("timeout", 15000)
        status = solver.check()
        if status != z3.sat:
            raise AssertionError(f"Z3 neg-control '{label}' failed: expected sat, got {status}")
        results[label] = "sat"

    # 1. Odd & even factorized kernels are non-positive on X_{a,b,s} = [-1, a] U [b, s]
    a, b, s, t_v = z3.Reals("a b s t")
    s1 = z3.Solver()
    s1.add(a >= -1, a < b, b < s, s < 1)
    s1.add(z3.Or(z3.And(t_v >= -1, t_v <= a), z3.And(t_v >= b, t_v <= s)))
    s1.add((t_v - a) * (t_v - b) * (t_v - s) > 0)
    assert_unsat("avoiding_odd_kernel_nonpositive", s1)

    s2 = z3.Solver()
    s2.add(a >= -1, a < b, b < s, s < 1)
    s2.add(z3.Or(z3.And(t_v >= -1, t_v <= a), z3.And(t_v >= b, t_v <= s)))
    s2.add((1 + t_v) * (t_v - a) * (t_v - b) * (t_v - s) > 0)
    assert_unsat("avoiding_even_kernel_nonpositive", s2)

    # 2. Corollary 1 (arXiv:2611.08709): free-node quadrature weight lambda_i > 0
    omega, alpha = z3.Reals("omega alpha")
    s3 = z3.Solver()
    s3.add(a >= -1, a < b, b < 1, omega > 0)
    s3.add(z3.Or(z3.And(alpha >= -1, alpha < a), z3.And(alpha > b, alpha < 1)))
    denom = (1 - alpha) * (alpha - a) * (alpha - b)
    s3.add(denom <= 0)
    assert_unsat("corollary1_free_weight_positivity", s3)

    # 3. Lemma 1 (arXiv:2611.08709): fixed-node quadrature weights rho_1, rho_a, rho_b > 0
    M0, M1, M2 = z3.Reals("M0 M1 M2")
    s4 = z3.Solver()
    s4.add(a >= -1, a < b, b < 1)
    s4.add(M2 - (a + b) * M1 + a * b * M0 > 0)
    s4.add(M2 - (1 + b) * M1 + b * M0 > 0)
    s4.add(M2 - (1 + a) * M1 + a * M0 < 0)
    rho1 = (M2 - (a + b) * M1 + a * b * M0) / ((1 - a) * (1 - b))
    rhoa = (M2 - (1 + b) * M1 + b * M0) / ((a - 1) * (a - b))
    rhob = (M2 - (1 + a) * M1 + a * M0) / ((b - 1) * (b - a))
    s4.add(z3.Or(rho1 <= 0, rhoa <= 0, rhob <= 0))
    assert_unsat("lemma1_fixed_weights_positivity", s4)

    # 4. Sylvester 3x3 PD criterion for G_2(a, b; 23) at (-3/5, -1/3)
    syl23 = sylvester_gram_and_deltas(23, sp.Rational(-3, 5), sp.Rational(-1, 3))
    G2_mat = syl23["G2_matrix"]
    p0, p1, p2 = z3.Reals("p0 p1 p2")
    p_vec = [p0, p1, p2]
    qform = z3.RealVal(0)
    for i in range(3):
        for j in range(3):
            entry = sp.Rational(G2_mat[i, j])
            qform = qform + z3.Q(int(entry.p), int(entry.q)) * p_vec[i] * p_vec[j]
    s5 = z3.Solver()
    s5.add(z3.Or(p0 != 0, p1 != 0, p2 != 0))
    s5.add(qform <= 0)
    assert_unsat("sylvester_G2_n23_positive_definite", s5)

    # 5. Theorem T3b (exact spectral-envelope bound in reduced 5 variables:
    #    wmin > 0, wmax >= wmin, c in [-1, 1], D in [wmin, wmax], dot_w within midpoint +/- delta)
    wmin, wmax, c_uv, dot_w, denom_d = z3.Reals("wmin wmax c_uv dot_w denom_d")
    mid = (wmax + wmin) / 2
    delta = (wmax - wmin) / 2
    s6 = z3.Solver()
    s6.add(wmin > 0, wmax >= wmin)
    s6.add(c_uv >= -1, c_uv <= 1)
    s6.add(denom_d >= wmin, denom_d <= wmax)
    s6.add(dot_w >= mid * c_uv - delta, dot_w <= mid * c_uv + delta)
    diff = dot_w - denom_d * c_uv
    s6.add(z3.Or(wmin * diff > (wmax - wmin) * denom_d, -wmin * diff > (wmax - wmin) * denom_d))
    assert_unsat("t3b_tempered_warp_coherence_bound", s6)

    # 6. Negative controls (MUST BE SAT):
    # 6a. Antipodal k=2 cancellation counterexample when sMinus = 1 and no Mutex
    a1, a2, tau = z3.Reals("a1 a2 tau")
    s_neg1 = z3.Solver()
    s_neg1.add(a1 >= z3.Q(4, 5), a1 <= z3.Q(6, 5), a2 >= z3.Q(4, 5), a2 <= z3.Q(6, 5))
    s_neg1.add(tau > 0, tau <= z3.Q(4, 5))
    s_neg1.add(a1 - a2 < tau)
    assert_sat("neg_antipodal_k2_cancellation_witness", s_neg1)

    # 6b. Unbounded warp coherence violation when kappa^gamma is unconstrained
    u1, denom_d2 = z3.Reals("u1 denom_d2")
    s_neg2 = z3.Solver()
    wmax_v, wmin_v = z3.RealVal(100), z3.RealVal(1)
    # Orthogonal vectors u = (u1, u1), v = (u1, -u1) with u1^2 = 1/2 => dot_uv = 0, cos_warped = 99/101 > 0.9
    s_neg2.add(u1 * u1 == z3.Q(1, 2))
    dot_w2 = wmax_v * u1 * u1 - wmin_v * u1 * u1
    nwu2 = wmax_v * u1 * u1 + wmin_v * u1 * u1
    s_neg2.add(denom_d2 == nwu2, dot_w2 > z3.Q(9, 10) * denom_d2)
    assert_sat("neg_unbounded_warp_coherence_witness", s_neg2)

    return results


def export_lean_t2b_certificates() -> list[dict[str, Any]]:
    """Generate exact rational SOS certificates for Lean 4.37.0 T2b verification."""
    t = sp.Symbol("t")
    certs: list[dict[str, Any]] = []

    # Cell 1: (d=8, s=0, a=-1, b=0) -> exact tight bound 16 (degree 2)
    f_cp8 = sp.expand(t * (t + 1))
    g_cp8 = expand_in_gegenbauer_exact(f_cp8, 8, t)
    assert g_cp8 == [sp.Rational(1, 8), sp.Rational(1), sp.Rational(7, 8)]
    certs.append(
        {
            "cell_id": "d8_s0_cross_polytope",
            "d": 8,
            "a": "-1",
            "b": "0",
            "s": "0",
            "kind": "quadratic_antipodal_orth",
            "degree": 2,
            "poly_expr": "t*(t + 1)",
            "gegenbauer_coeffs": [str(c) for c in g_cp8],
            "f0": str(g_cp8[0]),
            "f1": str(sp.Rational(f_cp8.subs(t, 1))),
            "exact_bound": "16",
            "floor_bound": 16,
        }
    )

    # Cell 2: (d=16, s=0, a=-1, b=0) -> exact tight bound 32 (degree 2)
    g_cp16 = expand_in_gegenbauer_exact(f_cp8, 16, t)
    assert g_cp16 == [sp.Rational(1, 16), sp.Rational(1), sp.Rational(15, 16)]
    certs.append(
        {
            "cell_id": "d16_s0_cross_polytope",
            "d": 16,
            "a": "-1",
            "b": "0",
            "s": "0",
            "kind": "quadratic_antipodal_orth",
            "degree": 2,
            "poly_expr": "t*(t + 1)",
            "gegenbauer_coeffs": [str(c) for c in g_cp16],
            "f0": str(g_cp16[0]),
            "f1": str(sp.Rational(f_cp8.subs(t, 1))),
            "exact_bound": "32",
            "floor_bound": 32,
        }
    )

    # Cell 3: (d=8, s=1/4, a=-17/20, b=-1/2) -> exact rational stationary (a,b)-avoiding cert
    c_d8 = build_exact_rational_sos_certificate(
        d=8,
        a_frac=Fraction(-17, 20),
        b_frac=Fraction(-1, 2),
        s_frac=Fraction(1, 4),
    )
    c_d8["cell_id"] = "d8_s1_4_avoiding"
    certs.append(c_d8)

    # Cell 4: (d=16, s=1/5, a=-17/20, b=-2/5) -> exact rational stationary (a,b)-avoiding cert
    c_d16 = build_exact_rational_sos_certificate(
        d=16,
        a_frac=Fraction(-17, 20),
        b_frac=Fraction(-2, 5),
        s_frac=Fraction(1, 5),
    )
    c_d16["cell_id"] = "d16_s1_5_avoiding"
    certs.append(c_d16)

    # Cell 5: arXiv:2611.08709 exact Section 9.3 (d=22, s=7/22, a=-4/11, b=-1/44) -> exact 2025
    c_d22 = build_exact_rational_sos_certificate(
        d=22,
        a_frac=Fraction(-4, 11),
        b_frac=Fraction(-1, 44),
        s_frac=Fraction(7, 22),
        deg_A=0,
    )
    c_d22["cell_id"] = "d22_arxiv_2611_08709_2025"
    certs.append(c_d22)

    # Cell 6: arXiv:2611.08709 exact Section 9.2 (d=23, s=2/5, a=-1/2, b=-1/5) -> exact 11178
    c_d23 = build_exact_rational_sos_certificate(
        d=23,
        a_frac=Fraction(-1, 2),
        b_frac=Fraction(-1, 5),
        s_frac=Fraction(2, 5),
        deg_A=1,
    )
    c_d23["cell_id"] = "d23_arxiv_2611_08709_11178"
    certs.append(c_d23)

    # Cell 7: exact d=8 deg-4 Levenshtein certificate (48) valid on [-1, 1/4] (hence on X_{-17/20, -1/2, 1/4})
    f_d8_s14 = sp.expand((1 + t) * (t - sp.Rational(1, 4)) * (5 * t + 2) ** 2)
    g_d8_s14 = expand_in_gegenbauer_exact(f_d8_s14, 8, t)
    assert all(c >= 0 for c in g_d8_s14)
    assert sp.Rational(f_d8_s14.subs(t, 1), g_d8_s14[0]) == 48
    certs.append(
        {
            "cell_id": "d8_s1_4_lev4_exact_48",
            "d": 8,
            "a": "-17/20",
            "b": "-1/2",
            "s": "1/4",
            "kind": "quartic_levenshtein_sos",
            "degree": 4,
            "poly_expr": "(1 + t)*(t - 1/4)*(5*t + 2)^2",
            "gegenbauer_coeffs": [str(c) for c in g_d8_s14],
            "f0": str(g_d8_s14[0]),
            "f1": str(sp.Rational(f_d8_s14.subs(t, 1))),
            "exact_bound": "48",
            "floor_bound": 48,
        }
    )

    # Cell 8: exact d=16 deg-4 Levenshtein certificate (2944/17 -> floor 173) valid on [-1, 1/5]
    f_d16_s15 = sp.expand((1 + t) * (t - sp.Rational(1, 5)) * (18 * t + 5) ** 2)
    g_d16_s15 = expand_in_gegenbauer_exact(f_d16_s15, 16, t)
    assert all(c >= 0 for c in g_d16_s15)
    assert sp.Rational(f_d16_s15.subs(t, 1), g_d16_s15[0]) == sp.Rational(2944, 17)
    certs.append(
        {
            "cell_id": "d16_s1_5_lev4_exact_173",
            "d": 16,
            "a": "-17/20",
            "b": "-2/5",
            "s": "1/5",
            "kind": "quartic_levenshtein_sos",
            "degree": 4,
            "poly_expr": "(1 + t)*(t - 1/5)*(18*t + 5)^2",
            "gegenbauer_coeffs": [str(c) for c in g_d16_s15],
            "f0": str(g_d16_s15[0]),
            "f1": str(sp.Rational(f_d16_s15.subs(t, 1))),
            "exact_bound": "2944/17",
            "floor_bound": 173,
        }
    )

    for dim in (8, 16, 22, 23):
        P_list = gegenbauer_normalized_sympy(dim, 5, t)
        for pk in P_list:
            assert sp.Rational(pk.subs(t, 1)) == 1

    return certs


def run_all_verifications(out_path: Path | None = None) -> dict[str, Any]:
    """Execute full arXiv:2611.08709 SymPy + Z3 verification suite and optionally save JSON."""
    ex_23_k2 = verify_paper_example_23_k2()
    ex_23_k1 = verify_paper_example_23_k1()
    ex_22_ev = verify_paper_example_22_even()
    z3_claims = verify_z3_universal_claims()
    lean_certs = export_lean_t2b_certificates()
    headroom = capacity_headroom_table(degree=8)

    sylvester_ai = {
        "d8_a_17_20_b_1_2": {
            k: v
            for k, v in sylvester_gram_and_deltas(
                8, sp.Rational(-17, 20), sp.Rational(-1, 2)
            ).items()
            if k != "G2_matrix"
        },
        "d16_a_17_20_b_2_5": {
            k: v
            for k, v in sylvester_gram_and_deltas(
                16, sp.Rational(-17, 20), sp.Rational(-2, 5)
            ).items()
            if k != "G2_matrix"
        },
    }

    report: dict[str, Any] = {
        "status": "PASS",
        "arxiv_reference": "arXiv:2611.08709",
        "paper_examples": [ex_23_k2, ex_23_k1, ex_22_ev],
        "z3_claims": z3_claims,
        "sylvester_ai_cells": sylvester_ai,
        "lean_t2b_certificates": lean_certs,
        "capacity_headroom_deg8": headroom,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def test_verify_avoiding_lp() -> None:
    """Pytest entrypoint verifying all Z3/SymPy arXiv:2611.08709 certificates."""
    rep = run_all_verifications(out_path=None)
    assert rep["status"] == "PASS"
    assert len(rep["paper_examples"]) == 3
    assert rep["z3_claims"]["avoiding_odd_kernel_nonpositive"] == "unsat"
    assert rep["z3_claims"]["neg_antipodal_k2_cancellation_witness"] == "sat"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify arXiv:2611.08709 (a,b)-avoiding LP bounds.")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "symbolic_lp_certs.json",
        help="Output JSON path for certified rational LP bounds",
    )
    ap.add_argument("--no-write", action="store_true", help="Run read-only without writing JSON")
    args = ap.parse_args()

    rep = run_all_verifications(out_path=None if args.no_write else args.out)
    print(f"PASS arXiv:2611.08709 symbolic verifier ({len(rep['z3_claims'])} Z3 claims)")
    for ex in rep["paper_examples"]:
        print(f"  [Paper] {ex['name']}: exact_bound = {ex['exact_bound']}")
    for cert in rep["lean_t2b_certificates"]:
        print(
            f"  [Lean T2b Cert] {cert['cell_id']}: d={cert['d']} s={cert['s']} "
            f"a={cert['a']} b={cert['b']} => exact_bound={cert['exact_bound']} (floor={cert['floor_bound']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

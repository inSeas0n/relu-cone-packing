"""Unit tests for Delsarte & (a,b)-avoiding LP bounds and rational SOS certificates."""

from __future__ import annotations

from fractions import Fraction
from typing import cast

import numpy as np
import sympy as sp

from relu_cone.lp_bounds import (
    build_exact_rational_sos_certificate,
    capacity_headroom_table,
    expand_in_gegenbauer_exact,
    gegenbauer_normalized_eval,
    solve_delsarte_lp,
    sphere_moment_exact,
)


def test_gegenbauer_normalization_at_one() -> None:
    for d in (4, 8, 16, 23, 64):
        vals = gegenbauer_normalized_eval(d, 8, np.array([1.0]))
        np.testing.assert_allclose(vals[:, 0], np.ones(9), atol=1e-12)


def test_sphere_moments_exact() -> None:
    assert sphere_moment_exact(8, 0) == 1
    assert sphere_moment_exact(8, 1) == 0
    assert sphere_moment_exact(8, 2) == sp.Rational(1, 8)
    assert sphere_moment_exact(8, 4) == sp.Rational(3, 80)


def test_delsarte_lp_headroom_monotonicity() -> None:
    rows = capacity_headroom_table(degree=8)
    assert len(rows) == 8
    for row in rows:
        sym = cast("float", row["sym_lp"])
        avoid = cast("float", row["avoid_lp"])
        one = cast("float", row["one_sided_lp"])
        assert avoid >= sym * 1.99
        assert avoid <= one + 1e-3
        assert cast("float", row["avoid_retention_pct"]) >= 90.0


def test_exact_rational_sos_certificates_arxiv_2611_08709() -> None:
    c22 = build_exact_rational_sos_certificate(
        d=22, a_frac=Fraction(-4, 11), b_frac=Fraction(-1, 44), s_frac=Fraction(7, 22), deg_A=0
    )
    assert c22["exact_bound"] == "2025"

    c23 = build_exact_rational_sos_certificate(
        d=23, a_frac=Fraction(-1, 2), b_frac=Fraction(-1, 5), s_frac=Fraction(2, 5), deg_A=1
    )
    assert c23["exact_bound"] == "11178"

    t = sp.Symbol("t")
    f = sp.expand((1 + t) * (t - sp.Rational(1, 4)) * (5 * t + 2) ** 2)
    geg = expand_in_gegenbauer_exact(f, 8, t)
    assert all(c > 0 for c in geg)
    assert sp.Rational(f.subs(t, 1), geg[0]) == 48


def test_lp_bound_d8_exact_values() -> None:
    res_sym = solve_delsarte_lp(8, 0.25, regime="symmetric", degree=8)
    res_one = solve_delsarte_lp(8, 0.25, regime="one_sided", degree=8)
    assert abs(res_sym.bound - 15.0) < 0.05
    assert abs(res_one.bound - 48.0) < 0.05

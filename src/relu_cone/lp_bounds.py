"""Delsarte and (a,b)-avoiding Levenshtein-type LP bounds (arXiv:2611.08709)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import sympy as sp
from scipy.optimize import linprog

if TYPE_CHECKING:
    from fractions import Fraction

RegimeKind = Literal["symmetric", "one_sided", "avoiding"]


def gegenbauer_normalized_eval(d: int, deg: int, t: np.ndarray) -> np.ndarray:
    """Evaluate normalized Gegenbauer polynomials P_0^{(d)}, ..., P_{deg}^{(d)} on array t.

    Normalized so P_k^{(d)}(1) = 1 and orthogonal w.r.t. (1 - t^2)^{(d-3)/2} dt.
    """
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros((deg + 1, t.shape[0]), dtype=np.float64)
    out[0] = 1.0
    if deg >= 1:
        out[1] = t
    for k in range(1, deg):
        out[k + 1] = ((2 * k + d - 2) * t * out[k] - k * out[k - 1]) / (k + d - 2)
    return out


def gegenbauer_normalized_sympy(d: int, deg: int, t: sp.Symbol) -> list[sp.Expr]:
    """Return exact symbolic normalized Gegenbauer polynomials P_0^{(d)}, ..., P_{deg}^{(d)}."""
    polys: list[sp.Expr] = [sp.Integer(1)]
    if deg >= 1:
        polys.append(t)
    for k in range(1, deg):
        nxt = sp.expand(((2 * k + d - 2) * t * polys[k] - k * polys[k - 1]) / sp.Integer(k + d - 2))
        polys.append(nxt)
    return polys


def sphere_moment_exact(d: int, r: int) -> sp.Rational:
    """Exact moment m_r = int_{-1}^1 t^r d mu_d(t) on S^{d-1}."""
    if r % 2 == 1:
        return sp.Rational(0)
    val = sp.Rational(1)
    for j in range(1, r // 2 + 1):
        val = cast("sp.Rational", val * sp.Rational(2 * j - 1, d + 2 * j - 2))
    return val


def expand_in_gegenbauer_exact(poly_expr: sp.Expr, d: int, t: sp.Symbol) -> list[sp.Rational]:
    """Expand a univariate rational polynomial in normalized Gegenbauer basis P_k^{(d)}(t)."""
    poly = sp.Poly(sp.expand(poly_expr), t)
    deg = poly.degree()
    if deg < 0:
        return [sp.Rational(0)]
    basis = gegenbauer_normalized_sympy(d, deg, t)
    rem = sp.Poly(sp.expand(poly_expr), t)
    coeffs: list[sp.Rational] = [sp.Rational(0) for _ in range(deg + 1)]
    for k in range(deg, -1, -1):
        bk = sp.Poly(basis[k], t)
        ck = sp.Rational(rem.nth(k), bk.nth(k))
        coeffs[k] = ck
        rem = sp.Poly(sp.expand(rem.as_expr() - ck * basis[k]), t)
    if sp.expand(rem.as_expr()) != 0:
        raise RuntimeError(f"Gegenbauer remainder did not vanish: {rem.as_expr()}")
    return coeffs


@dataclass(frozen=True)
class LPBoundResult:
    """Result of a Delsarte / (a,b)-avoiding linear program."""

    d: int
    s_plus: float
    a: float | None
    b: float | None
    regime: RegimeKind
    degree: int
    bound: float
    coeffs: list[float]
    max_violation_on_allowed: float


def _build_allowed_grid(
    regime: RegimeKind,
    s_plus: float,
    a: float | None,
    b: float | None,
    n_grid: int,
) -> np.ndarray:
    """Construct dense Chebyshev-clustered grid covering the allowed inner-product set."""

    def cheb_interval(lo: float, hi: float, m: int) -> np.ndarray:
        if hi <= lo:
            return np.array([lo], dtype=np.float64)
        theta = np.linspace(0.0, np.pi, m)
        u = 0.5 * (1.0 - np.cos(theta))
        return lo + (hi - lo) * u

    if regime == "symmetric":
        return cheb_interval(-s_plus, s_plus, n_grid)
    if regime == "one_sided":
        return cheb_interval(-1.0, s_plus, n_grid)
    if a is None or b is None:
        raise ValueError("avoiding regime requires both a and b")
    if a <= -1.0:
        left = np.array([-1.0], dtype=np.float64)
    else:
        left = cheb_interval(-1.0, a, max(64, n_grid // 3))
    right = cheb_interval(b, s_plus, max(128, (2 * n_grid) // 3))
    return np.unique(np.concatenate([left, right]))


def solve_delsarte_lp(
    d: int,
    s_plus: float,
    regime: RegimeKind = "avoiding",
    a: float | None = None,
    b: float | None = None,
    degree: int = 8,
    n_grid: int = 1200,
    refine_rounds: int = 4,
) -> LPBoundResult:
    """Solve Delsarte / (a,b)-avoiding LP bound via HiGHS with adaptive cutting planes.

    Variables are f_1, ..., f_degree >= 0 with f_0 = 1 fixed.
    Minimizes f(1) = 1 + sum_{k=1}^degree f_k subject to f(t) <= 0 on the allowed set.
    """
    if regime == "avoiding":
        if a is None or b is None:
            raise ValueError("avoiding regime requires both a and b")
        if not (-1.0 <= a < b <= s_plus < 1.0):
            raise ValueError(f"Expected -1 <= a < b <= s_plus < 1, got {a}, {b}, {s_plus}")

    grid = _build_allowed_grid(regime, s_plus, a, b, n_grid)
    dense_audit = _build_allowed_grid(regime, s_plus, a, b, max(4000, n_grid * 4))
    P_dense = gegenbauer_normalized_eval(d, degree, dense_audit)

    c = np.ones(degree, dtype=np.float64)
    bounds = [(0.0, None)] * degree
    active_t = grid.copy()
    coeffs = np.zeros(degree + 1, dtype=np.float64)

    for _ in range(refine_rounds):
        P = gegenbauer_normalized_eval(d, degree, active_t)
        A_ub = P[1:, :].T
        b_ub = -np.ones(active_t.shape[0], dtype=np.float64)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            raise RuntimeError(
                f"HiGHS LP failed for d={d}, s+={s_plus}, regime={regime}: {res.message}"
            )
        coeffs = np.concatenate([[1.0], np.maximum(0.0, res.x)])
        vals_dense = coeffs @ P_dense
        max_v = float(np.max(vals_dense))
        if max_v <= 1e-11:
            break
        bad_idx = np.where(vals_dense > 1e-12)[0]
        if bad_idx.size == 0:
            break
        worst_idx = bad_idx[np.argsort(vals_dense[bad_idx])[-64:]]
        active_t = np.unique(np.concatenate([active_t, dense_audit[worst_idx]]))

    vals_final = coeffs @ P_dense
    max_viol = max(0.0, float(np.max(vals_final)))
    if max_viol > 0.0:
        if max_viol >= 1.0:
            raise RuntimeError(f"Unusable discretization violation {max_viol}")
        f0 = 1.0 - max_viol
        f1 = float(np.sum(coeffs)) - max_viol
        safe_bound = f1 / f0
    else:
        safe_bound = float(np.sum(coeffs))

    return LPBoundResult(
        d=d,
        s_plus=s_plus,
        a=a,
        b=b,
        regime=regime,
        degree=degree,
        bound=safe_bound,
        coeffs=[float(x) for x in coeffs],
        max_violation_on_allowed=max_viol,
    )


def build_exact_rational_sos_certificate(
    d: int,
    a_frac: Fraction,
    b_frac: Fraction,
    s_frac: Fraction,
    deg_A: int | None = None,
) -> dict[str, object]:
    """Construct an exact rational stationary Levenshtein-type polynomial certificate
    f(t) = (t - a)(t - b)(t - s) A_k(t)^2  (or even branch (1 + t)(t - a)(t - b)(t - s) B_k(t)^2).

    This certificate has an EXACT SOS factorization proving f(t) <= 0 on X_{a,b,s} = [-1,a] U [b,s]
    for every real/rational t without any grid approximation.
    """
    t = sp.Symbol("t")
    a_s = sp.Rational(a_frac.numerator, a_frac.denominator)
    b_s = sp.Rational(b_frac.numerator, b_frac.denominator)
    s_s = sp.Rational(s_frac.numerator, s_frac.denominator)

    def _gram_and_polys(even: bool, max_k: int) -> tuple[list[sp.Expr], list[sp.Rational], bool]:
        weight = (1 - t) * (t - a_s) * (t - b_s)
        if even:
            weight = (1 + t) * weight
        w_poly = sp.Poly(sp.expand(weight), t)
        w_terms = [(deg_i, sp.Rational(coeff)) for (deg_i,), coeff in w_poly.terms()]

        def inner(p_expr: sp.Expr, q_expr: sp.Expr) -> sp.Rational:
            prod = sp.Poly(sp.expand(p_expr * q_expr), t)
            total = sp.Rational(0)
            for (dp,), cp in prod.terms():
                for dw, cw in w_terms:
                    total = cast(
                        "sp.Rational",
                        total + sp.Rational(cp) * cw * sphere_moment_exact(d, dp + dw),
                    )
            return total

        R: list[sp.Expr] = []
        sq_norms: list[sp.Rational] = []
        pd_ok = True
        for m in range(max_k + 2):
            cand = t**m
            for prev_R, prev_n in zip(R, sq_norms, strict=True):
                if prev_n == 0:
                    return R, sq_norms, False
                proj = inner(cand, prev_R) / prev_n
                cand = sp.expand(cand - proj * prev_R)
            val_at_1 = sp.Rational(cand.subs(t, 1))
            if val_at_1 == 0:
                return R, sq_norms, False
            cand_normed = sp.expand(cand / val_at_1)
            sqn = inner(cand_normed, cand_normed)
            if m <= max_k and sqn <= 0:
                pd_ok = False
            R.append(cand_normed)
            sq_norms.append(sqn)
        return R, sq_norms, pd_ok

    candidates: list[tuple[float, dict[str, object]]] = []
    k_values = [deg_A] if deg_A is not None else [0, 1, 2]
    for even in (False, True):
        if even and a_s <= -1:
            continue
        for k in k_values:
            R, sq_norms, pd_ok = _gram_and_polys(even=even, max_k=k)
            if not pd_ok or len(R) < k + 2:
                continue
            Rk_s = sp.Rational(R[k].subs(t, s_s))
            Rk1_s = sp.Rational(R[k + 1].subs(t, s_s))
            if Rk_s == 0:
                continue
            Tk_ts: sp.Expr = sp.Integer(0)
            Tk_1s = sp.Rational(0)
            for i in range(k + 1):
                ri = sp.Rational(1) / sq_norms[i]
                Ri_s = sp.Rational(R[i].subs(t, s_s))
                Tk_ts = sp.expand(Tk_ts + ri * Ri_s * R[i])
                Tk_1s = cast("sp.Rational", Tk_1s + ri * Ri_s)
            if Tk_1s == 0:
                continue
            Ak = sp.expand(Tk_ts / Tk_1s)
            base_fac = (t - a_s) * (t - b_s) * (t - s_s)
            if even:
                base_fac = (1 + t) * base_fac
            f_expr = sp.expand(base_fac * Ak * Ak)
            g_coeffs = expand_in_gegenbauer_exact(f_expr, d, t)
            f0 = g_coeffs[0]
            if f0 <= 0 or any(c < 0 for c in g_coeffs[1:]):
                continue
            f1 = sp.Rational(f_expr.subs(t, 1))
            ratio = sp.Rational(f1, f0)
            b_float = float(ratio)
            candidates.append(
                (
                    b_float,
                    {
                        "d": d,
                        "a": str(a_s),
                        "b": str(b_s),
                        "s": str(s_s),
                        "branch": "even" if even else "odd",
                        "k": k,
                        "degree": 2 * k + (4 if even else 3),
                        "Ak_monomial_coeffs": [
                            str(sp.Rational(sp.Poly(Ak, t).nth(j))) for j in range(k + 1)
                        ],
                        "gegenbauer_coeffs": [str(c) for c in g_coeffs],
                        "f0": str(f0),
                        "f1": str(f1),
                        "exact_bound": str(ratio),
                        "bound_float": b_float,
                        "floor_bound": int(ratio.p // ratio.q),
                        "c_s": str(sp.Rational(-Rk1_s, Rk_s)),
                    },
                )
            )

    if not candidates:
        raise RuntimeError(
            f"No admissible exact stationary Levenshtein polynomial found for "
            f"d={d}, a={a_frac}, b={b_frac}, s={s_frac}"
        )
    candidates.sort(key=lambda pair: pair[0])
    return candidates[0][1]


def capacity_headroom_table(degree: int = 8) -> list[dict[str, object]]:
    """Reproduce the exact Section 2.2 Delsarte / (a,b)-avoiding LP capacity headroom table."""
    cells = [
        (8, 0.00),
        (8, 0.25),
        (16, 0.00),
        (16, 0.20),
        (16, 0.25),
        (32, 0.15),
        (32, 0.20),
        (64, 0.15),
    ]
    rows: list[dict[str, object]] = []
    for d, s_plus in cells:
        s_minus = min(0.5, max(0.25, 2.0 * s_plus))
        a_band = -0.85
        b_band = -s_minus
        sym = (
            float(d)
            if s_plus == 0.0
            else solve_delsarte_lp(d, s_plus, regime="symmetric", degree=degree).bound
        )
        one = solve_delsarte_lp(d, s_plus, regime="one_sided", degree=degree).bound
        if s_plus == 0.0:
            avoid = solve_delsarte_lp(
                d, s_plus, regime="avoiding", a=-1.0, b=0.0, degree=degree
            ).bound
            a_used, b_used = -1.0, 0.0
        else:
            avoid = solve_delsarte_lp(
                d, s_plus, regime="avoiding", a=a_band, b=b_band, degree=degree
            ).bound
            a_used, b_used = a_band, b_band
        rows.append(
            {
                "d": d,
                "s_plus": s_plus,
                "a": a_used,
                "b": b_used,
                "sym_lp": sym,
                "avoid_lp": avoid,
                "one_sided_lp": one,
                "avoid_vs_sym": avoid / sym,
                "one_sided_vs_sym": one / sym,
                "avoid_retention_pct": 100.0 * avoid / one,
            }
        )
    return rows

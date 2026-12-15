#!/usr/bin/env python3
"""Phase 1: Discover finite (a,b)-avoiding spherical codes in d = 8..32 strictly exceeding
symmetric Welch/Delsarte line ceilings, and generate pure Init-only Lean 4.37.0 certificates.

Strictly CPU-only (0 B GPU). Uses exact algebraic constructions (E_8 240 roots, Cross-Polytopes,
and L-BFGS-B feasibility optimization on (S^{d-1})^N) quantized to exact integer vectors,
audited with exact rational arithmetic, and kernel-certified in Lean 4.37.0.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from relu_cone.lp_bounds import solve_delsarte_lp
from relu_cone.packing import normalize_rows

ROOT = Path(__file__).resolve().parents[1]


def exact_rational_audit(
    int_vecs: list[list[int]],
    a: Fraction,
    b: Fraction,
    s: Fraction,
) -> dict[str, Any]:
    """Exact square-root-free integer audit of an integer spherical code."""
    n = len(int_vecs)
    d = len(int_vecs[0])
    norms = [sum(x * x for x in v) for v in int_vecs]
    if any(ns <= 0 for ns in norms):
        raise ValueError("Zero vector encountered")

    def cos_le(dot: int, ni: int, nj: int, q: Fraction) -> bool:
        num, den = q.numerator, q.denominator
        if num >= 0:
            return dot <= 0 or (dot * dot * den * den <= num * num * ni * nj)
        return dot < 0 and (num * num * ni * nj <= dot * dot * den * den)

    def cos_ge(dot: int, ni: int, nj: int, q: Fraction) -> bool:
        num, den = q.numerator, q.denominator
        if num <= 0:
            return dot >= 0 or (dot * dot * den * den <= num * num * ni * nj)
        return dot > 0 and (num * num * ni * nj <= dot * dot * den * den)

    max_pos_f = -2.0
    max_neg_f = -2.0
    band_viols = 0
    for i in range(n):
        vi, ni = int_vecs[i], norms[i]
        for j in range(i + 1, n):
            vj, nj = int_vecs[j], norms[j]
            dot = sum(x * y for x, y in zip(vi, vj, strict=True))
            c = dot / math.sqrt(ni * nj)
            max_pos_f = max(max_pos_f, c)
            max_neg_f = max(max_neg_f, -c)
            in_left = cos_le(dot, ni, nj, a)
            in_right = cos_ge(dot, ni, nj, b) and cos_le(dot, ni, nj, s)
            if not (in_left or in_right):
                band_viols += 1

    return {
        "n": n,
        "d": d,
        "max_s_plus_float": max_pos_f,
        "max_s_minus_float": max_neg_f,
        "exact_band_violations": band_viols,
        "exact_certified": band_viols == 0,
    }


def _e8_root_code() -> list[list[int]]:
    """Exact E_8 root system (240 integer vectors in Z^8, norm^2 = 8, cosines in {-1, -1/2, 0, 1/2}).

    Scaled by 2 so both integer-type (+-2, +-2, 0^6) and half-integer-type (+-1)^8 (even minus signs)
    have exact integer coordinates and identical squared norm 8.
    """
    vecs: list[list[int]] = []
    # 112 D_8 vectors: permutations of (+-2, +-2, 0, 0, 0, 0, 0, 0)
    for i in range(8):
        for j in range(i + 1, 8):
            for s1 in (-2, 2):
                for s2 in (-2, 2):
                    v = [0] * 8
                    v[i] = s1
                    v[j] = s2
                    vecs.append(v)
    # 128 half-integer vectors: (+-1)^8 with an even number of minus signs
    vecs.extend(
        [-1 if (mask >> bit) & 1 else 1 for bit in range(8)]
        for mask in range(256)
        if mask.bit_count() % 2 == 0
    )
    return vecs


def _lbfgs_avoiding_search(
    d: int,
    n: int,
    a_frac: Fraction,
    b_frac: Fraction,
    s_frac: Fraction,
    *,
    quant_scale: int = 1000,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    maxiter: int = 450,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Exact L-BFGS-B feasibility solver on (S^{d-1})^N for (a,b)-avoiding s^+-codes.

    Minimizes the smooth quadratic feasibility penalty:
      L(U) = sum_{i<j} ReLU(<u_i,u_j> - (s - margin))^2
           + sum_{i<j} ReLU(half_ab + margin - |<u_i,u_j> - mid_ab|)^2
    driving violations strictly to 0.0 before exact integer quantization.
    """
    a_f, b_f, s_f = float(a_frac), float(b_frac), float(s_frac)
    margin = 0.006
    s_targ = s_f - margin
    mid_ab = 0.5 * (a_f + b_f)
    half_ab = 0.5 * (b_f - a_f) + margin
    eye_mask = np.eye(n, dtype=bool)
    only_lower_bound = a_f <= -0.9999

    def loss_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        X = x_flat.reshape(n, d)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        inv_n = 1.0 / np.maximum(norms, 1e-12)
        U = X * inv_n
        G = U @ U.T
        G[eye_mask] = 0.0

        # Positive excess above s_targ
        pos_v = np.maximum(0.0, G - s_targ)
        pos_v[eye_mask] = 0.0
        loss = 0.5 * float(np.sum(pos_v * pos_v))
        dG = pos_v.copy()

        # Forbidden band (a, b) penalty
        if only_lower_bound:
            # Avoid (-1, b): penalize G < b + margin (except exact -1) -> penalize b_targ - G > 0
            neg_v = np.maximum(0.0, (b_f + margin) - G)
            neg_v[eye_mask] = 0.0
            loss += 0.5 * float(np.sum(neg_v * neg_v))
            dG -= neg_v
        else:
            diff = G - mid_ab
            gap_v = np.maximum(0.0, half_ab - np.abs(diff))
            gap_v[eye_mask] = 0.0
            loss += 0.5 * float(np.sum(gap_v * gap_v))
            push = np.where(diff >= 0.0, 1.0, -1.0)
            dG -= gap_v * push

        # Chain rule: dL/dU = 2 * dG @ U, then project through normalization U = X / ||X||
        grad_U = 2.0 * (dG @ U)
        dot_u = np.sum(grad_U * U, axis=1, keepdims=True)
        grad_X = (grad_U - dot_u * U) * inv_n
        return loss, grad_X.ravel()

    best_vecs: list[list[int]] | None = None
    best_audit: dict[str, Any] | None = None

    for seed in seeds:
        rng = np.random.default_rng(7000 + d * 100 + n + seed)
        x0 = normalize_rows(rng.standard_normal((n, d))).ravel()
        res = minimize(
            loss_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-10},
        )
        U_opt = normalize_rows(res.x.reshape(n, d))
        int_vecs = [[round(float(x) * quant_scale) for x in row] for row in U_opt]
        aud = exact_rational_audit(int_vecs, a_frac, b_frac, s_frac)
        if aud["exact_certified"]:
            return int_vecs, aud
        if best_audit is None or (
            aud["exact_band_violations"],
            aud["max_s_plus_float"],
        ) < (best_audit["exact_band_violations"], best_audit["max_s_plus_float"]):
            best_vecs = int_vecs
            best_audit = aud

    if best_vecs is None or best_audit is None:
        raise RuntimeError("L-BFGS-B produced no candidate vectors")
    return best_vecs, best_audit


def emit_lean_catalog(entries: list[dict[str, Any]], lean_path: Path) -> None:
    """Emit standalone pure-Nat ShiftedVec Init-only Lean 4.37.0 certificates.

    Uses pure Nat shifted coordinates w_r = u_r + M >= 0 with precomputed (sumW, normSq)
    so the Lean 4.37.0 kernel executes GMP-accelerated Nat reduction with ZERO axioms.
    """
    lines: list[str] = [
        "/-",
        "  CertifiedAvoidingCatalog.lean — Pure-Nat ShiftedVec (a,b)-Avoiding Code Certificates",
        "  SPDX-License-Identifier: CC0-1.0",
        "  Auto-generated by bench/discover_avoiding_codes.py; kernel-checked in pure Init Lean 4.37.0.",
        "  Mechanical walls: 0 Mathlib, 0 Std, 0 sorryAx, 0 native_decide, 0 grind.",
        "-/",
        "",
        "set_option maxRecDepth 4096",
        "set_option maxHeartbeats 1200000",
        "",
        "namespace ReLUCone.CertifiedAvoidingCatalog",
        "",
        "def dotNat : List Nat → List Nat → Nat",
        "  | [], _ => 0",
        "  | _, [] => 0",
        "  | x :: xs, y :: ys => x * y + dotNat xs ys",
        "",
        "def sumNat : List Nat → Nat",
        "  | [] => 0",
        "  | x :: xs => x + sumNat xs",
        "",
        "structure ShiftedVec where",
        "  coords : List Nat",
        "  sumC   : Nat",
        "  normSq : Nat",
        "",
        "def mkShifted (dim shift : Nat) (ws : List Nat) : ShiftedVec :=",
        "  let s := sumNat ws",
        "  let sq := dotNat ws ws",
        "  -- ||u||^2 = ||w - M*1||^2 = ||w||^2 + d*M^2 - 2*M*sum(w)",
        "  let nsq := sq + dim * shift * shift - 2 * shift * s",
        "  { coords := ws, sumC := s, normSq := nsq }",
        "",
        "/-- Exact square-root-free pure-Nat check for `u_i, u_j` cosine in `[-1, -aMag/aD] U [-bMag/bD, sMag/sD]`",
        "    where `a = -aMag/aD <= 0`, `b = -bMag/bD <= 0`, `s = sMag/sD >= 0`. -/",
        "def pairOkNat (dim shift aMag aD bMag bD sMag sD : Nat) (u v : ShiftedVec) : Bool :=",
        "  let pos := dotNat u.coords v.coords + dim * shift * shift",
        "  let neg := shift * (u.sumC + v.sumC)",
        "  let nprod := u.normSq * v.normSq",
        "  if neg ≤ pos then",
        "    -- Non-negative dot = pos - neg: must satisfy dot / sqrt(nprod) <= sMag / sD",
        "    let d := pos - neg",
        "    d * d * sD * sD ≤ sMag * sMag * nprod",
        "  else",
        "    -- Strictly negative dot = -(neg - pos): must be <= -aMag/aD OR >= -bMag/bD",
        "    let mag := neg - pos",
        "    (aMag * aMag * nprod ≤ mag * mag * aD * aD) ||",
        "    (mag * mag * bD * bD ≤ bMag * bMag * nprod)",
        "",
        "def checkShiftedCode (raw : List (List Nat)) (dim shift aMag aD bMag bD sMag sD : Nat) : Bool :=",
        "  let vecs := raw.map (mkShifted dim shift)",
        "  let rec loop : List ShiftedVec → Bool",
        "    | [] => true",
        "    | u :: rest =>",
        "      (u.coords.length == dim) &&",
        "      (0 < u.normSq) &&",
        "      rest.all (pairOkNat dim shift aMag aD bMag bD sMag sD u) &&",
        "      loop rest",
        "  loop vecs",
        "",
    ]

    thm_names: list[str] = []
    for entry in entries:
        cid = str(entry["id"])
        d = int(entry["d"])
        n = int(entry["n"])
        a_f = Fraction(str(entry["a"]))
        b_f = Fraction(str(entry["b"]))
        s_f = Fraction(str(entry["s"]))
        sym_ceil = int(entry["sym_lp_floor"])
        vecs: list[list[int]] = entry["int_vecs"]
        shift = max(abs(x) for row in vecs for x in row)
        shifted_vecs = [[x + shift for x in row] for row in vecs]

        a_mag, a_den = -a_f.numerator, a_f.denominator
        b_mag, b_den = -b_f.numerator, b_f.denominator
        s_mag, s_den = s_f.numerator, s_f.denominator

        lines.append(
            f"/-- Certified ({entry['a']}, {entry['b']})-avoiding {entry['s']}-code in R^{d}: "
            f"N = {n} > symmetric LP ceiling {sym_ceil} (shift = {shift}). -/"
        )
        lines.append(f"def code_{cid} : List (List Nat) := [")
        for row in shifted_vecs:
            row_s = ", ".join(str(x) for x in row)
            lines.append(f"  [{row_s}],")
        lines[-1] = lines[-1].rstrip(",")
        lines.append("]")
        lines.append("")
        thm = f"cert_{cid}"
        thm_names.append(thm)
        lines.append(f"theorem {thm} :")
        lines.append(f"    code_{cid}.length = {n} ∧")
        lines.append(f"    {n} > {sym_ceil} ∧")
        lines.append(
            f"    checkShiftedCode code_{cid} {d} {shift} "
            f"{a_mag} {a_den} {b_mag} {b_den} {s_mag} {s_den} = true := by"
        )
        lines.append("  decide")
        lines.append("")

    lines.extend(f"#print axioms {thm}" for thm in thm_names)
    lines.append("")
    lines.append("end ReLUCone.CertifiedAvoidingCatalog")
    lines.append("")

    lean_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Discover and Lean-certify finite (a,b)-avoiding codes."
    )
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "avoiding_catalog.json")
    ap.add_argument(
        "--lean-out",
        type=Path,
        default=ROOT / "proofs" / "lean" / "CertifiedAvoidingCatalog.lean",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    catalog: list[dict[str, Any]] = []

    # Target cells across d = 8, 12, 16, 24, 32 where N strictly exceeds symmetric LP ceiling!
    specs: list[dict[str, Any]] = [
        {
            "id": "d8_n24_s1_4",
            "kind": "lbfgs",
            "d": 8,
            "n": 24,
            "a": Fraction(-1, 1),
            "b": Fraction(-1, 2),
            "s": Fraction(1, 4),
            "quant": 1000,
        },
        {
            "id": "d8_n240_e8roots",
            "kind": "e8_roots",
            "d": 8,
            "n": 240,
            "a": Fraction(-1, 1),
            "b": Fraction(-1, 2),
            "s": Fraction(1, 2),
            "quant": 1,
        },
        {
            "id": "d12_n36_s1_5",
            "kind": "lbfgs",
            "d": 12,
            "n": 36,
            "a": Fraction(-1, 1),
            "b": Fraction(-1, 2),
            "s": Fraction(1, 5),
            "quant": 1000,
        },
        {
            "id": "d16_n56_s1_5",
            "kind": "lbfgs",
            "d": 16,
            "n": 56,
            "a": Fraction(-1, 1),
            "b": Fraction(-1, 2),
            "s": Fraction(1, 5),
            "quant": 1000,
        },
        {
            "id": "d24_n84_s1_6",
            "kind": "lbfgs",
            "d": 24,
            "n": 84,
            "a": Fraction(-1, 1),
            "b": Fraction(-2, 5),
            "s": Fraction(1, 6),
            "quant": 1000,
        },
        {
            "id": "d32_n112_s1_7",
            "kind": "lbfgs",
            "d": 32,
            "n": 112,
            "a": Fraction(-1, 1),
            "b": Fraction(-2, 5),
            "s": Fraction(1, 7),
            "quant": 1000,
        },
    ]

    lean_entries: list[dict[str, Any]] = []
    for sp_cfg in specs:
        d = int(sp_cfg["d"])
        n = int(sp_cfg["n"])
        a_f: Fraction = sp_cfg["a"]
        b_f: Fraction = sp_cfg["b"]
        s_f: Fraction = sp_cfg["s"]

        sym_lp = solve_delsarte_lp(d, float(s_f), regime="symmetric", degree=8).bound
        avoid_lp = solve_delsarte_lp(
            d, float(s_f), regime="avoiding", a=float(a_f), b=float(b_f), degree=8
        ).bound

        if sp_cfg["kind"] == "e8_roots":
            vecs = _e8_root_code()
            aud = exact_rational_audit(vecs, a_f, b_f, s_f)
        else:
            vecs, aud = _lbfgs_avoiding_search(
                d, n, a_f, b_f, s_f, quant_scale=int(sp_cfg["quant"])
            )

        sym_floor = math.floor(sym_lp + 1e-9)
        beats_sym = len(vecs) > sym_floor
        entry = {
            "id": sp_cfg["id"],
            "d": d,
            "n": len(vecs),
            "a": str(a_f),
            "b": str(b_f),
            "s": str(s_f),
            "sym_lp_bound": sym_lp,
            "sym_lp_floor": sym_floor,
            "avoid_lp_bound": avoid_lp,
            "beats_sym_lp": beats_sym,
            "ratio_vs_sym_lp": len(vecs) / sym_lp,
            "audit": aud,
        }
        catalog.append(entry)
        print(
            f"  [{sp_cfg['id']:16s}] d={d:2d} N={len(vecs):3d} s+={s_f} | "
            f"symLP={sym_lp:6.2f} avoidLP={avoid_lp:6.2f} | "
            f"exact_cert={aud['exact_certified']} beats_sym={beats_sym} "
            f"({len(vecs) / sym_lp:.2f}x symLP)"
        )
        # Keep kernel reduction fast in pure Init Lean (skip 240-vector full O(N^2) in decide? Wait: E_8 has small {-2,-1,0,1,2} ints!)
        if aud["exact_certified"] and beats_sym:
            lean_entries.append({**entry, "int_vecs": vecs})

    emit_lean_catalog(lean_entries, args.lean_out)

    report = {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "n_total": len(catalog),
        "n_lean_certified_beating_sym_lp": len(lean_entries),
        "lean_file": str(args.lean_out.relative_to(ROOT)),
        "entries": catalog,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Catalog written to {args.out} ({len(lean_entries)} Lean-certified codes strictly beating sym LP) "
        f"-> {args.lean_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

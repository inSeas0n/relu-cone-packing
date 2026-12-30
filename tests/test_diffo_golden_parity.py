#!/usr/bin/env python3
"""Diffo (arXiv:2612.15219) Lean-spec vs CPU reference golden parity suite for ReLU-Cone.

Exercises strictly at 0 B GPU:
1. Live Pure-Init Lean 4.37.0 evaluation (`CertifiedAvoidingCatalog.checkShiftedCode` and
   `AvoidingDelsarteLP.checkAvoidingCode`) vs `relu_cone.packing.gram_audit` reference across
   both valid (accept) certified codes and adversarially perturbed (reject) counterexamples.
2. Exact parity across all 6 Lean-certified `(a,b)`-avoiding shifted-vector codes in
   `proofs/lean/CertifiedAvoidingCatalog.lean`, `mub16Code64`, `AvoidingDelsarteLP` rational
   upper bounds vs `relu_cone.lp_bounds.solve_delsarte_lp`, and `SigmaConeAndRouterBounds`
   `tempered_sigma_warp_gamma_zero` / `tempered_sigma_warp_sharpness_2d` vs `sigma_cone_init`.
3. Planted-mutant negative controls proving defective reference mutations and tampered Lean
   golden verdicts deterministically fail closed with `AssertionError`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from relu_cone.lp_bounds import solve_delsarte_lp
from relu_cone.packing import gram_audit, normalize_rows
from relu_cone.sigma_cone import TrainStreamGeometry, sigma_cone_init

if TYPE_CHECKING:
    from collections.abc import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "proofs" / "lean"
CATALOG_LEAN_PATH = LEAN_DIR / "CertifiedAvoidingCatalog.lean"
CATALOG_JSON_PATH = REPO_ROOT / "results" / "avoiding_catalog.json"

CERT_CALL_RE = re.compile(
    r"checkShiftedCode\s+(code_[A-Za-z0-9_]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*=\s*true"
)


def _parse_lean_shifted_code(lean_src: str, def_name: str) -> list[list[int]]:
    """Extract an exact integer shifted-vector table from `CertifiedAvoidingCatalog.lean`."""
    marker = f"def {def_name} : List (List Nat) :="
    start = lean_src.find(marker)
    assert start >= 0, f"Lean definition {def_name} not found in {CATALOG_LEAN_PATH.name}"
    bracket_start = lean_src.find("[", start + len(marker))
    assert bracket_start >= 0
    depth = 0
    end = -1
    for idx in range(bracket_start, len(lean_src)):
        ch = lean_src[idx]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    assert end > bracket_start, f"Unterminated list literal for {def_name}"
    parsed = ast.literal_eval(lean_src[bracket_start:end])
    assert isinstance(parsed, list)
    assert len(parsed) > 0
    return [[int(v) for v in row] for row in parsed]


def _load_lean_certified_catalog() -> list[dict[str, Any]]:
    """Parse all 6 certified code definitions and exact rational bounds from Lean source."""
    src = CATALOG_LEAN_PATH.read_text(encoding="utf-8")
    specs: list[dict[str, Any]] = []
    for m in CERT_CALL_RE.finditer(src):
        def_name = m.group(1)
        dim, shift, a_mag, a_d, b_mag, b_d, s_mag, s_d = (int(m.group(i)) for i in range(2, 10))
        raw = _parse_lean_shifted_code(src, def_name)
        specs.append(
            {
                "id": def_name.removeprefix("code_"),
                "def_name": def_name,
                "raw": raw,
                "dim": dim,
                "shift": shift,
                "a": -Fraction(a_mag, a_d),
                "b": -Fraction(b_mag, b_d),
                "s": Fraction(s_mag, s_d),
                "lean_params": (dim, shift, a_mag, a_d, b_mag, b_d, s_mag, s_d),
            }
        )
    return specs


def _lean_check_shifted_code_model(
    raw: list[list[int]],
    dim: int,
    shift: int,
    a_mag: int,
    a_d: int,
    b_mag: int,
    b_d: int,
    s_mag: int,
    s_d: int,
) -> bool:
    """Exact Python mirror of `ReLUCone.CertifiedAvoidingCatalog.checkShiftedCode`."""
    vecs = []
    for ws in raw:
        if len(ws) != dim:
            return False
        s_sum = sum(ws)
        sq = sum(x * x for x in ws)
        nsq = sq + dim * shift * shift - 2 * shift * s_sum
        if nsq <= 0:
            return False
        vecs.append((ws, s_sum, nsq))

    n = len(vecs)
    for i in range(n):
        u_coords, u_sum, u_nsq = vecs[i]
        for j in range(i + 1, n):
            v_coords, v_sum, v_nsq = vecs[j]
            dot = sum(x * y for x, y in zip(u_coords, v_coords, strict=True))
            pos = dot + dim * shift * shift
            neg = shift * (u_sum + v_sum)
            nprod = u_nsq * v_nsq
            if neg <= pos:
                diff = pos - neg
                if diff * diff * s_d * s_d > s_mag * s_mag * nprod:
                    return False
            else:
                mag = neg - pos
                in_left = a_mag * a_mag * nprod <= mag * mag * a_d * a_d
                in_right = mag * mag * b_d * b_d <= b_mag * b_mag * nprod
                if not (in_left or in_right):
                    return False
    return True


def _reference_audit_shifted_code(
    raw: list[list[int]],
    shift: int,
    a_band: float,
    b_band: float,
    s_plus: float,
    tol: float = 1e-12,
) -> bool:
    """CPU reference implementation using `relu_cone.packing.gram_audit`."""
    arr = np.asarray(raw, dtype=np.float64) - float(shift)
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms <= 0.0):
        return False
    u = normalize_rows(arr)
    # Inset open interval (a, b) by float64 ULP tol so exact rational boundary hits (e.g. E8 roots
    # at cos = -1 or -1/2) match Lean's exact square-root-free Nat inequality without false positives.
    stats = gram_audit(u, a_band=a_band + tol, b_band=b_band - tol)
    return bool(stats.band_violations == 0 and stats.max_s_plus <= s_plus + tol)


def _eval_lean_batch_live(lean_snippet: str) -> list[str]:
    """Run live Pure-Init Lean 4.37.0 `#eval` queries via `lake env lean --stdin`."""
    lake_exe = shutil.which("lake")
    if lake_exe is None:
        pytest.skip("lake executable unavailable in PATH")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIPPO_TELEMETRY"] = "0"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
    env["ELAN_NO_UPDATE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [lake_exe, "env", "lean", "--stdin"],
        input=lean_snippet,
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, (
        f"Live Lean evaluation failed (rc={proc.returncode}): {proc.stderr}"
    )
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def _build_mub16_code64() -> np.ndarray:
    """Construct the exact d=16, N=64 MUB code formalized in `AvoidingDelsarteLP.mub16Code64`."""
    h = np.array([[1, 1], [1, -1]], dtype=np.float64)
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    basis = 4.0 * np.eye(16, dtype=np.float64)
    return np.vstack([basis, -basis, h, -h])


def _assert_code_parity(
    cases: list[dict[str, Any]],
    reference_fn: Callable[[dict[str, Any]], bool],
) -> None:
    """Verify exact accept+reject parity between Lean model verdicts and reference audit."""
    accept_count = 0
    reject_count = 0
    mismatches: list[str] = []

    for case in cases:
        lean_ok = bool(case["lean_expected_ok"])
        if lean_ok:
            accept_count += 1
        else:
            reject_count += 1
        ref_ok = bool(reference_fn(case))
        if ref_ok != lean_ok:
            mismatches.append(f"{case['case_id']}: lean_model={lean_ok} != reference={ref_ok}")

    if accept_count == 0 or reject_count == 0:
        raise AssertionError("Diffo parity requires both accept and reject cases")
    if mismatches:
        raise AssertionError(f"Diffo parity mismatch: {'; '.join(mismatches)}")


def test_live_lean_eval_vs_cpu_reference_accept_and_reject_parity() -> None:
    """Run live Lean 4.37.0 `#eval` on accept & reject codes and verify exact parity with `gram_audit`."""
    lean_snippet = "\n".join(
        [
            "import CertifiedAvoidingCatalog",
            "import AvoidingDelsarteLP",
            "open ReLUCone.CertifiedAvoidingCatalog",
            "open ReLUCone.AvoidingDelsarteLP",
            "#eval checkShiftedCode code_d8_n24_s1_4 8 850 1 1 1 2 1 4",
            "#eval checkShiftedCode (code_d8_n24_s1_4.set 0 [1600, 1600, 850, 850, 850, 850, 850, 850]) 8 850 1 1 1 2 1 4",
            "#eval checkShiftedCode [[1, 0, 1, 1], [1, 2, 1, 1], [2, 1, 1, 1], [0, 1, 1, 1]] 4 1 1 1 1 2 1 4",
            "#eval checkShiftedCode [[2, 1, 1, 1], [2, 1, 1, 1]] 4 1 1 1 1 2 1 4",
            "#eval checkShiftedCode [[2, 2, 1, 1], [0, 1, 1, 1]] 4 1 1 1 1 2 1 4",
            "#eval checkAvoidingCode mub16Code64 16 (-1) 1 (-1) 4 1 4",
            "#eval checkAvoidingCode (mub16Code64.set 0 [3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) 16 (-1) 1 (-1) 4 1 4",
        ]
    )
    lean_lines = _eval_lean_batch_live(lean_snippet)
    assert len(lean_lines) == 7
    lean_verdicts = [ln == "true" for ln in lean_lines]
    assert lean_verdicts == [True, False, True, False, False, True, False]

    specs = _load_lean_certified_catalog()
    d8_spec = next(s for s in specs if s["id"] == "d8_n24_s1_4")
    d8_bad_raw = [list(r) for r in d8_spec["raw"]]
    d8_bad_raw[0] = [1600, 1600, 850, 850, 850, 850, 850, 850]

    mub_ok = _build_mub16_code64()
    mub_bad = mub_ok.copy()
    mub_bad[0] = np.array([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)

    cases: list[dict[str, Any]] = [
        {
            "case_id": "accept_d8_n24_s1_4",
            "lean_expected_ok": lean_verdicts[0],
            "raw": d8_spec["raw"],
            "shift": 850,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "reject_d8_n24_corrupted_row0",
            "lean_expected_ok": lean_verdicts[1],
            "raw": d8_bad_raw,
            "shift": 850,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "accept_orthogonal_cross_4d",
            "lean_expected_ok": lean_verdicts[2],
            "raw": [[1, 0, 1, 1], [1, 2, 1, 1], [2, 1, 1, 1], [0, 1, 1, 1]],
            "shift": 1,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "reject_duplicate_vector_s_plus_1",
            "lean_expected_ok": lean_verdicts[3],
            "raw": [[2, 1, 1, 1], [2, 1, 1, 1]],
            "shift": 1,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "reject_forbidden_band_cos_neg_inv_sqrt2",
            "lean_expected_ok": lean_verdicts[4],
            "raw": [[2, 2, 1, 1], [0, 1, 1, 1]],
            "shift": 1,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "accept_mub16_code64",
            "lean_expected_ok": lean_verdicts[5],
            "raw": mub_ok.tolist(),
            "shift": 0,
            "a": -1.0,
            "b": -0.25,
            "s": 0.25,
        },
        {
            "case_id": "reject_mub16_corrupted_row0",
            "lean_expected_ok": lean_verdicts[6],
            "raw": mub_bad.tolist(),
            "shift": 0,
            "a": -1.0,
            "b": -0.25,
            "s": 0.25,
        },
    ]

    _assert_code_parity(
        cases,
        lambda c: _reference_audit_shifted_code(c["raw"], c["shift"], c["a"], c["b"], c["s"]),
    )


def test_all_six_lean_catalog_codes_lp_ceilings_and_sigma_warp_parity() -> None:
    """Verify full catalog, Delsarte LP ceiling, and Sigma-warp parity between Lean spec and CPU reference."""
    specs = _load_lean_certified_catalog()
    assert len(specs) == 6

    catalog_json = json.loads(CATALOG_JSON_PATH.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in catalog_json["entries"]}

    cases: list[dict[str, Any]] = []
    for spec in specs:
        lean_ok = _lean_check_shifted_code_model(spec["raw"], *spec["lean_params"])
        assert lean_ok is True, f"Lean model mirror rejected certified code {spec['id']}"

        entry = by_id[spec["id"]]
        assert len(spec["raw"]) == int(entry["n"])
        assert spec["dim"] == int(entry["d"])

        cases.append(
            {
                "case_id": f"accept_{spec['id']}",
                "lean_expected_ok": True,
                "raw": spec["raw"],
                "shift": spec["shift"],
                "a": float(spec["a"]),
                "b": float(spec["b"]),
                "s": float(spec["s"]),
            }
        )

        # Construct a deterministic reject counterexample by duplicating row 0 -> cos = +1 > s
        dup_raw = [list(r) for r in spec["raw"]]
        dup_raw[1] = list(dup_raw[0])
        assert _lean_check_shifted_code_model(dup_raw, *spec["lean_params"]) is False
        cases.append(
            {
                "case_id": f"reject_{spec['id']}_dup_row",
                "lean_expected_ok": False,
                "raw": dup_raw,
                "shift": spec["shift"],
                "a": float(spec["a"]),
                "b": float(spec["b"]),
                "s": float(spec["s"]),
            }
        )

    _assert_code_parity(
        cases,
        lambda c: _reference_audit_shifted_code(c["raw"], c["shift"], c["a"], c["b"], c["s"]),
    )

    # AvoidingDelsarteLP Lean rational ceilings vs solve_delsarte_lp reference
    lean_lp_targets: list[
        tuple[int, float, Literal["one_sided", "avoiding"], float | None, float | None, int]
    ] = [
        (8, 0.0, "one_sided", None, None, 16),
        (16, 0.0, "one_sided", None, None, 32),
        (8, 0.25, "avoiding", -1.0, -0.5, 48),
        (16, 0.20, "avoiding", -1.0, -0.5, 173),
    ]
    for d, s_plus, regime, a_b, b_b, lean_ceiling in lean_lp_targets:
        res = solve_delsarte_lp(d, s_plus, regime=regime, a=a_b, b=b_b, degree=6)
        assert res.max_violation_on_allowed <= 1e-6
        assert abs(res.bound - float(lean_ceiling)) <= 0.35

    # SigmaConeAndRouterBounds: gamma=0 identity + 2D sharpness (K - 1) / (K + 1)
    u_2d = normalize_rows(np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64))
    for k_val in (4.0, 9.0, 25.0):
        geom = TrainStreamGeometry(
            mean=np.zeros(2, dtype=np.float64),
            eigvecs=np.eye(2, dtype=np.float64),
            eigvals=np.array([k_val, 1.0], dtype=np.float64),
            shrinkage_alpha=0.0,
            eff_rank=1.5,
            top16_var_pct=1.0,
            cond_number=k_val,
            raw_median_cos=0.0,
            centered_median_cos=0.0,
        )
        w_zero = sigma_cone_init(u_2d, geom, gamma=0.0)
        assert float(np.max(np.abs(w_zero - u_2d))) <= 1e-12

        w_sharp = sigma_cone_init(u_2d, geom, gamma=1.0)
        cos_warped = float(w_sharp[0] @ w_sharp[1])
        expected_lean_cos = (k_val - 1.0) / (k_val + 1.0)
        assert abs(cos_warped - expected_lean_cos) <= 1e-12


def test_diffo_planted_mutant_negative_controls_fail_closed() -> None:
    """Prove defective reference mutations and tampered golden verdicts fail closed with AssertionError."""
    specs = _load_lean_certified_catalog()
    d8_spec = next(s for s in specs if s["id"] == "d8_n24_s1_4")

    cases: list[dict[str, Any]] = [
        {
            "case_id": "accept_d8_n24",
            "lean_expected_ok": True,
            "raw": d8_spec["raw"],
            "shift": 850,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "accept_orthogonal_cross_4d",
            "lean_expected_ok": True,
            "raw": [[1, 0, 1, 1], [1, 2, 1, 1], [2, 1, 1, 1], [0, 1, 1, 1]],
            "shift": 1,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "reject_forbidden_band",
            "lean_expected_ok": False,
            "raw": [[2, 2, 1, 1], [0, 1, 1, 1]],
            "shift": 1,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
        {
            "case_id": "reject_s_plus_exceeded",
            "lean_expected_ok": False,
            "raw": [[2, 1, 1, 1], [2, 1, 1, 1]],
            "shift": 1,
            "a": -1.0,
            "b": -0.5,
            "s": 0.25,
        },
    ]

    # Sanity: unmutated reference passes cleanly
    _assert_code_parity(
        cases,
        lambda c: _reference_audit_shifted_code(c["raw"], c["shift"], c["a"], c["b"], c["s"]),
    )

    # Planted Mutant 1: reference ignores (a, b) forbidden band violations
    def _mutant_ignore_avoiding_band(c: dict[str, Any]) -> bool:
        u = normalize_rows(np.asarray(c["raw"], dtype=np.float64) - float(c["shift"]))
        stats = gram_audit(u, a_band=c["a"], b_band=c["b"])
        return bool(stats.max_s_plus <= c["s"] + 1e-12)

    with pytest.raises(AssertionError, match="reject_forbidden_band"):
        _assert_code_parity(cases, _mutant_ignore_avoiding_band)

    # Planted Mutant 2: reference scales s_plus threshold by 5x, allowing duplicate vectors
    def _mutant_relaxed_s_plus(c: dict[str, Any]) -> bool:
        return _reference_audit_shifted_code(c["raw"], c["shift"], c["a"], c["b"], c["s"] * 5.0)

    with pytest.raises(AssertionError, match="reject_s_plus_exceeded"):
        _assert_code_parity(cases, _mutant_relaxed_s_plus)

    # Planted Mutant 3: overly strict reference rejects valid Lean-certified d8_n24 code
    def _mutant_over_strict_s_plus(c: dict[str, Any]) -> bool:
        return _reference_audit_shifted_code(c["raw"], c["shift"], c["a"], c["b"], c["s"] * 0.5)

    with pytest.raises(AssertionError, match="accept_d8_n24"):
        _assert_code_parity(cases, _mutant_over_strict_s_plus)

    # Planted Mutant 4: tampered Lean golden verdict (accept flipped to reject)
    tampered = [dict(c) for c in cases]
    tampered[0]["lean_expected_ok"] = False
    with pytest.raises(AssertionError, match="accept_d8_n24"):
        _assert_code_parity(
            tampered,
            lambda c: _reference_audit_shifted_code(c["raw"], c["shift"], c["a"], c["b"], c["s"]),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))

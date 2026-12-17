#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only master verifier for ReLU-Cone (0 working-tree mutations, dirty = 0).

Audits:
  1. Pure Init-only Lean 4.37.0 proofs (0 Mathlib, 0 sorryAx, 0 native_decide, 0 grind)
     + 6/6 failing negative controls (rc = 1).
  2. Z3 QF_NRA + SymPy arXiv:2611.08709 symbolic verifier (read-only --no-write).
  3. Zero-header cuda/relu_cone_sm89.cu static audit + C++20/CUDA parity manifests.
  4. Sealed blind-holdout manifest SHA-256 & zero-overlap integrity.
  5. Benchmark JSON integrity (Suite A, Suite B CPU/GPU, Suite C CPU/GPU, avoiding catalog,
     peak VRAM <= 12 GiB).
  6. LF-only SHA256SUMS.txt cryptographic integrity (when present).
  7. Working-tree cleanliness check (`git status --porcelain` -> dirty = 0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_LEAN_TOKENS = re.compile(r"\b(sorry|admit|sorryAx|axiom|native_decide|unsafe|grind)\b")
FORBIDDEN_LEAN_IMPORTS = re.compile(r"^\s*import\s+(Mathlib|Std|Batteries)\b", re.MULTILINE)
FORBIDDEN_AXIOMS = ("sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler")
INCLUDE_RE = re.compile(r"^\s*#\s*include\b", re.MULTILINE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_lean_comments(src: str) -> str:
    cleaned = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", cleaned)


def audit_lean_proofs() -> tuple[bool, list[str]]:
    """Compile all positive Lean 4.37.0 proofs (rc = 0) and 6/6 negative controls (rc = 1)."""
    messages: list[str] = []
    ok = True
    lean_dir = ROOT / "proofs" / "lean"
    pos_files = sorted(lean_dir.glob("*.lean"))
    neg_files = sorted((lean_dir / "neg").glob("*.lean"))

    if len(pos_files) < 3:
        return False, [f"Expected >= 3 positive Lean files, found {len(pos_files)}"]
    if len(neg_files) < 6:
        return False, [f"Expected >= 6 negative Lean controls, found {len(neg_files)}"]

    use_lake = (lean_dir / "lakefile.toml").exists()
    lean_env = {**os.environ, "ELAN_NO_UPDATE": "1"}
    if use_lake:
        t_lake = time.perf_counter()
        proc_lake = subprocess.run(
            ["lake", "build"],
            cwd=str(lean_dir),
            env=lean_env,
            check=False,
            capture_output=True,
            text=True,
        )
        dt_lake = time.perf_counter() - t_lake
        if proc_lake.returncode != 0:
            ok = False
            combined_lake = (proc_lake.stdout or "") + "\n" + (proc_lake.stderr or "")
            messages.append(
                f"FAIL lake build rc={proc_lake.returncode} ({dt_lake:.2f}s): "
                f"{combined_lake.strip()[:240]}"
            )
            return ok, messages
        messages.append(f"PASS lake build ({dt_lake:.2f}s)")

    for pf in pos_files:
        src = pf.read_text(encoding="utf-8")
        cleaned = _strip_lean_comments(src)
        m_tok = FORBIDDEN_LEAN_TOKENS.search(cleaned)
        if m_tok:
            ok = False
            messages.append(f"FAIL {pf.name}: forbidden token '{m_tok.group(1)}'")
            continue
        m_imp = FORBIDDEN_LEAN_IMPORTS.search(cleaned)
        if m_imp:
            ok = False
            messages.append(f"FAIL {pf.name}: forbidden import '{m_imp.group(1)}'")
            continue
        t0 = time.perf_counter()
        cmd = (
            ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", pf.name]
            if use_lake
            else ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(pf)]
        )
        proc = subprocess.run(
            cmd,
            cwd=str(lean_dir) if use_lake else None,
            env=lean_env,
            check=False,
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        bad_ax = [ax for ax in FORBIDDEN_AXIOMS if ax in combined]
        if proc.returncode != 0 or bad_ax:
            ok = False
            messages.append(
                f"FAIL {pf.name} rc={proc.returncode} bad_ax={bad_ax} ({dt:.2f}s): "
                f"{combined.strip()[:240]}"
            )
        else:
            ax_lines = [
                ln
                for ln in combined.splitlines()
                if "depends on axioms" in ln or "does not depend on any axioms" in ln
            ]
            messages.append(
                f"PASS {pf.name} ({len(ax_lines)} audited theorems, {dt:.2f}s, 0 forbidden axioms)"
            )

    for nf in neg_files:
        proc = subprocess.run(
            ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(nf)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 1:
            ok = False
            messages.append(f"FAIL NEG {nf.name}: expected rc=1, got rc={proc.returncode}")
        else:
            messages.append(f"PASS NEG {nf.name} (exited rc=1 as required)")

    return ok, messages


def audit_symbolic_verifier() -> tuple[bool, list[str]]:
    """Run read-only Z3/SymPy arXiv:2611.08709 verifier."""
    script = ROOT / "proofs" / "symbolic" / "verify_avoiding_lp.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--no-write"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, [f"FAIL symbolic verifier rc={proc.returncode}: {proc.stderr.strip()[:240]}"]
    first_line = (proc.stdout or "").strip().splitlines()[0]
    return True, [f"PASS symbolic verifier: {first_line}"]


def audit_cuda_and_cpp() -> tuple[bool, list[str]]:
    """Audit zero-header cuda/relu_cone_sm89.cu and C++/CUDA parity manifests."""
    messages: list[str] = []
    ok = True

    cu_path = ROOT / "cuda" / "relu_cone_sm89.cu"
    cu_src = cu_path.read_text(encoding="utf-8")
    incs = INCLUDE_RE.findall(cu_src)
    if incs:
        ok = False
        messages.append(f"FAIL cuda/relu_cone_sm89.cu has {len(incs)} #include directive(s)")
    else:
        messages.append(f"PASS cuda/relu_cone_sm89.cu: 0 #include directives ({len(cu_src)} chars)")

    cpp_bench = ROOT / "results" / "cpp_avx512_bench.json"
    if cpp_bench.exists():
        cb = json.loads(cpp_bench.read_text(encoding="utf-8"))
        sp_g = float(cb["asym_cone_grad_N1024_d128"]["avx512_speedup"])
        sp_e = float(cb["jumprelu_encode_B2048_N2048_d128"]["avx512_speedup"])
        if sp_g <= 1.0 or sp_e <= 1.0:
            ok = False
            messages.append(f"FAIL AVX-512 speedup <= 1.0: grad={sp_g:.2f}x enc={sp_e:.2f}x")
        else:
            messages.append(
                f"PASS C++20 AVX-512 bench: grad={sp_g:.2f}x, jumprelu_encode={sp_e:.2f}x over scalar"
            )
    else:
        ok = False
        messages.append("FAIL missing results/cpp_avx512_bench.json")

    cuda_bench = ROOT / "results" / "cuda_sm89_bench.json"
    if cuda_bench.exists():
        gb = json.loads(cuda_bench.read_text(encoding="utf-8"))
        p = gb["parity_100k"]
        if (
            not p["passed"]
            or p["jumprelu_mask_mismatches_vs_avx512"] != 0
            or p["jumprelu_max_err_vs_avx512"] > 1e-6
        ):
            ok = False
            messages.append(f"FAIL CUDA 100k parity manifest: {p}")
        else:
            messages.append(
                f"PASS sm_89 CUDA NVRTC manifest: 100k parity err={p['jumprelu_max_err_vs_avx512']:.3e}, "
                f"0 mask mismatches, {gb['ptx_bytes']} B PTX"
            )
    else:
        ok = False
        messages.append("FAIL missing results/cuda_sm89_bench.json")

    return ok, messages


def audit_holdout_manifests() -> tuple[bool, list[str]]:
    """Verify SHA-256 sealing and zero train/holdout overlap for all holdout manifests."""
    messages: list[str] = []
    ok = True
    mdir = ROOT / "results" / "holdout_manifests"
    files = sorted(mdir.glob("*.json"))
    if not files:
        return False, ["FAIL no sealed holdout manifests found in results/holdout_manifests/"]

    for mf in files:
        raw: dict[str, Any] = json.loads(mf.read_text(encoding="utf-8"))
        claimed = raw.pop("manifest_sha256", "")
        computed = sha256_bytes(json.dumps(raw, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        tr_h = {sha256_bytes(d.encode("utf-8")) for d in raw["train_docs"]}
        ho_h = {sha256_bytes(d.encode("utf-8")) for d in raw["blind_holdout_docs"]}
        overlap = len(tr_h & ho_h)
        if claimed != computed or overlap != 0 or int(raw["drop_first_k_tokens"]) != 2:
            ok = False
            messages.append(
                f"FAIL holdout manifest {mf.name}: sha_ok={claimed == computed} overlap={overlap}"
            )
        else:
            messages.append(
                f"PASS holdout manifest {mf.name}: sha256={claimed[:12]}, 0 overlap, "
                f"train={len(raw['train_docs'])}, holdout={len(raw['blind_holdout_docs'])}"
            )
    return ok, messages


def audit_results_manifests() -> tuple[bool, list[str]]:
    """Verify required empirical results files and VRAM cap <= 12 GiB."""
    messages: list[str] = []
    ok = True
    required = [
        "results/symbolic_lp_certs.json",
        "results/suite_a_cpu.json",
        "results/suite_b_cpu_qwen05b.json",
        "results/suite_b_gpu_sae.json",
        "results/suite_c_moe_cpu.json",
        "results/suite_c_moe_gpu.json",
        "results/avoiding_catalog.json",
    ]
    for rel in required:
        p = ROOT / rel
        if not p.exists():
            ok = False
            messages.append(f"FAIL missing required result file: {rel}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if rel == "results/suite_b_gpu_sae.json":
            max_vram = max(
                (float(c.get("peak_vram_mib", 0.0)) for c in data.get("cells", {}).values()),
                default=0.0,
            )
            if max_vram > 12288.0:
                ok = False
                messages.append(f"FAIL {rel}: peak VRAM {max_vram:.1f} MiB > 12288 MiB wall")
                continue
            messages.append(
                f"PASS {rel}: {len(data.get('cells', {}))} GPU cells, peak_vram={max_vram:.1f} MiB <= 12 GiB"
            )
        elif rel == "results/avoiding_catalog.json":
            n_cert = int(data.get("n_lean_certified_beating_sym_lp", 0))
            if n_cert < 4:
                ok = False
                messages.append(f"FAIL {rel}: expected >= 4 Lean-certified codes, got {n_cert}")
            else:
                messages.append(
                    f"PASS {rel}: {n_cert} Lean-certified (a,b)-avoiding codes beating sym LP"
                )
        else:
            messages.append(f"PASS {rel} ({p.stat().st_size} B)")
    return ok, messages


def audit_sha256sums() -> tuple[bool, list[str]]:
    """Verify LF-only SHA256SUMS.txt matches every listed tracked file bit-for-bit."""
    sums_path = ROOT / "SHA256SUMS.txt"
    if not sums_path.exists():
        return False, ["FAIL missing SHA256SUMS.txt"]
    raw = sums_path.read_bytes()
    if b"\r" in raw:
        return False, ["FAIL SHA256SUMS.txt contains CRLF (must be LF-only)"]
    checked = 0
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split("  ", 1)
        if len(parts) != 2:
            return False, [f"FAIL malformed SHA256SUMS line: {s}"]
        digest, rel = parts
        target = ROOT / rel
        if not target.exists():
            return False, [f"FAIL SHA256SUMS target missing: {rel}"]
        actual = sha256_file(target)
        if actual != digest:
            return False, [f"FAIL SHA256 mismatch for {rel}: {actual} != {digest}"]
        checked += 1
    return True, [f"PASS SHA256SUMS.txt ({checked} files verified, LF-only)"]


def git_dirty_lines() -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [ln for ln in proc.stdout.splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only master verifier for ReLU-Cone.")
    ap.add_argument("--skip-sha256", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    dirty_before = git_dirty_lines()
    t0 = time.perf_counter()

    checks: list[tuple[str, tuple[bool, list[str]]]] = [
        ("Lean 4.37.0 Proofs & Negative Controls", audit_lean_proofs()),
        ("Z3/SymPy arXiv:2611.08709 Verifier", audit_symbolic_verifier()),
        ("C++20 AVX-512 & sm_89 CUDA Parity", audit_cuda_and_cpp()),
        ("Sealed Blind-Holdout Manifests", audit_holdout_manifests()),
        ("Empirical Benchmark Manifests", audit_results_manifests()),
    ]
    if not args.skip_sha256:
        checks.append(("SHA256SUMS Integrity", audit_sha256sums()))

    all_ok = True
    for title, (ok, msgs) in checks:
        print(f"=== {title} ===")
        for m in msgs:
            print(f"  {m}")
        if not ok:
            all_ok = False

    dirty_after = git_dirty_lines()
    mutated = dirty_after != dirty_before
    print("=== Read-Only Worktree Audit ===")
    print(f"  dirty_before={len(dirty_before)} dirty_after={len(dirty_after)} mutated={mutated}")
    if mutated:
        all_ok = False
        print("  FAIL verify_all.py mutated the working tree!")
    if not args.allow_dirty and len(dirty_after) != 0:
        all_ok = False
        print(f"  FAIL working tree is not clean (dirty={len(dirty_after)})")

    dt = time.perf_counter() - t0
    print(f"\nSUMMARY: {'PASS' if all_ok else 'FAIL'} in {dt:.2f}s (dirty={len(dirty_after)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

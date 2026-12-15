#!/usr/bin/env python3
"""Suite A: Controlled k-sparse superposition, noisy SDM, antipodal & isotropic controls (0 B GPU)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from relu_cone.lp_bounds import capacity_headroom_table
from relu_cone.packing import (
    PackMode,
    cross_polytope,
    gram_audit,
    pack_spherical_code,
)
from relu_cone.sae import SAEConfig, train_and_eval_sae
from relu_cone.sigma_cone import fit_train_geometry
from relu_cone.stats import paired_cluster_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def _sample_k_sparse_signals(
    U: np.ndarray,
    k: int,
    n_samples: int,
    amp_ratio: float,
    seed: int,
    mutex_antipodal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate k-sparse non-negative signals x = sum_{j in S} a_j u_j."""
    rng = np.random.default_rng(seed)
    n, d = U.shape
    a_min = 2.0 / (1.0 + amp_ratio)
    a_max = a_min * amp_ratio
    half = n // 2

    supports = np.zeros((n_samples, k), dtype=np.int64)
    X = np.zeros((n_samples, d), dtype=np.float64)
    for i in range(n_samples):
        if mutex_antipodal and n == 2 * d:
            # Choose k distinct axes, then assign +e_j or -e_j (antipodal pairs never co-activate)
            axes = rng.choice(half, size=k, replace=False)
            signs = rng.integers(0, 2, size=k)
            supp = axes + signs * half
        else:
            supp = rng.choice(n, size=k, replace=False)
        amps = rng.uniform(a_min, a_max, size=k)
        supports[i] = supp
        X[i] = amps @ U[supp]
    return X, supports


def eval_k_sparse_recovery(
    U: np.ndarray,
    k: int,
    n_samples: int = 3000,
    amp_ratio: float = 1.5,
    seed: int = 0,
    mutex_antipodal: bool = False,
) -> dict[str, float]:
    """Tune JumpReLU threshold tau strictly on 20% dev, measure exact recovery on 80% holdout."""
    X, supports = _sample_k_sparse_signals(
        U, k=k, n_samples=n_samples, amp_ratio=amp_ratio, seed=seed, mutex_antipodal=mutex_antipodal
    )
    n_dev = int(0.20 * n_samples)
    scores = X @ U.T  # (n_samples, N)

    # Build true support boolean mask
    n = U.shape[0]
    true_mask = np.zeros((n_samples, n), dtype=bool)
    rows = np.arange(n_samples)[:, None]
    true_mask[rows, supports] = True

    # For each sample, exact recovery at tau requires:
    # max_inactive < tau <= min_active
    active_scores = np.where(true_mask, scores, np.inf)
    inactive_scores = np.where(~true_mask, scores, -np.inf)
    min_act = np.min(active_scores, axis=1)
    max_inact = np.max(inactive_scores, axis=1)

    # Tune tau on 20% dev slice only
    dev_min, dev_max = min_act[:n_dev], max_inact[:n_dev]
    lo = float(np.percentile(dev_max, 5))
    hi = float(np.percentile(dev_min, 95))
    if hi <= lo:
        cand_taus = np.linspace(float(np.min(dev_max)), float(np.max(dev_min)), 64)
    else:
        cand_taus = np.linspace(lo - 0.1, hi + 0.1, 128)
    best_tau = float(cand_taus[0])
    best_dev = -1.0
    for tau in cand_taus:
        acc = float(np.mean((dev_max < tau) & (dev_min >= tau)))
        if acc > best_dev:
            best_dev = acc
            best_tau = float(tau)

    # Evaluate frozen best_tau on 80% blind holdout
    ho_min, ho_max = min_act[n_dev:], max_inact[n_dev:]
    exact_vec = ((ho_max < best_tau) & (ho_min >= best_tau)).astype(np.float64)
    fp_rate = float(np.mean(ho_max >= best_tau))
    fn_rate = float(np.mean(ho_min < best_tau))
    return {
        "tau_dev": best_tau,
        "exact_recovery": float(np.mean(exact_vec)),
        "fp_rate": fp_rate,
        "fn_rate": fn_rate,
    }


def eval_noisy_sdm(
    U: np.ndarray,
    sigmas: tuple[float, ...] = (0.15, 0.25, 0.35),
    n_queries: int = 3000,
    seed: int = 0,
) -> dict[str, float]:
    """1-step noisy Hopfield / Sparse Distributed Memory (SDM) associative retrieval accuracy."""
    rng = np.random.default_rng(seed + 999)
    n, d = U.shape
    targets = rng.integers(0, n, size=n_queries)
    base = U[targets]
    out: dict[str, float] = {}
    for sig in sigmas:
        # Total Gaussian noise norm ~ sig * sqrt(d) / sqrt(d) = sig
        noise = rng.standard_normal((n_queries, d)) * (sig / np.sqrt(float(d)))
        q = base + noise
        pred = np.argmax(q @ U.T, axis=1)
        out[f"sigma_{sig:.2f}"] = float(np.mean(pred == targets))
    return out


def run_antipodal_negative_control(d: int = 32, n_samples: int = 12000) -> dict[str, Any]:
    """Mandatory Negative Control #2: Cross-Polytope (d=32, N=64, s+=0, s-=1).

    Unrestricted k=2 suffers exact 1/(2d - 1) = 1/63 antipodal cancellation (~0.9841),
    while mutually exclusive antipodal k=2 achieves exact 1.0000.
    """
    U = cross_polytope(d)
    g = gram_audit(U)
    unres = eval_k_sparse_recovery(
        U, k=2, n_samples=n_samples, amp_ratio=1.5, seed=17, mutex_antipodal=False
    )
    mutex = eval_k_sparse_recovery(
        U, k=2, n_samples=n_samples, amp_ratio=1.5, seed=17, mutex_antipodal=True
    )
    theoretical_unres = 1.0 - 1.0 / float(2 * d - 1)
    return {
        "d": d,
        "n": 2 * d,
        "max_s_plus": g.max_s_plus,
        "max_s_minus": g.max_s_minus,
        "unrestricted_k2_exact": unres["exact_recovery"],
        "theoretical_unrestricted_1_minus_1_over_63": theoretical_unres,
        "mutex_k2_exact": mutex["exact_recovery"],
        "cancellation_gap_pp": 100.0 * (mutex["exact_recovery"] - unres["exact_recovery"]),
    }


def run_isotropic_gaussian_control(
    d: int = 64, n_latents: int = 256, seeds: tuple[int, ...] = (0, 1, 2)
) -> dict[str, Any]:
    """Mandatory Negative Control #4: Isotropic N(0, I) stream.

    Confirms SigmaCone-Init (gamma=0.5) with Ledoit-Wolf shrinkage collapses cleanly
    to IsoCone (gamma=0.0) with zero Marchenko-Pastur overfitting on blind holdouts.
    """
    iso_fvus: list[float] = []
    sig_fvus: list[float] = []
    shrinkages: list[float] = []
    for s in seeds:
        rng = np.random.default_rng(5000 + s)
        X_tr = rng.standard_normal((2000, d))
        X_ho = rng.standard_normal((2000, d))
        geom = fit_train_geometry(X_tr)
        shrinkages.append(geom.shrinkage_alpha)
        r_iso = train_and_eval_sae(
            X_tr,
            X_ho,
            SAEConfig(
                arch="topk",
                n_latents=n_latents,
                k_active=8,
                init_mode="iso_cone",
                reg_mode="asym_one_sided",
                gamma=0.0,
                steps=140,
                seed=s,
                pack_steps_init=80,
            ),
            geom=geom,
        )
        r_sig = train_and_eval_sae(
            X_tr,
            X_ho,
            SAEConfig(
                arch="topk",
                n_latents=n_latents,
                k_active=8,
                init_mode="sigma_cone",
                reg_mode="asym_one_sided",
                gamma=0.5,
                steps=140,
                seed=s,
                pack_steps_init=80,
            ),
            geom=geom,
        )
        iso_fvus.append(float(r_iso["blind_fvu"]))
        sig_fvus.append(float(r_sig["blind_fvu"]))
    return {
        "d": d,
        "n_latents": n_latents,
        "seeds": list(seeds),
        "ledoit_wolf_shrinkage_mean": float(np.mean(shrinkages)),
        "iso_cone_blind_fvu_mean": float(np.mean(iso_fvus)),
        "sigma_cone_g05_blind_fvu_mean": float(np.mean(sig_fvus)),
        "abs_fvu_drift": float(abs(np.mean(sig_fvus) - np.mean(iso_fvus))),
    }


def run_suite_a(
    *,
    full: bool = False,
    seeds: tuple[int, ...] = (0, 1, 2),
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Suite A controlled superposition, noisy SDM, and mandatory controls."""
    t0 = time.perf_counter()
    modes: tuple[PackMode, ...] = ("random", "sym_welch", "one_sided", "asym_s_bound", "avoid_ab")

    # Core grid (d=16, 32, 64 in Phase 0; plus d=128 and larger expansion ratios in --full)
    configs: list[tuple[int, int, tuple[int, ...]]] = [
        (16, 64, (1, 2, 3)),
        (32, 128, (1, 2, 3, 4)),
        (64, 256, (1, 2, 3, 4, 5)),
    ]
    if full:
        configs.extend(
            [
                (16, 128, (1, 2, 3)),
                (32, 256, (1, 2, 3, 4)),
                (64, 512, (1, 2, 3, 4)),
                (128, 512, (1, 2, 3, 4, 5)),
            ]
        )

    sweep_results: list[dict[str, Any]] = []
    for d, n, ks in configs:
        pack_steps = 380 if n <= 256 else 260
        cell: dict[str, Any] = {"d": d, "n": n, "expansion": n // d, "modes": {}}
        per_seed_k3: dict[str, list[float]] = {m: [] for m in modes}

        for mode in modes:
            seed_runs: list[dict[str, Any]] = []
            for s in seeds:
                U = pack_spherical_code(
                    n=n,
                    d=d,
                    mode=mode,
                    seed=s,
                    steps=pack_steps,
                    s_minus_max=0.35,
                    a_band=-0.92,
                    b_band=-0.30,
                )
                g = gram_audit(U, a_band=-0.92, b_band=-0.30)
                k_metrics: dict[str, float] = {}
                for k in ks:
                    rec = eval_k_sparse_recovery(
                        U, k=k, n_samples=2500, amp_ratio=1.5, seed=100 + s
                    )
                    k_metrics[f"k{k}"] = rec["exact_recovery"]
                sdm = eval_noisy_sdm(U, sigmas=(0.15, 0.25, 0.35), n_queries=2500, seed=200 + s)
                if "k3" in k_metrics:
                    per_seed_k3[mode].append(k_metrics["k3"])
                seed_runs.append(
                    {
                        "seed": s,
                        "s_plus": g.max_s_plus,
                        "s_minus": g.max_s_minus,
                        "p999_s_plus": g.p999_s_plus,
                        "exact": k_metrics,
                        "sdm": sdm,
                    }
                )

            agg_exact = {
                f"k{k}": float(np.mean([r["exact"][f"k{k}"] for r in seed_runs])) for k in ks
            }
            agg_sdm = {
                sig_k: float(np.mean([r["sdm"][sig_k] for r in seed_runs]))
                for sig_k in ("sigma_0.15", "sigma_0.25", "sigma_0.35")
            }
            cell["modes"][mode] = {
                "s_plus_mean": float(np.mean([r["s_plus"] for r in seed_runs])),
                "s_minus_mean": float(np.mean([r["s_minus"] for r in seed_runs])),
                "exact_mean": agg_exact,
                "sdm_mean": agg_sdm,
                "runs": seed_runs,
            }

        # Dynamic-range sensitivity sweep at anchor cell (d=32, n=128)
        if d == 32 and n == 128:
            amp_sweep: dict[str, dict[str, float]] = {}
            for amp_r in (1.0, 1.5, 2.0):
                row_amp: dict[str, float] = {}
                for mode in ("sym_welch", "asym_s_bound", "avoid_ab"):
                    U_a = pack_spherical_code(
                        n=128, d=32, mode=mode, seed=0, steps=380, s_minus_max=0.35
                    )
                    row_amp[mode] = eval_k_sparse_recovery(
                        U_a, k=3, n_samples=2500, amp_ratio=amp_r, seed=333
                    )["exact_recovery"]
                amp_sweep[f"amp_{amp_r:.1f}"] = row_amp
            cell["amp_ratio_k3_sweep"] = amp_sweep

            # Paired cluster bootstrap on 2500 holdout queries comparing asym_s_bound vs sym_welch
            U_sym = pack_spherical_code(n=128, d=32, mode="sym_welch", seed=0, steps=380)
            U_asym = pack_spherical_code(
                n=128, d=32, mode="asym_s_bound", seed=0, steps=380, s_minus_max=0.35
            )
            X_sym, sup_sym = _sample_k_sparse_signals(
                U_sym, k=3, n_samples=2500, amp_ratio=1.5, seed=77
            )
            X_as, sup_as = _sample_k_sparse_signals(
                U_asym, k=3, n_samples=2500, amp_ratio=1.5, seed=77
            )
            r_sym = eval_k_sparse_recovery(U_sym, k=3, n_samples=2500, amp_ratio=1.5, seed=77)
            r_as = eval_k_sparse_recovery(U_asym, k=3, n_samples=2500, amp_ratio=1.5, seed=77)

            # Reconstruct holdout indicator vectors using tuned dev taus
            def _ho_vec(
                U_m: np.ndarray, X_m: np.ndarray, sup_m: np.ndarray, tau: float
            ) -> np.ndarray:
                sc = X_m[500:] @ U_m.T
                tm = np.zeros_like(sc, dtype=bool)
                tm[np.arange(sc.shape[0])[:, None], sup_m[500:]] = True
                mn = np.min(np.where(tm, sc, np.inf), axis=1)
                mx = np.max(np.where(~tm, sc, -np.inf), axis=1)
                return ((mx < tau) & (mn >= tau)).astype(np.float64)

            v_sym = _ho_vec(U_sym, X_sym, sup_sym, r_sym["tau_dev"])
            v_as = _ho_vec(U_asym, X_as, sup_as, r_as["tau_dev"])
            cell["k3_bootstrap_asym_vs_welch"] = paired_cluster_bootstrap(
                v_as, v_sym, n_boot=5000, seed=2026
            )

        sweep_results.append(cell)

    antipodal_ctrl = run_antipodal_negative_control(d=32, n_samples=12000)
    iso_ctrl = run_isotropic_gaussian_control(d=64, n_latents=256, seeds=seeds)
    lp_table = capacity_headroom_table(degree=8)

    report: dict[str, Any] = {
        "suite": "Suite_A_Superposition_SDM",
        "device": "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "seeds": list(seeds),
        "sweep": sweep_results,
        "antipodal_negative_control": antipodal_ctrl,
        "isotropic_gaussian_control": iso_ctrl,
        "lp_headroom_deg8": lp_table,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Suite A controlled superposition & SDM benchmarks."
    )
    ap.add_argument("--full", action="store_true", help="Include d=128 and 8x expansion cells")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "suite_a_cpu.json")
    args = ap.parse_args()

    rep = run_suite_a(full=args.full, out_path=args.out)
    print(f"Suite A complete in {rep['wall_sec']:.1f}s -> {args.out}")
    for cell in rep["sweep"]:
        d, n = cell["d"], cell["n"]
        sw = cell["modes"]["sym_welch"]
        ab = cell["modes"]["avoid_ab"]
        asb = cell["modes"]["asym_s_bound"]
        print(
            f"  (d={d:3d}, N={n:3d}): "
            f"sym_welch s+={sw['s_plus_mean']:.3f} k3={sw['exact_mean'].get('k3', 0):.4f} | "
            f"asym_s_bound s+={asb['s_plus_mean']:.3f} k3={asb['exact_mean'].get('k3', 0):.4f} | "
            f"avoid_ab s+={ab['s_plus_mean']:.3f} k3={ab['exact_mean'].get('k3', 0):.4f}"
        )
    ac = rep["antipodal_negative_control"]
    print(
        f"  [Antipodal Control d=32,N=64]: unrestricted k=2 = {ac['unrestricted_k2_exact']:.4f} "
        f"(theory {ac['theoretical_unrestricted_1_minus_1_over_63']:.4f}) vs. "
        f"mutex k=2 = {ac['mutex_k2_exact']:.4f}"
    )
    ic = rep["isotropic_gaussian_control"]
    print(
        f"  [Isotropic N(0,I) Control]: LW alpha={ic['ledoit_wolf_shrinkage_mean']:.3f}, "
        f"IsoCone FVU={ic['iso_cone_blind_fvu_mean']:.4f}, "
        f"SigmaCone(g=0.5) FVU={ic['sigma_cone_g05_blind_fvu_mean']:.4f}, "
        f"|drift|={ic['abs_fvu_drift']:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

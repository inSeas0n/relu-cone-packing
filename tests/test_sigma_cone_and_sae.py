"""Tests for SigmaCone-Init, Ledoit-Wolf isotropic control, SAE architectures, and bootstrap."""

from __future__ import annotations

import numpy as np

from relu_cone.packing import normalize_rows
from relu_cone.sae import SAEConfig, train_and_eval_sae
from relu_cone.sigma_cone import fit_train_geometry, sigma_cone_init
from relu_cone.stats import paired_cluster_bootstrap


def test_sigma_cone_gamma_zero_identity() -> None:
    rng = np.random.default_rng(12)
    X = rng.standard_normal((256, 16)) * np.linspace(0.5, 4.0, 16)[None, :]
    geom = fit_train_geometry(X)
    U = normalize_rows(rng.standard_normal((32, 16)))
    U0 = sigma_cone_init(U, geom, gamma=0.0)
    np.testing.assert_allclose(U0, U, atol=1e-12)


def test_ledoit_wolf_isotropic_collapse() -> None:
    rng = np.random.default_rng(99)
    X = rng.standard_normal((2000, 32))
    geom = fit_train_geometry(X)
    # On isotropic N(0, I), shrinkage alpha approaches 1.0 and effective rank ~ d
    assert geom.shrinkage_alpha > 0.7
    assert geom.eff_rank > 28.0


def test_sae_architectures_cpu_smoke() -> None:
    rng = np.random.default_rng(7)
    # Synthetic anisotropic stream
    scales = np.exp(np.linspace(1.5, -1.5, 32))
    X_tr = rng.standard_normal((400, 32)) * scales[None, :] + 0.5
    X_ho = rng.standard_normal((200, 32)) * scales[None, :] + 0.5
    blocks = np.repeat(np.arange(10), 20)
    geom = fit_train_geometry(X_tr)

    for arch in ("topk", "batchtopk", "jumprelu"):
        res = train_and_eval_sae(
            X_tr,
            X_ho,
            SAEConfig(
                arch=arch,
                n_latents=64,
                k_active=6,
                init_mode="sigma_cone",
                reg_mode="asym_one_sided",
                gamma=0.5,
                steps=40,
                seed=0,
                pack_steps_init=20,
            ),
            holdout_block_ids=blocks,
            geom=geom,
        )
        assert 0.0 <= res["blind_fvu"] <= 1.2
        assert len(res["per_block_fvu"]) == 10
        assert res["gram"]["max_norm_err"] < 1e-4


def test_paired_cluster_bootstrap_detects_shift() -> None:
    rng = np.random.default_rng(42)
    b = rng.normal(0.50, 0.02, size=80)
    a = b - 0.03
    cids = np.repeat(np.arange(40), 2)
    res = paired_cluster_bootstrap(a, b, cluster_ids=cids, n_boot=5000, seed=0)
    assert res["n_clusters"] == 40
    assert res["mean_diff"] < -0.025
    assert res["p_a_less_b"] < 0.001


def test_suite_b_stop_file_and_wall_budget_checkpoint(tmp_path: object) -> None:
    import time
    from pathlib import Path

    from bench.suite_b_llm_sae import _check_budget_or_stop

    base = Path(str(tmp_path))
    stop = base / "STOP"
    t0 = time.perf_counter()
    assert not _check_budget_or_stop(t0, wall_budget_sec=3600.0, stop_file=stop)
    stop.write_text("pause\n", encoding="utf-8")
    assert _check_budget_or_stop(t0, wall_budget_sec=3600.0, stop_file=stop)
    stop.unlink()
    assert _check_budget_or_stop(t0 - 10.0, wall_budget_sec=5.0, stop_file=stop)

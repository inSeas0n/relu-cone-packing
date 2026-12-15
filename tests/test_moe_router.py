"""Tests for overcomplete Top-k MoE router key geometry and Sinkhorn/bias calibration."""

from __future__ import annotations

import numpy as np

from relu_cone.moe_router import benchmark_router_modes, build_router_keys, evaluate_moe_router
from relu_cone.sigma_cone import calibrate_router_bias, fit_train_geometry


def test_sinkhorn_bias_cuts_anisotropic_peak_load() -> None:
    rng = np.random.default_rng(123)
    scales = np.exp(np.linspace(2.2, -1.2, 32))
    X_tr = rng.standard_normal((1600, 32)) * scales[None, :]
    X_ho = rng.standard_normal((1600, 32)) * scales[None, :]
    geom = fit_train_geometry(X_tr)
    X_tr_c = X_tr - geom.mean
    X_ho_c = X_ho - geom.mean

    W_iso = build_router_keys(64, 32, "iso_one_sided", geom=geom, seed=0, pack_steps=160)
    uncal = evaluate_moe_router(W_iso, X_ho_c, top_k=1, seed=0)
    bias = calibrate_router_bias(W_iso, X_tr_c, top_k=1, use_sinkhorn_init=True)
    cal = evaluate_moe_router(W_iso, X_ho_c, bias=bias, top_k=1, seed=0)

    assert uncal["router_s_plus"] < 0.05
    assert cal["peak_load_ratio"] < uncal["peak_load_ratio"]
    assert cal["norm_load_entropy"] > uncal["norm_load_entropy"]


def test_benchmark_router_modes_smoke() -> None:
    rng = np.random.default_rng(5)
    X_tr = rng.standard_normal((400, 16))
    X_ho = rng.standard_normal((400, 16))
    rep = benchmark_router_modes(
        X_tr,
        X_ho,
        n_experts=32,
        top_k=1,
        seeds=(0,),
        pack_steps=80,
        modes=("random", "sym_welch", "iso_one_sided", "sigma_cone_sinkhorn_bias"),
    )
    assert (
        rep["modes"]["iso_one_sided"]["router_s_plus_mean"]
        < rep["modes"]["sym_welch"]["router_s_plus_mean"]
    )

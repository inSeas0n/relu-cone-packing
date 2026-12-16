<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg" />
    <img alt="ReLU-Cone Packing Hero Banner" src="assets/hero-light.svg" width="100%" />
  </picture>
</p>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25262447.svg)](https://doi.org/10.5281/zenodo.25262447)
[![CI](https://github.com/inSeas0n/relu-cone-packing/actions/workflows/ci.yml/badge.svg)](https://github.com/inSeas0n/relu-cone-packing/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-1a73e8.svg)](LICENSE)
[![Data: CC0-1.0](https://img.shields.io/badge/Proofs%20%26%20Data-CC0--1.0-188038.svg)](LICENSE-DATA-CC0)
[![Monograph: CC-BY-4.0](https://img.shields.io/badge/Monograph-CC--BY--4.0-7c3aed.svg)](LICENSE-DOCS-CC-BY-4.0)

# ReLU-Cone: Asymmetric One-Sided & `(a,b)`-Avoiding Spherical Packing for Sparse Autoencoders, MoE Routers & Superposition Capacity

- **Author:** Jordan D. Endres (Independent Researcher · ORCID [`0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [`jordanendres.com`](https://jordanendres.com))
- **Archival DOIs:** Version `v1.0.0` [`10.5281/zenodo.25262447`](https://doi.org/10.5281/zenodo.25262447) · Concept (all versions) [`10.5281/zenodo.25262446`](https://doi.org/10.5281/zenodo.25262446) · Monograph PDF & arXiv source on [v1.0.0 Release](https://github.com/inSeas0n/relu-cone-packing/releases/tag/v1.0.0)

**ReLU-Cone** closes the mathematical and systems gap between **symmetric Welch/Gerzon line packing** ($`\max_{i \neq j} \lvert \langle u_i, u_j \rangle \rvert \le \mu`$) and **asymmetric one-sided / `(a,b)`-avoiding spherical packing** ([arXiv:2611.08709](https://arxiv.org/abs/2611.08709), $`\langle u_i, u_j \rangle \in [-1, a] \cup [b, s^+]`$) for non-negative sparse neural layers (`ReLU` / `JumpReLU` / `BatchTopK` Sparse Autoencoders, noisy Hopfield/SDM associative memory, and overcomplete `Top-k` Mixture-of-Experts routers).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="ReLU-Cone LP Headroom and Sealed Blind-Holdout Benchmarks" src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

It ships a **three-pillar formally verified and bare-metal benchmarked stack**:
1. **Pillar I (Formal Certification):** Standalone pure `Init`-only Lean 4.37.0 proof tower (**36 audited theorems** across 4 modules, `0` Mathlib, `0` Std, `0 sorryAx`, `0 native_decide`, `0 grind`) + **6/6 failing adversarial negative controls** (`rc = 1`) + Z3 `QF_NRA` / SymPy verifier reproducing all three Section 9 benchmarks (`47104`, `11178`, `2025`) of `arXiv:2611.08709` + **6 zero-axiom Lean-certified finite `(a,b)`-avoiding codes** (`d = 8..32`) beating symmetric Delsarte LP ceilings by **`1.20x–2.00x`**.
2. **Pillar II (Bare-Metal Hardware Engine):** Header-only C++20 `AVX-512` / `AVX2` / scalar engine (`include/relu_cone/`) with `nanobind` bindings (**`4.79x`** Gram repulsion and **`3.60x`** JumpReLU speedup on Ryzen 7 9800X3D) + zero-`#include` `sm_89` CUDA NVRTC kernels (`cuda/relu_cone_sm89.cu`) verified to $`\le 10^{-6}`$ float32 error and **`0` exact support mismatches across `100,000` vectors**.
3. **Pillar III (Sealed Blind-Holdout AI Benchmarks):** Pre-sealed contiguous document-block holdouts (`results/holdout_manifests/`, `0` train/holdout overlap, `drop_first_k_tokens = 2`, strict train-only centering & Ledoit–Wolf covariance, `n_boot = 5,000` paired cluster bootstrap) across controlled $`k`$-sparse superposition (Suite A), real LLM `JumpReLU`/`TopK`/`BatchTopK` SAEs on `Qwen2.5` & `SmolLM2` (Suite B), and overcomplete `Top-k` MoE routers (Suite C).

---

## Key Verified Results

### 1. Pillar I — Lean 4.37.0 Proof Tower, Z3/SymPy & LP Capacity Headroom

Degree-8 Delsarte/Levenshtein LP upper bounds (`proofs/symbolic/verify_avoiding_lp.py` -> `results/symbolic_lp_certs.json`) prove that excising the destructive intermediate negative band $`(a, b)`$ retains **`90.9%–100%`** of the **`2.00x–5.55x`** pure one-sided cardinality multiplier over symmetric line packing:

| $`(d, s^+)`$ | Band $`(a, b)`$ | Sym. Line LP | `(a,b)`-Avoid LP | One-Sided LP | Avoid / Sym | Retention |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(8, 0.00)` | `(-1.00, 0.00)` | `8.00` | **`16.00`** | `16.00` | **`2.00x`** | `100.0%` |
| `(8, 0.25)` | `(-0.85, -0.50)` | `15.00` | **`48.00`** | `48.00` | **`3.20x`** | `100.0%` |
| `(16, 0.00)` | `(-1.00, 0.00)` | `16.00` | **`32.00`** | `32.00` | **`2.00x`** | `100.0%` |
| `(16, 0.20)` | `(-0.85, -0.40)` | `42.67` | **`173.18`** | `173.18` | **`4.06x`** | `100.0%` |
| `(16, 0.25)` | `(-0.85, -0.50)` | `144.00` | **`309.79`** | `312.00` | **`2.15x`** | `99.3%` |
| `(32, 0.15)` | `(-0.85, -0.30)` | `111.71` | **`620.26`** | `620.26` | **`5.55x`** | `100.0%` |
| `(32, 0.20)` | `(-0.85, -0.40)` | `636.88` | **`1,623.97`** | `1,709.27` | **`2.55x`** | `95.0%` |
| `(64, 0.15)` | `(-0.85, -0.30)` | `2,725.39` | **`8,281.55`** | `9,107.95` | **`3.04x`** | `90.9%` |

**Zero-Axiom Lean 4.37.0 Finite `(a,b)`-Avoiding Code Catalog (`proofs/lean/CertifiedAvoidingCatalog.lean`):**

| Lean Theorem (`0` axioms) | $`d`$ | $`N`$ | Band $`(a, b)`$ | Target $`s^+`$ | Sym. LP Ceiling | Ratio vs. Sym. LP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cert_d8_n24_s1_4` | `8` | **`24`** | `(-1, -1/2)` | `1/4` | `15.00` | **`1.60x`** |
| `cert_d8_n240_e8roots` | `8` | **`240`** | `(-1, -1/2)` | `1/2` | `120.00` | **`2.00x`** |
| `cert_d12_n36_s1_5` | `12` | **`36`** | `(-1, -1/2)` | `1/5` | `22.15` | **`1.62x`** |
| `cert_d16_n56_s1_5` | `16` | **`56`** | `(-1, -1/2)` | `1/5` | `42.67` | **`1.31x`** |
| `cert_d24_n84_s1_6` | `24` | **`84`** | `(-1, -2/5)` | `1/6` | `70.00` | **`1.20x`** |
| `cert_d32_n112_s1_7` | `32` | **`112`** | `(-1, -2/5)` | `1/7` | `90.35` | **`1.24x`** |

All 4 positive Lean files compile cleanly under `lean -D warningAsError=true -D warn.sorry=true`:
- `proofs/lean/AsymmetricRecovery.lean` (10 audited theorems: T1a/T1b `JumpReLU` asymmetric & mutually exclusive `(a,b)`-avoiding recovery, exact pure-`Init` Welch bound, universal Cross-Polytope `2d` & Simplex `d+1`, `D_4` 24-cell).
- `proofs/lean/AvoidingDelsarteLP.lean` (14 audited theorems: T2a `arXiv:2611.08709` Theorem 1 LP soundness, constructive SOS bounds `16`, `32`, `48`, `173`, `2025`, `11178`, zero-axiom `mub16Code64_certified`).
- `proofs/lean/SigmaConeAndRouterBounds.lean` (6 audited theorems: T3a Top-1 MoE routing margin + Cauchy–Schwarz, T3b tempered $`\Sigma^{\gamma/2}`$ warp coherence bound & 2D sharpness).
- `proofs/lean/CertifiedAvoidingCatalog.lean` (6 zero-axiom pure-`Nat` shifted-vector code certificates).
- `proofs/lean/neg/*.lean` (**6/6 failing adversarial controls**, each verified to exit `rc = 1`).

---

### 2. Pillar II — Bare-Metal C++20 `AVX-512` & Zero-Header `sm_89` CUDA NVRTC

```math
\mathcal{E}(U; \beta, \lambda_{\text{gap}}, \lambda_-) = \frac{1}{\beta}\log\sum_{i \neq j} e^{\beta \langle u_i, u_j \rangle} + \frac{\lambda_{\text{gap}}}{N^2}\sum_{i \neq j}\operatorname{ReLU}\!\left(\frac{b-a}{2} - \left\lvert\langle u_i, u_j \rangle - \frac{a+b}{2}\right\rvert\right)^2 + \frac{\lambda_-}{N^2}\sum_{i \neq j}\operatorname{ReLU}(-\langle u_i, u_j \rangle - s^-)^2
```

- **Ryzen 7 9800X3D C++20 (`results/cpp_avx512_bench.json`):**
  - Asymmetric Gram repulsion (`N = 1024, d = 128`): Scalar `166.93 ms` -> AVX2 `41.98 ms` (`3.98x`) -> **AVX-512 `34.88 ms` (`4.79x`)**.
  - Fused `JumpReLU` encode (`B = 2048, N = 2048, d = 128`): Scalar `218.82 ms` -> AVX2 `64.04 ms` (`3.42x`) -> **AVX-512 `60.72 ms` (`3.60x`)**.
  - Cross-ISA parity (`ctest`): **`<= 1e-6` float32**, **`0` exact support mismatches** across `100,000` vectors (`d = 32, 37, 63, 120`, antipodal/collinear/zero extremes).
- **Zero-Header `sm_89` CUDA NVRTC (`cuda/relu_cone_sm89.cu` -> `results/cuda_sm89_bench.json`):**
  - Strictly `0` `#include` directives; dynamically compiled via NVRTC 13.0 for `compute_89` (`54,421 B` PTX).
  - **`100,000`-vector CUDA-vs-CPU parity:** exact **`0.0` float32 max error vs. Scalar**, **`2.38e-7` vs. AVX-512**, and **`0` exact support mismatches** on both `JumpReLU` and `BatchTopK` (plus `<= 3.45e-7` tiled Gram repulsion gradient parity across `d = 32, 63, 128`).
  - **Tiled $`O(Nd)`$ Gram repulsion (`asym_cone_grad_tile_sm89`):** `N = 8,192` in `301.81 ms` (`8 MiB` vs. `256 MiB` dense), `N = 16,384` in `1,209.49 ms` (`16 MiB` vs. `1,024 MiB`), and `N = 32,768, d = 128` in `4,843.65 ms` (**`32 MiB` vs. `4,096 MiB` dense = `128x` VRAM reduction**).
  - **Fused sparse encode (`B = 2048, N = 2048, d = 128`):** `JumpReLU` `10.39 ms` / `BatchTopK` `9.16 ms` end-to-end (`21.1x` vs. Scalar, `1.6x` end-to-end vs. AVX-512 including H2D/D2H transfers); scales cleanly to `B = 1024, N = 16,384, d = 256` in `62.70 ms`.

---

### 3. Pillar III — Sealed Blind-Holdout Empirical Benchmarks

#### Suite A — Controlled $`k`$-Sparse Non-Negative Superposition (`results/suite_a_cpu.json`, 3 seeds)

| Cell $`(d, N)`$ | `sym_welch` $`s^+`$ | `asym_s_bound` $`s^+`$ | `sym_welch` $`k=3`$ | `asym_s_bound` $`k=3`$ | `one_sided` $`k=3`$ | Gain vs. Welch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(16, 64)` `4x` | `0.2797` | `0.2046` | `0.3483` | **`0.6012`** | **`0.7632`** | **`+25.3 / +41.5 pp`** |
| `(32, 128)` `4x` | `0.2024` | `0.1256` | `0.7810` | **`0.9360`** | **`0.9478`** | **`+15.5 / +16.7 pp`** |
| `(32, 256)` `8x` | `0.2474` | `0.1874` | `0.5788` | **`0.8138`** | **`0.8192`** | **`+23.5 / +24.0 pp`** |
| `(64, 512)` `8x` | `0.1849` | `0.1359` | `0.6717` (`k=4`) | **`0.8820`** (`k=4`) | **`0.8912`** (`k=4`) | **`+21.0 / +22.0 pp`** |

- **Antipodal Negative Control (`d = 32, N = 64` Cross-Polytope):** Unrestricted $`k = 2`$ drops to `0.9865` (theory `1 - 1/63 = 0.9841`) vs. mutually exclusive $`k = 2`$ = **`1.0000`**.
- **Isotropic $`\mathcal{N}(0, I_{64})`$ Control:** Ledoit–Wolf shrinkage $`\alpha = 1.000`$, `IsoCone FVU = 0.54889`, `SigmaCone(g=0.5) FVU = 0.54889` (`|drift| = 0.00000`).

#### Suite B — Real LLM Sparse Autoencoders (`results/suite_b_cpu_qwen05b.json` & `results/suite_b_gpu_sae.json`)

Across 2 CPU cells (`Qwen2.5-0.5B` L12 `TopK` & compact-KDE `JumpReLU`, `0 B` GPU) and **7 Phase 2 GPU cells** (`Qwen2.5-1.5B` `4x`/`8x`/`16x`, `SmolLM2-1.7B` `4x`, `Qwen2.5-7B` L20 `4x` on `FineWeb-Edu` & `WikiText-2`, 3 seeds each, peak VRAM **`4,960.7 MiB <= 12 GiB`**, `size_vram = 0` post-teardown):

| Model / Cell | `Random` FVU / Dead | `DataSample` FVU / Dead / Dup | `SymWelch` FVU / $`s^+`$ | `IsoCone_g0` FVU / $`s^+`$ | `SigmaCone` Best FVU / Dead / $`s^+`$ / Dup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` L12 TopK `2x` | `0.3984` / `3.26%` | `0.3678` / `17.5%` / `261` | `0.4003` / `0.154` | `0.3993` / `0.163` | **`0.3976`** / `4.15%` / **`0.152`** / **`0`** (`g075`, `dCE=1.033`) |
| `Qwen2.5-0.5B` L12 JumpReLU `2x` | `0.3738` / `0.71%` | `0.4333` / `19.2%` / `255` | `0.3771` / `0.160` | `0.3774` / `0.164` | **`0.3762`** / **`0.24%`** / **`0.159`** / **`0`** (`g025`, **`dCE=0.979`**) |
| `Qwen2.5-1.5B` L12 FineWeb BTopK `4x` | `0.4741` / `14.1%` | `0.4478` / `23.3%` / `125` | `0.4739` / `0.467` | **`0.4725`** / `0.235` | `0.4741` / **`9.81%`** / **`0.214`** / **`0`** (`g075`, **`dCE=1.176`**) |
| `Qwen2.5-1.5B` L12 FineWeb JumpReLU `4x` | `0.4390` / `19.7%` | `0.5032` / `20.0%` / `82` | `0.4418` / `0.517` | `0.4413` / `0.238` | `0.4487` (`g025`) / **`0.60%`** (`g075`) / **`0.196`** / **`0`** (`abs=0.245`) |
| `Qwen2.5-1.5B` L6 WikiText BTopK `16x` | `1.5328` / `73.2%` | `0.4232` / `89.5%` / **`180,612`** | `0.5022` / `0.860` | `0.5497` / `0.739` | **`0.4183`** (`g025`) / **`51.2%`** (`g075`) / **`0.516`** / **`0`** (`p=0.0002`) |
| `SmolLM2-1.7B` L12 FineWeb BTopK `4x` | `0.5623` / `35.8%` | `0.5350` / `24.2%` / `93` | `0.5613` / `0.726` | **`0.5610`** / `0.566` | `0.5753` / **`18.2%`** / **`0.372`** / **`0`** (`g075`) |
| `SmolLM2-1.7B` L12 WikiText JumpReLU `4x` | `0.4210` / `36.4%` | `0.5148` / `45.2%` / `1,225` | `0.4231` / `0.743` | `0.4229` / `0.439` | `0.4606` / **`12.2%`** / **`0.273`** / **`0`** (`g05`, `dCE=0.972`) |
| `Qwen2.5-7B` L20 WikiText BTopK `4x` | `0.5649` / `63.0%` | `0.5456` / `94.1%` / **`33,231`** | `0.5590` / `0.898` | **`0.5618`** / `0.807` | `0.5881` / **`50.7%`** / **`0.710`** / **`0`** (`g075`, `eff_rank=14.1%`) |

Key findings across scale (`0.5B` -> `7B`):
- **High-expansion stabilization (`16x`, `N = 24,576`):** `Random_Init_NoReg` diverges (`FVU = 1.5328`, `dCE = 8.796`), `SymWelch` (`0.5022`) and `IsoCone_g0` (`0.5497`) destabilize, and `DataSample` collapses into `180,612` duplicate pairs (`89.5%` dead); **`SigmaCone_AsymReg`** achieves **`FVU = 0.4183`** (`p = 0.00020` on `n_boot = 5,000` paired cluster bootstrap vs. Random/SymWelch/IsoCone), **`0` duplicate pairs**, and **`89.2%` LM CE recovery**.
- **`JumpReLU` dead-latent suppression:** `SigmaCone_AsymReg` slashes dead latents **`12.7x–32.8x`** on `Qwen2.5-1.5B` (`19.7% -> 1.55% / 0.60%`) and **`3.0x`** on `SmolLM2-1.7B` (`36.4% -> 12.2%`), halves feature absorption (`0.493 -> 0.245`), and beats `DataSample`/`KMeans` on FVU (`p <= 0.0042`).
- **Honest `4x–8x` `BatchTopK` & `DataSample` tradeoff:** `IsoCone_AsymReg_g0` beats both `Random` and `SymWelch` on FVU across every `4x`/`8x` cell while eliminating duplicate pairs; high-$`\gamma`$ `SigmaCone` cuts dead latents by `12–18 pp` and delivers the lowest $`s^+`$ with `0` duplicates, while unregularized `DataSample`/`KMeans` trade lower raw `BatchTopK` FVU for up to **`94.1%` dead latents and `33,231–180,612` duplicate pairs ($`s^+ \ge 0.96`$)**.

#### Suite C — Overcomplete `Top-k` MoE Router Key-Table Geometry (`results/suite_c_moe_cpu.json` & `results/suite_c_moe_gpu.json`)

- **Isotropic (`E = 128..512, d = 64..256`):** `iso_one_sided` discovers exact Cross-Polytope geometry at $`E = 2d`$ (**$`s^+ = 0.0000`$** vs. `0.1120`/`0.0838` `sym_welch`) and beats `sym_welch` at $`E = 4d`$ (`0.0734` vs. `0.1139`), with `0.0` dead experts and wider Top-1 routing margin.
- **Real Anisotropic LLM Hidden States (`Qwen2.5-0.5B` CPU & `Qwen2.5-1.5B` GPU, `E = 128..512`, 3 seeds):**
  - Uncalibrated routers expose severe peak-load spikes (`iso_one_sided`: `5.60x–11.04x`; `sigma_cone_uncal`: `7.24x–15.85x`).
  - **`sigma_cone_sinkhorn_bias`** cuts peak load **`2.0x–2.65x`** below symmetric Welch across every scale: `Qwen2.5-0.5B` `E=256` Top-1 **`2.78x`** (vs. `4.97x` Welch, `0` dead, `H = 0.9814`); `Qwen2.5-1.5B` `E=256` Top-2 **`1.75x`** (vs. `3.83x` Welch, `0` dead, **`H = 0.9957`**); `Qwen2.5-1.5B` `E=512, d=128` Top-1 **`2.96x`** (vs. `7.83x` Welch, `H = 0.9800`); `Qwen2.5-1.5B` `E=512, d=256` Top-2 **`2.64x`** (vs. `5.49x` Welch, `H = 0.9788`, margin `0.0205` vs. `0.0188`, perturbation stability `0.792` vs. `0.764`).

---

## Honest Regime Boundaries & Mandatory Negative Controls

1. **Unconditional Win Regime:** $`k = 1`$ routing, non-negative $`k`$-sparse superposition, noisy SDM, and mutually exclusive antipodal concepts (`2.00x–5.55x` LP headroom; `+15.5` to `+25.3 pp` $`k = 3`$ exact recovery).
2. **Antipodal $`k \ge 2`$ Boundary:** Unbounded $`s^- = 1`$ fails on unrestricted co-active antipodal pairs (`0.9865` vs. `1.0000` mutex on the `d = 32` cross-polytope). Always bound $`s^-`$ (`asym_s_bound`) or restrict $`[-1, a]`$ to mutually exclusive pairs (`avoid_ab`).
3. **Real LLM Anisotropy on SAEs:** Symmetric Welch regularization degrades blind FVU relative to unregularized random init; unregularized `DataSample`/`KMeans` trade lower raw FVU for `17.5%–18.3%` dead latents and `261–404` duplicate pairs ($`s^+ \ge 0.96`$). `SigmaCone-Init + AsymCone-Reg` wins the clean low-coherence Pareto frontier (`0` duplicate pairs).
4. **Real LLM Anisotropy on MoE Routers:** Uncalibrated one-sided or $`\Sigma`$-warped routers spike peak load (`5.60x–7.24x`) on skewed token streams and require train-only Sinkhorn/bias calibration (`2.10x–2.78x` peak, `0` dead experts).
5. **Isotropic $`\mathcal{N}(0, I)`$ Control:** Ledoit–Wolf shrinkage ($`\alpha = 1.000`$) collapses `SigmaCone-Init` cleanly onto `IsoCone` (`0.00000` blind FVU drift).
6. **Adversarial Formal Controls:** `6/6` negative Lean 4.37.0 proof files in `proofs/lean/neg/*.lean` exit `rc = 1`, and `2/2` Z3 `QF_NRA` counterexample witnesses return `sat`.

---

## Verification & Reproduction

```bash
# Master read-only audit (Lean 4.37.0 + 6 neg controls + Z3/SymPy + parity + holdouts + SHA256 + dirty=0)
uv run python scripts/verify_all.py

# Lint, typecheck, and test suite
uv run ruff format --check .
uv run ruff check .
uv run ty check .
uv run pytest -q

# C++20 Scalar vs AVX2 vs AVX-512 100,000-vector parity test
ctest --test-dir build --output-on-failure

# Compile CC-BY-4.0 technical monograph offline
tectonic -X compile --only-cached paper/relu_cone_frontier.tex
```

---

## Licensing, Attribution & Disclaimer

- **Code (`src/`, `include/`, `cuda/`, `bench/`, `scripts/`, `tests/`):** [MIT License](LICENSE) (2026 Jordan D. Endres)
- **Formal Proofs & Benchmark Data (`proofs/`, `results/`):** [CC0 1.0 Universal](LICENSE-DATA-CC0)
- **Technical Monograph (`paper/`):** [CC BY 4.0](LICENSE-DOCS-CC-BY-4.0)
- **Author:** Jordan D. Endres (Independent Researcher, ORCID: [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com))

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

Portions of proof engineering, C++20/CUDA kernel scaffolding, and technical drafting were assisted by Gemini 4 Neon (xHigh) under human direction; every theorem is kernel-verified by Lean 4.37.0 or Z3/SymPy, and every empirical measurement is reproduced directly from sealed local benchmarks.

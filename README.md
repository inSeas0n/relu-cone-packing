<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="ReLU-Cone Packing: Asymmetric One-Sided and (a,b)-Avoiding Spherical Packing for SAEs and MoE Routers" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/relu-cone-packing/releases/tag/v1.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/relu-cone-packing?style=flat-square&color=1a73e8&label=Release" alt="Release v1.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25262447"><img src="https://img.shields.io/badge/v1.0.0_DOI-10.5281%2Fzenodo.25262447-1a73e8?style=flat-square" alt="v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/relu-cone-packing/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/relu-cone-packing/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/systems#relu-cone"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="https://jordanendres.com/papers/relu-cone-packing.pdf"><img src="https://img.shields.io/badge/Preprint-12pp_PDF-0f9d58?style=flat-square" alt="12-Page Preprint PDF"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`spherical-codes-records`](https://github.com/inSeas0n/spherical-codes-records) · [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [Agent Index](llms.txt) · [All 16 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# ReLU-Cone (`v1.0.0`)

**ReLU-Cone** bridges symmetric Welch/Gerzon line packing and asymmetric one-sided / `(a,b)`-avoiding spherical packing ([arXiv:2611.08709](https://arxiv.org/abs/2611.08709)) for non-negative sparse neural layers (`JumpReLU`/`BatchTopK` Sparse Autoencoders and overcomplete `Top-k` MoE routers). It pairs 36 standalone pure-`Init` Lean 4.37.0 theorems and Z3/SymPy LP certificates with bare-metal C++20 `AVX-512` and zero-header `sm_89` CUDA NVRTC kernels validated on sealed blind-holdout LLM benchmarks (`Qwen2.5-0.5B/1.5B/7B`, `SmolLM2-1.7B`).

### Key Verified Results (`v1.0.0`)

| Pillar / Suite | Baseline | **ReLU-Cone (`v1.0.0`)** | Measured Gain / Verdict |
| :--- | :--- | :--- | :--- |
| **Deg-8 `(a,b)`-Avoiding LP & 6 Finite Codes** | Symmetric Delsarte LP | **`2.00×–5.55×` LP headroom · 6 zero-axiom codes** | **`90.9%–100%` one-sided retention · `1.20×–2.00×` beats** |
| **Lean 4.37.0 + Z3/SymPy Tower** | `arXiv:2611.08709` §9 | **36 pure-`Init` theorems (`0` Mathlib) + 6 neg gates** | **Reproduces `47104/11178/2025` · 6/6 neg `rc=1`** |
| **C++20 `AVX-512` + `sm_89` CUDA NVRTC** | Scalar / dense `N²` Gram | **`4.79×` Gram grad · `3.60×` JumpReLU · `32 MiB` @ `32K`** | **`128×` VRAM cut · `0.0` err · `0/100k` mismatches** |
| **Suite A: Controlled `k`-Sparse Superposition** | `SymWelch` (`k=3`) | **`asym_s_bound` & `one_sided` recovery** | **`+15.5` to `+25.3 pp` (`+41.5 pp` one-sided)** |
| **Suite B: Real LLM SAEs (`0.5B`–`7B`)** | `Random` / `DataSample` | **`SigmaCone` `16×` FVU `0.4183` · `0` dup pairs** | **`12.7×–32.8×` fewer JumpReLU dead (`p=0.0002`)** |
| **Suite C: Overcomplete MoE Routers** | `SymWelch` (`E=128..512`) | **`sigma_cone_sinkhorn_bias` peak `1.75×–2.96×`** | **`2.0×–2.65×` lower peak load · `0` dead experts** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="ReLU-Cone LP Headroom and Sealed Blind-Holdout Benchmarks" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```bash
# 1. Master read-only audit (36 Lean 4.37.0 + 6 neg + Z3/SymPy + parity + holdouts + SHA256)
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python scripts/verify_all.py

# 2. Lint, typecheck, unit tests & C++20 100,000-vector cross-ISA parity
uv run ruff check . && uv run ty check . && uv run pytest -q
ctest --test-dir build --output-on-failure

# 3. Compile CC-BY-4.0 technical monograph offline
tectonic -X compile --only-cached paper/relu_cone_frontier.tex
```

## Deep-Dive Documentation

- **Formal Proofs & LP Catalog:** [`docs/PROOFS.md`](docs/PROOFS.md) — Full 8-row Degree-8 LP headroom table, 6 zero-axiom Lean 4.37.0 finite `(a,b)`-avoiding codes, all 36 theorems, and 6/6 adversarial negative gates.
- **Kernels, Blind-Holdout Suites & Boundaries:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Repulsion objective, `AVX-512` & `sm_89` CUDA timings, Suites A/B/C full tables (`Qwen2.5-0.5B/1.5B/7B`, `SmolLM2-1.7B`), and all 6 honest regime boundaries.
- **Technical Monograph & Agent Index:** [`paper/relu_cone_frontier.tex`](paper/relu_cone_frontier.tex) · [12-Page Preprint PDF](https://jordanendres.com/papers/relu-cone-packing.pdf) · [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · Concept DOI [`10.5281/zenodo.25262446`](https://doi.org/10.5281/zenodo.25262446).

<details>
<summary>BibTeX Citation (ReLU-Cone v1.0.0)</summary>

```bibtex
@software{endres2026relucone,
  author       = {Jordan D. Endres},
  title        = {ReLU-Cone: Asymmetric One-Sided and (a,b)-Avoiding Spherical Packing for Sparse Autoencoders, MoE Routers, and Superposition Capacity},
  year         = {2026},
  month        = dec,
  version      = {1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25262447},
  url          = {https://doi.org/10.5281/zenodo.25262447}
}
```

</details>

## Licensing & Attribution

- **Code** (`src/`, `include/`, `cuda/`, `bench/`, `scripts/`, `tests/`): **MIT** ([LICENSE](LICENSE)). **Proofs & Data** (`proofs/`, `results/`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Monograph** (`paper/`): **CC-BY-4.0** ([LICENSE-DOCS-CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0)).
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and manuscript drafts are developed with AI assistance (Gemini 4 Neon xHigh); all mathematical statements, Lean 4 / Z3 proofs, and empirical benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

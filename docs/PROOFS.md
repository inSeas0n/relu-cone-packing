# ReLU-Cone (`v1.0.0`) Formal Proofs & LP Capacity Bounds

Companion formal-verification reference to [`../README.md`](../README.md). All 4 positive Lean files compile cleanly under `lean -D warningAsError=true -D warn.sorry=true` (`leanprover/lean4:v4.37.0`, pure `Init`-only: `0` Mathlib, `0` Std, `0 sorryAx`, `0 native_decide`, `0 grind`).

## Degree-8 Delsarte/Levenshtein LP Capacity Headroom

Symbolic LP upper bounds ([`../proofs/symbolic/verify_avoiding_lp.py`](../proofs/symbolic/verify_avoiding_lp.py) → [`../results/symbolic_lp_certs.json`](../results/symbolic_lp_certs.json)) reproduce all three Section 9 benchmarks (`47104`, `11178`, `2025`) of [arXiv:2611.08709](https://arxiv.org/abs/2611.08709) and prove that excising the destructive intermediate negative band $`(a, b)`$ retains **`90.9%–100%`** of the **`2.00x–5.55x`** pure one-sided cardinality multiplier over symmetric line packing:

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

## Zero-Axiom Lean 4.37.0 Finite `(a,b)`-Avoiding Code Catalog (`proofs/lean/CertifiedAvoidingCatalog.lean`)

| Lean Theorem (`0` axioms) | $`d`$ | $`N`$ | Band $`(a, b)`$ | Target $`s^+`$ | Sym. LP Ceiling | Ratio vs. Sym. LP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cert_d8_n24_s1_4` | `8` | **`24`** | `(-1, -1/2)` | `1/4` | `15.00` | **`1.60x`** |
| `cert_d8_n240_e8roots` | `8` | **`240`** | `(-1, -1/2)` | `1/2` | `120.00` | **`2.00x`** |
| `cert_d12_n36_s1_5` | `12` | **`36`** | `(-1, -1/2)` | `1/5` | `22.15` | **`1.62x`** |
| `cert_d16_n56_s1_5` | `16` | **`56`** | `(-1, -1/2)` | `1/5` | `42.67` | **`1.31x`** |
| `cert_d24_n84_s1_6` | `24` | **`84`** | `(-1, -2/5)` | `1/6` | `70.00` | **`1.20x`** |
| `cert_d32_n112_s1_7` | `32` | **`112`** | `(-1, -2/5)` | `1/7` | `90.35` | **`1.24x`** |

## Lean 4.37.0 Proof Tower (36 Positive Theorems + 6 Negative Gates)

- `proofs/lean/AsymmetricRecovery.lean` (10 audited theorems): T1a/T1b `JumpReLU` asymmetric & mutually exclusive `(a,b)`-avoiding recovery, exact pure-`Init` Welch bound, universal Cross-Polytope `2d` & Simplex `d+1`, `D_4` 24-cell.
- `proofs/lean/AvoidingDelsarteLP.lean` (14 audited theorems): T2a `arXiv:2611.08709` Theorem 1 LP soundness, constructive SOS bounds `16`, `32`, `48`, `173`, `2025`, `11178`, zero-axiom `mub16Code64_certified`.
- `proofs/lean/SigmaConeAndRouterBounds.lean` (6 audited theorems): T3a Top-1 MoE routing margin + Cauchy–Schwarz, T3b tempered $`\Sigma^{\gamma/2}`$ warp coherence bound & 2D sharpness.
- `proofs/lean/CertifiedAvoidingCatalog.lean` (6 zero-axiom pure-`Nat` shifted-vector code certificates).
- `proofs/lean/neg/*.lean` (**6/6 failing adversarial controls**, each verified to exit `rc = 1`) plus `2/2` Z3 `QF_NRA` counterexample witnesses returning `sat`.

import ReluConePacking

/-!
# The Theorems of ReLU-Cone, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Prop`).
- Each theorem `example` restates all 28 curated headline theorems across the three core paper
  theorem families (`T1`–`T3`) and the 6 zero-axiom certified finite `(a,b)`-avoiding codes with
  their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`7` zero-axiom,
  `21` `[propext, Classical.choice, Quot.sound]`; `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

namespace ReLUCone.Challenge

/-! ## Section 1: Theorem Family T1 — Asymmetric & `(a,b)`-Avoiding Recovery and Welch Dominance -/

section T1
open ReLUCone.AsymmetricRecovery

/-! ### T1 Definitions (Definitional Unfolding Checks) -/

example : sumInt [] = 0 := rfl
example (x : Int) (xs : List Int) : sumInt (x :: xs) = x + sumInt xs := rfl

example (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int) (i : Nat) :
    resp supp a ip i = sumInt (supp.map (fun j => a j * ip i j)) := rfl

example (f : Nat → Int) : sumFin 0 f = 0 := rfl
example (m : Nat) (f : Nat → Int) : sumFin (m + 1) f = sumFin m f + f m := rfl

example (d i r : Nat) :
    crossPoly d i r =
      if i < d then
        if r == i then 1 else 0
      else
        if r == i - d then -1 else 0 := rfl

example (d i r : Nat) :
    simplexVec d i r = if r == i then (d : Int) else -1 := rfl

example (ys : List Int) : dotList [] ys = 0 := rfl
example (x : Int) (xs : List Int) (y : Int) (ys : List Int) :
    dotList (x :: xs) (y :: ys) = x * y + dotList xs ys := rfl

example : d4Cell24.length = 24 := rfl

/-! ### T1 Headline Theorems -/

example
    (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int)
    (scale aMin aMax sPlus sMinus tau : Int)
    (hScalePos : 0 < scale)
    (haMinPos : 0 < aMin)
    (hsPlusNonneg : 0 ≤ sPlus)
    (hsMinusNonneg : 0 ≤ sMinus)
    (hNodup : supp.Nodup)
    (hAmp : ∀ j, j ∈ supp → aMin ≤ a j ∧ a j ≤ aMax)
    (hDiag : ∀ u, ip u u = scale)
    (hPosCoh : ∀ u v, u ≠ v → ip u v ≤ sPlus)
    (hNegCoh : ∀ u v, u ≠ v → -sMinus ≤ ip u v)
    (hTauLo : (supp.length : Int) * (aMax * sPlus) < tau)
    (hTauHi : tau + ((supp.length - 1 : Nat) : Int) * (aMax * sMinus) ≤ aMin * scale) :
    ∀ i, (tau ≤ resp supp a ip i) ↔ (i ∈ supp) :=
  jumprelu_asymmetric_recovery supp a ip scale aMin aMax sPlus sMinus tau
    hScalePos haMinPos hsPlusNonneg hsMinusNonneg hNodup hAmp hDiag hPosCoh hNegCoh hTauLo hTauHi

example
    (j0 : Nat) (a : Nat → Int) (ip : Nat → Nat → Int)
    (scale aMin aMax sPlus tau : Int)
    (hScalePos : 0 < scale)
    (haMinPos : 0 < aMin)
    (hsPlusNonneg : 0 ≤ sPlus)
    (hAmp : aMin ≤ a j0 ∧ a j0 ≤ aMax)
    (hDiag : ip j0 j0 = scale)
    (hPosCoh : ∀ u v, u ≠ v → ip u v ≤ sPlus)
    (hTauLo : aMax * sPlus < tau)
    (hTauHi : tau ≤ aMin * scale) :
    ∀ i, (tau ≤ resp [j0] a ip i) ↔ (i = j0) :=
  jumprelu_k1_sminus_free j0 a ip scale aMin aMax sPlus tau
    hScalePos haMinPos hsPlusNonneg hAmp hDiag hPosCoh hTauLo hTauHi

example
    (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int)
    (Mutex : Nat → Nat → Prop)
    (scale aMin aMax sPlus aBand bBand tau : Int)
    (hScalePos : 0 < scale)
    (haMinPos : 0 < aMin)
    (hsPlusNonneg : 0 ≤ sPlus)
    (hbNonpos : bBand ≤ 0)
    (hNodup : supp.Nodup)
    (hAmp : ∀ j, j ∈ supp → aMin ≤ a j ∧ a j ≤ aMax)
    (hNoMutexInSupp : ∀ u, u ∈ supp → ∀ v, v ∈ supp → ¬ Mutex u v)
    (hDiag : ∀ u, ip u u = scale)
    (hAvoid : ∀ u v, u ≠ v →
      ip u v ≤ sPlus ∧
      (Mutex u v → -scale ≤ ip u v ∧ ip u v ≤ aBand) ∧
      (¬ Mutex u v → bBand ≤ ip u v))
    (hTauLo : (supp.length : Int) * (aMax * sPlus) < tau)
    (hTauHi : tau + ((supp.length - 1 : Nat) : Int) * (aMax * (-bBand)) ≤ aMin * scale) :
    ∀ i, (tau ≤ resp supp a ip i) ↔ (i ∈ supp) :=
  avoiding_antipodal_recovery supp a ip Mutex scale aMin aMax sPlus aBand bBand tau
    hScalePos haMinPos hsPlusNonneg hbNonpos hNodup hAmp hNoMutexInSupp hDiag hAvoid hTauLo hTauHi

example
    (d N : Nat) (U : Nat → Nat → Int) (S : Int)
    (hNorm : ∀ i, i < N → sumFin d (fun r => U i r * U i r) = S) :
    ((N : Int) * S) * ((N : Int) * S) ≤
      (d : Int) * sumFin N (fun i => sumFin N (fun j =>
        let g := sumFin d (fun r => U i r * U j r)
        g * g)) :=
  welch_bound_gram d N U S hNorm

example
    (d N : Nat) (U : Nat → Nat → Int) (S muSq Q : Int)
    (hNPos : 0 < N) (hSPos : 0 < S) (hQPos : 0 < Q)
    (hNorm : ∀ i, i < N → sumFin d (fun r => U i r * U i r) = S)
    (hCoh : ∀ i j, i < N → j < N → i ≠ j →
      let g := sumFin d (fun r => U i r * U j r)
      Q * (g * g) ≤ muSq * (S * S)) :
    (N : Int) * (Q - (d : Int) * muSq) ≤ (d : Int) * (Q - muSq) :=
  welch_sym_cardinality_ceiling d N U S muSq Q hNPos hSPos hQPos hNorm hCoh

example (d : Nat) :
    (∀ i, i < 2 * d → sumFin d (fun r => crossPoly d i r * crossPoly d i r) = 1) ∧
    (∀ i j, i < 2 * d → j < 2 * d → i ≠ j →
      sumFin d (fun r => crossPoly d i r * crossPoly d j r) ≤ 0) :=
  cross_polytope_universal d

example (d : Nat) :
    (∀ i, i < d + 1 → sumFin (d + 1) (fun r => simplexVec d i r) = 0) ∧
    (∀ i, i < d + 1 → sumFin (d + 1) (fun r => simplexVec d i r * simplexVec d i r) =
      (d : Int) * ((d + 1 : Nat) : Int)) ∧
    (∀ i j, i < d + 1 → j < d + 1 → i ≠ j →
      sumFin (d + 1) (fun r => simplexVec d i r * simplexVec d j r) = -((d + 1 : Nat) : Int)) :=
  simplex_universal d

example :
    (∀ d, 1 ≤ d → 2 * d > d) ∧
    (∀ i, i < 16 → sumFin 8 (fun r => crossPoly 8 i r * crossPoly 8 i r) = 1) ∧
    (∀ i j, i < 16 → j < 16 → i ≠ j →
      sumFin 8 (fun r => crossPoly 8 i r * crossPoly 8 j r) ≤ 0) ∧
    (16 > 15) ∧
    (d4Cell24.length = 24 ∧ checkPairsAvoid d4Cell24 2 [-2, -1, 0, 1] = true) :=
  relu_cone_dominates_welch_witnesses

end T1

/-! ## Section 2: Theorem Family T2 — `(a,b)`-Avoiding Delsarte/Levenshtein LP & Rational SOS -/

section T2
open ReLUCone.AvoidingDelsarteLP

/-! ### T2 Definitions (Definitional Unfolding Checks) -/

example (f : Nat → Int) : sumFin 0 f = 0 := rfl
example (m : Nat) (f : Nat → Int) : sumFin (m + 1) f = sumFin m f + f m := rfl

example (N : Nat) (F : Nat → Nat → Int) :
    offDiagSum N F = sumFin N (fun i => sumFin N (fun j => if i = j then 0 else F i j)) := rfl

example (N : Nat) (F : Nat → Nat → Int) :
    fullDoubleSum N F = sumFin N (fun i => sumFin N (fun j => F i j)) := rfl

example (p q aN aD bN bD sN sD : Int) :
    InAllowedSet p q aN aD bN bD sN sD =
      ((-q ≤ p ∧ p * aD ≤ aN * q) ∨ (bN * q ≤ p * bD ∧ p * sD ≤ sN * q)) := rfl

example (t : Int) : evalPoly [] t = 0 := rfl
example (c : Int) (rest : List Int) (t : Int) :
    evalPoly (c :: rest) t = c + t * evalPoly rest t := rfl

example (k : Int) (cs : List Int) : polyScale k cs = cs.map (fun c => k * c) := rfl

example (ys : List Int) : dotIntList [] ys = 0 := rfl
example (x : Int) (xs : List Int) (y : Int) (ys : List Int) :
    dotIntList (x :: xs) (y :: ys) = x * y + dotIntList xs ys := rfl

example (u : List Int) : normSqList u = dotIntList u u := rfl

example (dot ni nj num den : Int) :
    cosLeRat dot ni nj num den =
      (if num ≥ 0 then
        (dot ≤ 0) || (dot * dot * den * den ≤ num * num * ni * nj)
      else
        (dot < 0) && (num * num * ni * nj ≤ dot * dot * den * den)) := rfl

example (dot ni nj num den : Int) :
    cosGeRat dot ni nj num den =
      (if num ≤ 0 then
        (dot ≥ 0) || (dot * dot * den * den ≤ num * num * ni * nj)
      else
        (dot > 0) && (num * num * ni * nj ≤ dot * dot * den * den)) := rfl

example (u v : List Int) (aN aD bN bD sN sD : Int) :
    pairInAvoidingSet u v aN aD bN bD sN sD =
      (cosLeRat (dotIntList u v) (normSqList u) (normSqList v) aN aD ||
        (cosGeRat (dotIntList u v) (normSqList u) (normSqList v) bN bD &&
         cosLeRat (dotIntList u v) (normSqList u) (normSqList v) sN sD)) := rfl

/-! ### T2 Headline Theorems -/

example
    (N D : Nat) (f0 f1 : Int) (fk M : Nat → Int)
    (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hf0Pos : 0 < f0)
    (hA2 : ∀ k, k < D → 0 ≤ fk (k + 1))
    (hPSD : ∀ k, k < D → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = f1)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExpansion : fullDoubleSum N F =
      f0 * ((N : Int) * (N : Int)) + sumFin D (fun k => fk (k + 1) * M (k + 1))) :
    0 < f0 ∧ (N : Int) * f0 ≤ f1 :=
  delsarte_avoiding_lp_sound N D f0 f1 fk M F hNPos hf0Pos hA2 hPSD hDiag hA1 hExpansion

example
    (p q aN aD bN bD sN sD A : Int)
    (hq : 0 < q) (haD : 0 < aD) (hbD : 0 < bD) (hsD : 0 < sD)
    (hab : aN * bD < bN * aD)
    (hbs : bN * sD ≤ sN * bD)
    (hIn : InAllowedSet p q aN aD bN bD sN sD) :
    (p * aD - aN * q) * (p * bD - bN * q) * (p * sD - sN * q) * (A * A) ≤ 0 :=
  odd_avoiding_kernel_nonpos p q aN aD bN bD sN sD A hq haD hbD hsD hab hbs hIn

example
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 4 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 2352)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      49 * ((N : Int) * (N : Int)) + sumFin 4 (fun k =>
        (match k with | 0 => 308 | 1 => 707 | 2 => 868 | _ => 420) * M (k + 1))) :
    N ≤ 48 :=
  cert_d8_s1_4_le_48 N M F hNPos hPSD hDiag hA1 hExp

example
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 4 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 67712)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      391 * ((N : Int) * (N : Int)) + sumFin 4 (fun k =>
        (match k with | 0 => 4576 | 1 => 15105 | 2 => 29280 | _ => 18360) * M (k + 1))) :
    N ≤ 173 :=
  cert_d16_s1_5_le_173 N M F hNPos hPSD hDiag hA1 hExp

example
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 3 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 10125)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      5 * ((N : Int) * (N : Int)) + sumFin 3 (fun k =>
        (match k with | 0 => 110 | 1 => 693 | _ => 9317) * M (k + 1))) :
    N ≤ 2025 :=
  cert_d22_arxiv_le_2025 N M F hNPos hPSD hDiag hA1 hExp

example
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 5 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 26257122)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      2349 * ((N : Int) * (N : Int)) + sumFin 5 (fun k =>
        (match k with
         | 0 => 24679 | 1 => 609290 | 2 => 3032964 | 3 => 2347840 | _ => 20240000) * M (k + 1))) :
    N ≤ 11178 :=
  cert_d23_arxiv_le_11178 N M F hNPos hPSD hDiag hA1 hExp

example :
    polyTrim cert_d8_s0_geg = polyTrim cert_d8_s0_sos ∧
    evalPoly cert_d8_s0_geg 1 = 16 ∧
    polyTrim cert_d16_s0_geg = polyTrim cert_d16_s0_sos ∧
    evalPoly cert_d16_s0_geg 1 = 32 ∧
    polyTrim cert_d8_s1_4_geg = polyTrim cert_d8_s1_4_sos ∧
    evalPoly cert_d8_s1_4_geg 1 = 2352 ∧
    polyTrim cert_d16_s1_5_geg = polyTrim cert_d16_s1_5_sos ∧
    evalPoly cert_d16_s1_5_geg 1 = 67712 ∧
    polyTrim cert_d22_2025_geg = polyTrim cert_d22_2025_sos ∧
    evalPoly cert_d22_2025_geg 1 = 10125 ∧
    polyTrim cert_d23_11178_geg = polyTrim cert_d23_11178_sos ∧
    evalPoly cert_d23_11178_geg 1 = 26257122 :=
  certified_avoiding_upper_bounds

example :
    mub16Code64.length = 64 ∧
    checkAvoidingCode mub16Code64 16 (-1) 1 (-1) 4 1 4 = true :=
  mub16Code64_certified

end T2

/-! ## Section 3: Theorem Family T3 — MoE Top-1 Routing Margin & Tempered `Sigma^{gamma/2}` Warp Bounds -/

section T3
open ReLUCone.SigmaConeAndRouterBounds

/-! ### T3 Definitions (Definitional Unfolding Checks) -/

example (f : Nat → Int) : sumFin 0 f = 0 := rfl
example (m : Nat) (f : Nat → Int) : sumFin (m + 1) f = sumFin m f + f m := rfl

example (d : Nat) (u v : Nat → Int) : dotFin d u v = sumFin d (fun r => u r * v r) := rfl
example (d : Nat) (u : Nat → Int) : normSqFin d u = dotFin d u u := rfl

example (d : Nat) (wSq u v : Nat → Int) :
    dotWeighted d wSq u v = sumFin d (fun r => wSq r * (u r * v r)) := rfl

example (d : Nat) (wSq u : Nat → Int) :
    normSqWeighted d wSq u = dotWeighted d wSq u u := rfl

/-! ### T3 Headline Theorems -/

example (d : Nat) (u v : Nat → Int) :
    dotFin d u v * dotFin d u v ≤ normSqFin d u * normSqFin d v :=
  cauchy_schwarz_fin d u v

example
    (d : Nat) (wStar wj e : Nat → Int) (S sPlus alpha eta : Int)
    (hSPos : 0 < S) (hAlphaNonneg : 0 ≤ alpha) (hEtaNonneg : 0 ≤ eta)
    (hNormStar : normSqFin d wStar = S * S)
    (hNormJ : normSqFin d wj = S * S)
    (hCoh : dotFin d wj wStar ≤ sPlus)
    (hPerturb : normSqFin d e ≤ eta * eta) :
    alpha * (S * S - sPlus) - 2 * (eta * S) ≤
      dotFin d wStar (fun r => alpha * wStar r + e r) -
      dotFin d wj (fun r => alpha * wStar r + e r) :=
  moe_top1_margin_bound d wStar wj e S sPlus alpha eta
    hSPos hAlphaNonneg hEtaNonneg hNormStar hNormJ hCoh hPerturb

example
    (d : Nat) (wStar wj e : Nat → Int) (S sPlus alpha eta : Int)
    (hSPos : 0 < S) (hAlphaNonneg : 0 ≤ alpha) (hEtaNonneg : 0 ≤ eta)
    (hNormStar : normSqFin d wStar = S * S)
    (hNormJ : normSqFin d wj = S * S)
    (hCoh : dotFin d wj wStar ≤ sPlus)
    (hPerturb : normSqFin d e ≤ eta * eta)
    (hMarginPos : 2 * (eta * S) < alpha * (S * S - sPlus)) :
    dotFin d wj (fun r => alpha * wStar r + e r) <
      dotFin d wStar (fun r => alpha * wStar r + e r) :=
  moe_top1_exact_routing d wStar wj e S sPlus alpha eta
    hSPos hAlphaNonneg hEtaNonneg hNormStar hNormJ hCoh hPerturb hMarginPos

example
    (d : Nat) (wSq u v : Nat → Int) (wMinSq wMaxSq S D : Int)
    (hMinPos : 0 < wMinSq)
    (hMinLeMax : wMinSq ≤ wMaxSq)
    (hSPos : 0 < S)
    (hDNonneg : 0 ≤ D)
    (hNormU : normSqFin d u = S)
    (hNormV : normSqFin d v = S)
    (hSpec : ∀ r, r < d → wMinSq ≤ wSq r ∧ wSq r ≤ wMaxSq)
    (hDSq : D * D = normSqWeighted d wSq u * normSqWeighted d wSq v) :
    -((wMaxSq - wMinSq) * D * S) ≤ wMinSq * (dotWeighted d wSq u v * S - D * dotFin d u v) ∧
    wMinSq * (dotWeighted d wSq u v * S - D * dotFin d u v) ≤ (wMaxSq - wMinSq) * D * S :=
  tempered_sigma_warp_coherence_bound d wSq u v wMinSq wMaxSq S D
    hMinPos hMinLeMax hSPos hDNonneg hNormU hNormV hSpec hDSq

example
    (d : Nat) (wSq u v : Nat → Int) (w0 S D : Int)
    (hMinPos : 0 < w0) (hSPos : 0 < S) (hDNonneg : 0 ≤ D)
    (hNormU : normSqFin d u = S) (hNormV : normSqFin d v = S)
    (hConst : ∀ r, r < d → w0 ≤ wSq r ∧ wSq r ≤ w0)
    (hDSq : D * D = normSqWeighted d wSq u * normSqWeighted d wSq v) :
    dotWeighted d wSq u v * S = D * dotFin d u v :=
  tempered_sigma_warp_gamma_zero d wSq u v w0 S D
    hMinPos hSPos hDNonneg hNormU hNormV hConst hDSq

example (K : Int) :
    let u : Nat → Int := fun r => if r = 0 then 1 else 1
    let v : Nat → Int := fun r => if r = 0 then 1 else -1
    let wSq : Nat → Int := fun r => if r = 0 then K else 1
    dotFin 2 u v = 0 ∧
    normSqWeighted 2 wSq u = K + 1 ∧
    normSqWeighted 2 wSq v = K + 1 ∧
    dotWeighted 2 wSq u v = K - 1 :=
  tempered_sigma_warp_sharpness_2d K

end T3

/-! ## Section 4: Zero-Axiom Certified Finite `(a,b)`-Avoiding Code Catalog -/

section Catalog
open ReLUCone.CertifiedAvoidingCatalog

/-! ### Catalog Definitions (Definitional Unfolding Checks) -/

example (ys : List Nat) : dotNat [] ys = 0 := rfl
example (x : Nat) (xs : List Nat) (y : Nat) (ys : List Nat) :
    dotNat (x :: xs) (y :: ys) = x * y + dotNat xs ys := rfl

example : sumNat [] = 0 := rfl
example (x : Nat) (xs : List Nat) : sumNat (x :: xs) = x + sumNat xs := rfl

example (dim shift : Nat) (ws : List Nat) :
    mkShifted dim shift ws =
      { coords := ws
      , sumC := sumNat ws
      , normSq := dotNat ws ws + dim * shift * shift - 2 * shift * sumNat ws } := rfl

example (dim shift aMag aD bMag bD sMag sD : Nat) (u v : ShiftedVec) :
    pairOkNat dim shift aMag aD bMag bD sMag sD u v =
      ((let pos := dotNat u.coords v.coords + dim * shift * shift
        let neg := shift * (u.sumC + v.sumC)
        let nprod := u.normSq * v.normSq
        if neg ≤ pos then
          let d := pos - neg
          decide (d * d * sD * sD ≤ sMag * sMag * nprod)
        else
          let mag := neg - pos
          (decide (aMag * aMag * nprod ≤ mag * mag * aD * aD)) ||
          (decide (mag * mag * bD * bD ≤ bMag * bMag * nprod))) : Bool) := rfl

/-! ### Catalog Headline Theorems (6 Zero-Axiom Finite Codes Beating Symmetric LP Ceilings) -/

example :
    code_d8_n24_s1_4.length = 24 ∧
    24 > 15 ∧
    checkShiftedCode code_d8_n24_s1_4 8 850 1 1 1 2 1 4 = true :=
  cert_d8_n24_s1_4

example :
    code_d8_n240_e8roots.length = 240 ∧
    240 > 119 ∧
    checkShiftedCode code_d8_n240_e8roots 8 2 1 1 1 2 1 2 = true :=
  cert_d8_n240_e8roots

example :
    code_d12_n36_s1_5.length = 36 ∧
    36 > 22 ∧
    checkShiftedCode code_d12_n36_s1_5 12 832 1 1 1 2 1 5 = true :=
  cert_d12_n36_s1_5

example :
    code_d16_n56_s1_5.length = 56 ∧
    56 > 42 ∧
    checkShiftedCode code_d16_n56_s1_5 16 790 1 1 1 2 1 5 = true :=
  cert_d16_n56_s1_5

example :
    code_d24_n84_s1_6.length = 84 ∧
    84 > 70 ∧
    checkShiftedCode code_d24_n84_s1_6 24 738 1 1 2 5 1 6 = true :=
  cert_d24_n84_s1_6

example :
    code_d32_n112_s1_7.length = 112 ∧
    112 > 90 ∧
    checkShiftedCode code_d32_n112_s1_7 32 677 1 1 2 5 1 7 = true :=
  cert_d32_n112_s1_7

end Catalog

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Classical.choice, Quot.sound}`, `0 sorryAx`) -/

/-- info: 'ReLUCone.AsymmetricRecovery.jumprelu_asymmetric_recovery' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.jumprelu_asymmetric_recovery

/-- info: 'ReLUCone.AsymmetricRecovery.jumprelu_k1_sminus_free' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.jumprelu_k1_sminus_free

/-- info: 'ReLUCone.AsymmetricRecovery.avoiding_antipodal_recovery' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.avoiding_antipodal_recovery

/-- info: 'ReLUCone.AsymmetricRecovery.welch_bound_gram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.welch_bound_gram

/-- info: 'ReLUCone.AsymmetricRecovery.welch_sym_cardinality_ceiling' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.welch_sym_cardinality_ceiling

/-- info: 'ReLUCone.AsymmetricRecovery.cross_polytope_universal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.cross_polytope_universal

/-- info: 'ReLUCone.AsymmetricRecovery.simplex_universal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.simplex_universal

/-- info: 'ReLUCone.AsymmetricRecovery.relu_cone_dominates_welch_witnesses' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AsymmetricRecovery.relu_cone_dominates_welch_witnesses

/-- info: 'ReLUCone.AvoidingDelsarteLP.delsarte_avoiding_lp_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.delsarte_avoiding_lp_sound

/-- info: 'ReLUCone.AvoidingDelsarteLP.odd_avoiding_kernel_nonpos' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.odd_avoiding_kernel_nonpos

/-- info: 'ReLUCone.AvoidingDelsarteLP.cert_d8_s1_4_le_48' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.cert_d8_s1_4_le_48

/-- info: 'ReLUCone.AvoidingDelsarteLP.cert_d16_s1_5_le_173' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.cert_d16_s1_5_le_173

/-- info: 'ReLUCone.AvoidingDelsarteLP.cert_d22_arxiv_le_2025' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.cert_d22_arxiv_le_2025

/-- info: 'ReLUCone.AvoidingDelsarteLP.cert_d23_arxiv_le_11178' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.cert_d23_arxiv_le_11178

/-- info: 'ReLUCone.AvoidingDelsarteLP.certified_avoiding_upper_bounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.certified_avoiding_upper_bounds

/-- info: 'ReLUCone.AvoidingDelsarteLP.mub16Code64_certified' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.AvoidingDelsarteLP.mub16Code64_certified

/-- info: 'ReLUCone.SigmaConeAndRouterBounds.cauchy_schwarz_fin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.SigmaConeAndRouterBounds.cauchy_schwarz_fin

/-- info: 'ReLUCone.SigmaConeAndRouterBounds.moe_top1_margin_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.SigmaConeAndRouterBounds.moe_top1_margin_bound

/-- info: 'ReLUCone.SigmaConeAndRouterBounds.moe_top1_exact_routing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.SigmaConeAndRouterBounds.moe_top1_exact_routing

/-- info: 'ReLUCone.SigmaConeAndRouterBounds.tempered_sigma_warp_coherence_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.SigmaConeAndRouterBounds.tempered_sigma_warp_coherence_bound

/-- info: 'ReLUCone.SigmaConeAndRouterBounds.tempered_sigma_warp_gamma_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.SigmaConeAndRouterBounds.tempered_sigma_warp_gamma_zero

/-- info: 'ReLUCone.SigmaConeAndRouterBounds.tempered_sigma_warp_sharpness_2d' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.SigmaConeAndRouterBounds.tempered_sigma_warp_sharpness_2d

/-- info: 'ReLUCone.CertifiedAvoidingCatalog.cert_d8_n24_s1_4' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.CertifiedAvoidingCatalog.cert_d8_n24_s1_4

/-- info: 'ReLUCone.CertifiedAvoidingCatalog.cert_d8_n240_e8roots' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.CertifiedAvoidingCatalog.cert_d8_n240_e8roots

/-- info: 'ReLUCone.CertifiedAvoidingCatalog.cert_d12_n36_s1_5' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.CertifiedAvoidingCatalog.cert_d12_n36_s1_5

/-- info: 'ReLUCone.CertifiedAvoidingCatalog.cert_d16_n56_s1_5' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.CertifiedAvoidingCatalog.cert_d16_n56_s1_5

/-- info: 'ReLUCone.CertifiedAvoidingCatalog.cert_d24_n84_s1_6' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.CertifiedAvoidingCatalog.cert_d24_n84_s1_6

/-- info: 'ReLUCone.CertifiedAvoidingCatalog.cert_d32_n112_s1_7' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ReLUCone.CertifiedAvoidingCatalog.cert_d32_n112_s1_7

end ReLUCone.Challenge

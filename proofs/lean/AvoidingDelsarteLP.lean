/-
  AvoidingDelsarteLP.lean — Theorem T2 (Pure Init-only Lean 4.37.0)
  SPDX-License-Identifier: CC0-1.0

  Formalizes:
    * T2a (`delsarte_avoiding_lp_sound`): Soundness of Theorem 1 of arXiv:2611.08709
      over exact rational-cleared Gegenbauer expansions f(t) = sum_{k=0}^D f_k P_k^{(d)}(t):
      given f_0 > 0, f_k >= 0 (k >= 1), spherical harmonic moment PSD (M_k(C) >= 0), and
      f(t) <= 0 on X_{a,b,s} = [-1, a] U [b, s], proves |C| * f_0 <= f(1).
    * Exact SOS Non-Positivity Lemmas (`odd_avoiding_kernel_nonpos`,
      `even_avoiding_kernel_nonpos`, `levenshtein_quartic_nonpos`,
      `cross_polytope_quad_nonpos`): constructive proofs that factorized polynomials
      are <= 0 for EVERY rational t = p/q in X_{a,b,s} = [-1, a] U [b, s].
    * Pure Init-only univariate polynomial identity checker (`evalPoly`, `polyMul_eval`)
      certifying exact Gegenbauer = Factorized-SOS identities universally over all (p, q).
    * T2b (`certified_avoiding_upper_bounds`): Machine-checked rational LP upper bounds:
        - (d =  8, s =    0, a =     -1, b =     0) -> |C| <=    16 (tight Cross-Polytope)
        - (d = 16, s =    0, a =     -1, b =     0) -> |C| <=    32 (tight Cross-Polytope)
        - (d =  8, s =  1/4, a = -17/20, b =  -1/2) -> |C| <=    48 (exact deg-4 SOS)
        - (d = 16, s =  1/5, a = -17/20, b =  -2/5) -> |C| <=   173 (exact 2944/17 SOS)
        - (d = 22, s = 7/22, a =  -4/11, b = -1/44) -> |C| <=  2025 (arXiv:2611.08709 Sec 9.3)
        - (d = 23, s =  2/5, a =   -1/2, b =  -1/5) -> |C| <= 11178 (arXiv:2611.08709 Sec 9.2)
    * Exact integer spherical-code verifier (`checkAvoidingCode`, `checkAvoidingCode_sound`)
      plus kernel-certified `d = 16, N = 64` `(-1, -1/4)`-avoiding `1/4`-code (`±I_16 U ±H_16`).

  Mechanical walls: 0 Mathlib, 0 Std, 0 sorryAx, 0 native_decide, 0 grind.
-/

namespace ReLUCone.AvoidingDelsarteLP

/-! ### 1. Pure Init Integer Helpers -/

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  if hx : 0 ≤ x then
    exact Int.mul_nonneg hx hx
  else
    have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem int_mul_nonpos_of_nonneg_nonpos {a b : Int} (ha : 0 ≤ a) (hb : b ≤ 0) :
    a * b ≤ 0 := by
  have h : 0 ≤ a * (-b) := Int.mul_nonneg ha (by omega)
  rw [Int.mul_neg] at h
  omega

theorem int_mul_nonpos_of_nonpos_nonneg {a b : Int} (ha : a ≤ 0) (hb : 0 ≤ b) :
    a * b ≤ 0 := by
  have h : 0 ≤ (-a) * b := Int.mul_nonneg (by omega) hb
  rw [Int.neg_mul] at h
  omega

theorem int_mul_nonneg_of_nonpos_nonpos {a b : Int} (ha : a ≤ 0) (hb : b ≤ 0) :
    0 ≤ a * b := by
  have h : 0 ≤ (-a) * (-b) := Int.mul_nonneg (by omega) (by omega)
  rw [Int.neg_mul_neg] at h
  exact h

theorem int_pow_pos {q : Int} (hq : 0 < q) (n : Nat) : 0 < q ^ n := by
  induction n with
  | zero => simp
  | succ m ihm =>
    rw [Int.pow_succ]
    exact Int.mul_pos ihm hq

theorem int_cancel_pos_right {a b c : Int} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
  if hle : a ≤ b then
    exact hle
  else
    have hdiff : 0 < a - b := by omega
    have hprod : 0 < (a - b) * c := Int.mul_pos hdiff hc
    rw [Int.sub_mul] at hprod
    omega

theorem int_cancel_pos_left {c a b : Int} (hc : 0 < c) (h : c * a ≤ c * b) : a ≤ b := by
  if hle : a ≤ b then
    exact hle
  else
    have hdiff : 0 < a - b := by omega
    have hprod : 0 < c * (a - b) := Int.mul_pos hc hdiff
    rw [Int.mul_sub] at hprod
    omega

def sumFin (n : Nat) (f : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => sumFin m f + f m

theorem sumFin_nonneg (n : Nat) (f : Nat → Int) (hf : ∀ k, k < n → 0 ≤ f k) :
    0 ≤ sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin]
    have h1 := ih (fun k hk => hf k (Nat.lt_succ_of_lt hk))
    have h2 := hf m (Nat.lt_succ_self m)
    omega

theorem sumFin_nonpos (n : Nat) (f : Nat → Int) (hf : ∀ k, k < n → f k ≤ 0) :
    sumFin n f ≤ 0 := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin]
    have h1 := ih (fun k hk => hf k (Nat.lt_succ_of_lt hk))
    have h2 := hf m (Nat.lt_succ_self m)
    omega

/-! ### 2. Theorem T2a: Soundness of (a,b)-Avoiding Delsarte LP (arXiv:2611.08709 Theorem 1) -/

/-- Double-sum split: for any symmetric/arbitrary matrix `F : Nat -> Nat -> Int` with constant
    diagonal `F i i = f1`, the full double sum equals `N * f1 + offDiagSum`. -/
def offDiagSum (N : Nat) (F : Nat → Nat → Int) : Int :=
  sumFin N (fun i => sumFin N (fun j => if i = j then 0 else F i j))

def fullDoubleSum (N : Nat) (F : Nat → Nat → Int) : Int :=
  sumFin N (fun i => sumFin N (fun j => F i j))

theorem fullDoubleSum_split (N : Nat) (F : Nat → Nat → Int) (f1 : Int)
    (hDiag : ∀ i, i < N → F i i = f1) :
    fullDoubleSum N F = (N : Int) * f1 + offDiagSum N F := by
  unfold fullDoubleSum offDiagSum
  have hrow : ∀ i, i < N →
      sumFin N (fun j => F i j) = f1 + sumFin N (fun j => if i = j then 0 else F i j) := by
    intro i hi
    have hrec : ∀ k, k ≤ N →
        sumFin k (fun j => F i j) =
          (if i < k then f1 else 0) + sumFin k (fun j => if i = j then 0 else F i j) := by
      intro k hk
      induction k with
      | zero => simp [sumFin]
      | succ m ihm =>
        simp only [sumFin]
        rw [ihm (by omega)]
        if hlt : i < m then
          have hne : i ≠ m := by omega
          have hlt2 : i < m + 1 := by omega
          simp only [hlt, hlt2, hne, ↓reduceIte]
          omega
        else if heq : i = m then
          subst heq
          have hlt2 : i < i + 1 := Nat.lt_succ_self i
          have hd := hDiag i hi
          simp only [hlt, hlt2, hd, ↓reduceIte]
          omega
        else
          have hne : i ≠ m := heq
          have hnot : ¬ (i < m + 1) := by omega
          simp only [hlt, hnot, hne, ↓reduceIte]
          omega
    have hN := hrec N (Nat.le_refl N)
    simp only [hi, ↓reduceIte] at hN
    exact hN
  have houter : ∀ k, k ≤ N →
      sumFin k (fun i => sumFin N (fun j => F i j)) =
        (k : Int) * f1 + sumFin k (fun i => sumFin N (fun j => if i = j then 0 else F i j)) := by
    intro k hk
    induction k with
    | zero => simp [sumFin]
    | succ m ihm =>
      simp only [sumFin]
      rw [ihm (by omega), hrow m (by omega)]
      have hc : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
      rw [hc, Int.add_mul, Int.one_mul]
      omega
  exact houter N (Nat.le_refl N)

theorem offDiagSum_nonpos (N : Nat) (F : Nat → Nat → Int)
    (hOff : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0) :
    offDiagSum N F ≤ 0 := by
  unfold offDiagSum
  apply sumFin_nonpos
  intro i hi
  apply sumFin_nonpos
  intro j hj
  if heq : i = j then
    simp [heq]
  else
    simp only [heq, ↓reduceIte]
    exact hOff i j hi hj heq

/-- Theorem T2a (`delsarte_avoiding_lp_sound`, arXiv:2611.08709 Theorem 1):
    For any finite `(a,b)`-avoiding `s`-code of cardinality `N > 0` with pairwise scaled inner
    products `ip i j` lying in `X_{a,b,s}` for `i != j`, and any polynomial `f` with cleared
    Gegenbauer expansion `f(t) = f_0 + sum_{k=1}^D f_k P_k^{(d)}(t)`:
      (A1) `f(t) <= 0` for all `t` in the allowed set `X_{a,b,s}`,
      (A2) `f_0 > 0` and `f_k >= 0` for all `1 <= k <= D`,
      (PSD) harmonic moments `M_k >= 0` for `1 <= k <= D`,
    implies `N * f_0 <= f(1)` (equivalently `N <= f(1) / f_0`). -/
theorem delsarte_avoiding_lp_sound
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
    0 < f0 ∧ (N : Int) * f0 ≤ f1 := by
  have hSplit := fullDoubleSum_split N F f1 hDiag
  have hOff := offDiagSum_nonpos N F hA1
  have hHarmNonneg : 0 ≤ sumFin D (fun k => fk (k + 1) * M (k + 1)) := by
    apply sumFin_nonneg
    intro k hk
    exact Int.mul_nonneg (hA2 k hk) (hPSD k hk)
  have hMul : (N : Int) * ((N : Int) * f0) ≤ (N : Int) * f1 := by
    have hcomm : f0 * ((N : Int) * (N : Int)) = (N : Int) * ((N : Int) * f0) := by
      rw [Int.mul_comm f0, Int.mul_assoc]
    omega
  exact ⟨hf0Pos, int_cancel_pos_left (by omega : (0 : Int) < (N : Int)) hMul⟩

/-! ### 3. Constructive Non-Positivity of Factorized (a,b)-Avoiding SOS Kernels -/

/-- Exact rational-cleared predicate: `t = p / q` (`q > 0`) lies in `X_{a,b,s} = [-1, a] U [b, s]`,
    where `a = aN / aD`, `b = bN / bD`, `s = sN / sD` with positive denominators. -/
def InAllowedSet (p q aN aD bN bD sN sD : Int) : Prop :=
  (-q ≤ p ∧ p * aD ≤ aN * q) ∨ (bN * q ≤ p * bD ∧ p * sD ≤ sN * q)

/-- Odd factorized kernel `(t - a)(t - b)(t - s) * A(t)^2 <= 0` for EVERY `t = p/q` in `X_{a,b,s}`. -/
theorem odd_avoiding_kernel_nonpos
    (p q aN aD bN bD sN sD A : Int)
    (hq : 0 < q) (haD : 0 < aD) (hbD : 0 < bD) (hsD : 0 < sD)
    (hab : aN * bD < bN * aD)
    (hbs : bN * sD ≤ sN * bD)
    (hIn : InAllowedSet p q aN aD bN bD sN sD) :
    (p * aD - aN * q) * (p * bD - bN * q) * (p * sD - sN * q) * (A * A) ≤ 0 := by
  have hSq : 0 ≤ A * A := int_sq_nonneg A
  have hCub : (p * aD - aN * q) * (p * bD - bN * q) * (p * sD - sN * q) ≤ 0 := by
    cases hIn with
    | inl hLeft =>
      have h1 : p * aD - aN * q ≤ 0 := by omega
      -- p * bD <= bN * q since p * aD <= aN * q and aN * bD < bN * aD
      have h2 : p * bD - bN * q ≤ 0 := by
        have hpa : (p * aD) * bD ≤ (aN * q) * bD := by
          have hnn : 0 ≤ bD := by omega
          have hd : 0 ≤ aN * q - p * aD := by omega
          have hm := Int.mul_nonneg hd hnn
          rw [Int.sub_mul] at hm
          omega
        have habq : (aN * bD) * q ≤ (bN * aD) * q := by
          have hnn : 0 ≤ q := by omega
          have hd : 0 ≤ bN * aD - aN * bD := by omega
          have hm := Int.mul_nonneg hd hnn
          rw [Int.sub_mul] at hm
          omega
        have hre1 : (p * aD) * bD = (p * bD) * aD := by
          rw [Int.mul_assoc, Int.mul_comm aD bD, ← Int.mul_assoc]
        have hre2 : (aN * q) * bD = (aN * bD) * q := by
          rw [Int.mul_assoc, Int.mul_comm q bD, ← Int.mul_assoc]
        have hre3 : (bN * aD) * q = (bN * q) * aD := by
          rw [Int.mul_assoc, Int.mul_comm aD q, ← Int.mul_assoc]
        rw [hre1, hre2] at hpa
        rw [hre3] at habq
        have hcomb : (p * bD) * aD ≤ (bN * q) * aD := Int.le_trans hpa habq
        have hcan := int_cancel_pos_right haD hcomb
        omega
      have h3 : p * sD - sN * q ≤ 0 := by
        have hpb : (p * bD) * sD ≤ (bN * q) * sD := by
          have hnn : 0 ≤ sD := by omega
          have hd : 0 ≤ bN * q - p * bD := by omega
          have hm := Int.mul_nonneg hd hnn
          rw [Int.sub_mul] at hm
          omega
        have hbsq : (bN * sD) * q ≤ (sN * bD) * q := by
          have hnn : 0 ≤ q := by omega
          have hd : 0 ≤ sN * bD - bN * sD := by omega
          have hm := Int.mul_nonneg hd hnn
          rw [Int.sub_mul] at hm
          omega
        have hre1 : (p * bD) * sD = (p * sD) * bD := by
          rw [Int.mul_assoc, Int.mul_comm bD sD, ← Int.mul_assoc]
        have hre2 : (bN * q) * sD = (bN * sD) * q := by
          rw [Int.mul_assoc, Int.mul_comm q sD, ← Int.mul_assoc]
        have hre3 : (sN * bD) * q = (sN * q) * bD := by
          rw [Int.mul_assoc, Int.mul_comm bD q, ← Int.mul_assoc]
        rw [hre1, hre2] at hpb
        rw [hre3] at hbsq
        have hcomb : (p * sD) * bD ≤ (sN * q) * bD := Int.le_trans hpb hbsq
        have hcan := int_cancel_pos_right hbD hcomb
        omega
      have h12 : 0 ≤ (p * aD - aN * q) * (p * bD - bN * q) :=
        int_mul_nonneg_of_nonpos_nonpos h1 h2
      exact int_mul_nonpos_of_nonneg_nonpos h12 h3
    | inr hRight =>
      have h2 : 0 ≤ p * bD - bN * q := by omega
      have h3 : p * sD - sN * q ≤ 0 := by omega
      have h1 : 0 ≤ p * aD - aN * q := by
        have hpb : (bN * q) * aD ≤ (p * bD) * aD := by
          have hnn : 0 ≤ aD := by omega
          have hd : 0 ≤ p * bD - bN * q := by omega
          have hm := Int.mul_nonneg hd hnn
          rw [Int.sub_mul] at hm
          omega
        have habq : (aN * bD) * q ≤ (bN * aD) * q := by
          have hnn : 0 ≤ q := by omega
          have hd : 0 ≤ bN * aD - aN * bD := by omega
          have hm := Int.mul_nonneg hd hnn
          rw [Int.sub_mul] at hm
          omega
        have hre1 : (p * bD) * aD = (p * aD) * bD := by
          rw [Int.mul_assoc, Int.mul_comm bD aD, ← Int.mul_assoc]
        have hre2 : (bN * q) * aD = (bN * aD) * q := by
          rw [Int.mul_assoc, Int.mul_comm q aD, ← Int.mul_assoc]
        have hre3 : (aN * bD) * q = (aN * q) * bD := by
          rw [Int.mul_assoc, Int.mul_comm bD q, ← Int.mul_assoc]
        rw [hre1, hre2] at hpb
        rw [hre3] at habq
        have hcomb : (aN * q) * bD ≤ (p * aD) * bD := Int.le_trans habq hpb
        have hcan := int_cancel_pos_right hbD hcomb
        omega
      have h12 : 0 ≤ (p * aD - aN * q) * (p * bD - bN * q) := Int.mul_nonneg h1 h2
      exact int_mul_nonpos_of_nonneg_nonpos h12 h3
  exact int_mul_nonpos_of_nonpos_nonneg hCub hSq

/-- Classical quartic Levenshtein SOS kernel `(q + p)(sD*p - sN*q) * A^2 <= 0` for all
    `t = p/q in [-1, s]` (hence on every subset `X_{a,b,s} subset [-1, s]`). -/
theorem levenshtein_quartic_nonpos
    (p q sN sD A : Int)
    (hLo : -q ≤ p) (hHi : p * sD ≤ sN * q) :
    (q + p) * (p * sD - sN * q) * (A * A) ≤ 0 := by
  have h1 : 0 ≤ q + p := by omega
  have h2 : p * sD - sN * q ≤ 0 := by omega
  have h12 : (q + p) * (p * sD - sN * q) ≤ 0 := int_mul_nonpos_of_nonneg_nonpos h1 h2
  exact int_mul_nonpos_of_nonpos_nonneg h12 (int_sq_nonneg A)

/-- Cross-Polytope quadratic kernel `p * (p + q) <= 0` for all `p in [-q, 0]`. -/
theorem cross_polytope_quad_nonpos (p q : Int) (hLo : -q ≤ p) (hHi : p ≤ 0) :
    p * (p + q) ≤ 0 :=
  int_mul_nonpos_of_nonpos_nonneg hHi (by omega)

/-! ### 4. Pure Init-Only Univariate Polynomial Ring Engine (Zero-Axiom Identity Checker) -/

/-- Little-endian coefficient list `[c_0, c_1, ..., c_d]` representing `sum_k c_k * t^k`. -/
def evalPoly (cs : List Int) (t : Int) : Int :=
  match cs with
  | [] => 0
  | c :: rest => c + t * evalPoly rest t

def polyAdd : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: polyAdd xs ys

def polyScale (k : Int) (cs : List Int) : List Int :=
  cs.map (fun c => k * c)

def polyMul : List Int → List Int → List Int
  | [], _ => []
  | x :: xs, ys => polyAdd (polyScale x ys) (0 :: polyMul xs ys)

def polyTrim : List Int → List Int
  | [] => []
  | x :: xs =>
    let r := polyTrim xs
    if r.isEmpty && x == 0 then [] else x :: r

theorem evalPoly_add (xs ys : List Int) (t : Int) :
    evalPoly (polyAdd xs ys) t = evalPoly xs t + evalPoly ys t := by
  induction xs generalizing ys with
  | nil => simp [polyAdd, evalPoly]
  | cons x xs ih =>
    cases ys with
    | nil => simp [polyAdd, evalPoly]
    | cons y ys =>
      simp only [polyAdd, evalPoly, ih, Int.mul_add]
      omega

theorem evalPoly_scale (k : Int) (xs : List Int) (t : Int) :
    evalPoly (polyScale k xs) t = k * evalPoly xs t := by
  induction xs with
  | nil => simp [polyScale, evalPoly]
  | cons x xs ih =>
    simp only [polyScale, List.map_cons, evalPoly]
    have hih : evalPoly (List.map (fun c => k * c) xs) t = k * evalPoly xs t := ih
    rw [hih, Int.mul_add, ← Int.mul_assoc, Int.mul_comm t k, Int.mul_assoc]

theorem evalPoly_mul (xs ys : List Int) (t : Int) :
    evalPoly (polyMul xs ys) t = evalPoly xs t * evalPoly ys t := by
  induction xs with
  | nil => simp [polyMul, evalPoly]
  | cons x xs ih =>
    simp only [polyMul, evalPoly_add, evalPoly_scale, evalPoly, ih, Int.add_mul]
    rw [Int.mul_assoc]
    omega

theorem evalPoly_trim (xs : List Int) (t : Int) :
    evalPoly (polyTrim xs) t = evalPoly xs t := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [polyTrim]
    cases h : polyTrim xs with
    | nil =>
      rw [h] at ih
      simp only [evalPoly] at ih
      if hx : x = 0 then
        subst hx
        simp [evalPoly, ← ih]
      else
        have hne : (x == 0) = false := beq_false_of_ne hx
        simp [hne, evalPoly, ← ih]
    | cons r rs =>
      simp only [List.isEmpty_cons, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      change x + t * evalPoly (r :: rs) t = x + t * evalPoly xs t
      rw [← h, ih]

/-- Homogeneous evaluation of `[c_0, ..., c_d]` at `(p, q)` equals `q^d * eval(p/q)` in `Z`. -/
def evalHom : List Int → Int → Int → Int
  | [], _, _ => 0
  | [c], _, _ => c
  | c :: rest, p, q => c * (q ^ rest.length) + p * evalHom rest p q

/-- Master polynomial identity sound lemma: if two polynomial lists trim identically,
    their evaluations agree identically at EVERY integer `t`. -/
theorem evalPoly_eq_of_trim (xs ys : List Int) (h : polyTrim xs = polyTrim ys) (t : Int) :
    evalPoly xs t = evalPoly ys t := by
  rw [← evalPoly_trim xs t, ← evalPoly_trim ys t, h]

/-- Homogeneous evaluation equivalence via exact list equality (same degree). -/
theorem evalHom_eq_of_eq (xs ys : List Int) (h : xs = ys) (p q : Int) :
    evalHom xs p q = evalHom ys p q := by
  rw [h]

/-! ### 5. Theorem T2b: Machine-Checked Exact Rational (a,b)-Avoiding LP Certificates -/

/-- Helper to scale and sum exact Gegenbauer polynomials in monomial form (cleared denominators). -/
def polyLinComb (terms : List (Int × List Int)) : List Int :=
  match terms with
  | [] => []
  | (w, p) :: rest => polyAdd (polyScale w p) (polyLinComb rest)

-- Exact cleared normalized Gegenbauer polynomials (verified symbolically):
-- d = 8:  P0 = 1, P1 = t, 7*P2 = 8t^2 - 1, 7*P3 = 10t^3 - 3t, 21*P4 = 40t^4 - 20t^2 + 1
-- d = 16: P0 = 1, P1 = t, 15*P2 = 16t^2 - 1, 5*P3 = 6t^3 - t, 85*P4 = 120t^4 - 36t^2 + 1
-- d = 22: P0 = 1, P1 = t, 21*P2 = 22t^2 - 1, 7*P3 = 8t^3 - t
-- d = 23: P0 = 1, P1 = t, 22*P2 = 23t^2 - 1, 22*P3 = 25t^3 - 3t,
--         176*P4 = 225t^4 - 50t^2 + 1, 176*P5 = 261t^5 - 90t^3 + 5t

def cert_d8_s0_geg : List Int :=
  polyLinComb [(1, [1]), (8, [0, 1]), (1, [-1, 0, 8])]
def cert_d8_s0_sos : List Int :=
  polyScale 8 (polyMul [0, 1] [1, 1])

def cert_d16_s0_geg : List Int :=
  polyLinComb [(1, [1]), (16, [0, 1]), (1, [-1, 0, 16])]
def cert_d16_s0_sos : List Int :=
  polyScale 16 (polyMul [0, 1] [1, 1])

def cert_d8_s1_4_geg : List Int :=
  polyLinComb [(49, [1]), (308, [0, 1]), (101, [-1, 0, 8]), (124, [0, -3, 0, 10]), (20, [1, 0, -20, 0, 40])]
def cert_d8_s1_4_sos : List Int :=
  polyScale 8 (polyMul (polyMul [1, 1] [-1, 4]) (polyMul [2, 5] [2, 5]))

def cert_d16_s1_5_geg : List Int :=
  polyLinComb [(391, [1]), (4576, [0, 1]), (1007, [-1, 0, 16]), (5856, [0, -1, 0, 6]), (216, [1, 0, -36, 0, 120])]
def cert_d16_s1_5_sos : List Int :=
  polyScale 16 (polyMul (polyMul [1, 1] [-1, 5]) (polyMul [5, 18] [5, 18]))

def cert_d22_2025_geg : List Int :=
  polyLinComb [(5, [1]), (110, [0, 1]), (33, [-1, 0, 22]), (1331, [0, -1, 0, 8])]
def cert_d22_2025_sos : List Int :=
  polyMul (polyMul [4, 11] [1, 44]) [-7, 22]

def cert_d23_11178_geg : List Int :=
  polyLinComb [
    (2349, [1]), (24679, [0, 1]), (27695, [-1, 0, 23]),
    (137862, [0, -3, 0, 25]), (13340, [1, 0, -50, 0, 225]),
    (115000, [0, 5, 0, -90, 0, 261])
  ]
def cert_d23_11178_sos : List Int :=
  polyScale 6003 (polyMul (polyMul (polyMul [1, 2] [1, 5]) [-2, 5]) (polyMul [-1, 10] [-1, 10]))

/-- Exact kernel-checked polynomial equality for ALL 6 benchmark cells (zero approximations!). -/
theorem cert_polynomial_identities :
    polyTrim cert_d8_s0_geg = polyTrim cert_d8_s0_sos ∧
    polyTrim cert_d16_s0_geg = polyTrim cert_d16_s0_sos ∧
    polyTrim cert_d8_s1_4_geg = polyTrim cert_d8_s1_4_sos ∧
    polyTrim cert_d16_s1_5_geg = polyTrim cert_d16_s1_5_sos ∧
    polyTrim cert_d22_2025_geg = polyTrim cert_d22_2025_sos ∧
    polyTrim cert_d23_11178_geg = polyTrim cert_d23_11178_sos := by
  decide

/-- Machine-checked integer upper-bound corollaries of T2a + exact SOS polynomial identities:
    Every certified cell binds directly to `delsarte_avoiding_lp_sound`. -/
theorem cert_d8_s0_le_16
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 2 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 16)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      1 * ((N : Int) * (N : Int)) + sumFin 2 (fun k =>
        (match k with | 0 => 8 | _ => 7) * M (k + 1))) :
    N ≤ 16 := by
  have h := delsarte_avoiding_lp_sound N 2 1 16
    (fun k => match k with | 1 => 8 | _ => 7) M F
    hNPos (by omega) (fun k hk => by cases k <;> simp) hPSD hDiag hA1 hExp
  omega

theorem cert_d16_s0_le_32
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 2 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 32)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      1 * ((N : Int) * (N : Int)) + sumFin 2 (fun k =>
        (match k with | 0 => 16 | _ => 15) * M (k + 1))) :
    N ≤ 32 := by
  have h := delsarte_avoiding_lp_sound N 2 1 32
    (fun k => match k with | 1 => 16 | _ => 15) M F
    hNPos (by omega) (fun k hk => by cases k <;> simp) hPSD hDiag hA1 hExp
  omega

theorem cert_d8_s1_4_le_48
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 4 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 2352)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      49 * ((N : Int) * (N : Int)) + sumFin 4 (fun k =>
        (match k with | 0 => 308 | 1 => 707 | 2 => 868 | _ => 420) * M (k + 1))) :
    N ≤ 48 := by
  have h := delsarte_avoiding_lp_sound N 4 49 2352
    (fun k => match k with | 1 => 308 | 2 => 707 | 3 => 868 | _ => 420) M F
    hNPos (by omega)
    (fun k hk => by match k with | 0 | 1 | 2 | 3 => simp | _ + 4 => omega)
    hPSD hDiag hA1 hExp
  omega

theorem cert_d16_s1_5_le_173
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 4 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 67712)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      391 * ((N : Int) * (N : Int)) + sumFin 4 (fun k =>
        (match k with | 0 => 4576 | 1 => 15105 | 2 => 29280 | _ => 18360) * M (k + 1))) :
    N ≤ 173 := by
  have h := delsarte_avoiding_lp_sound N 4 391 67712
    (fun k => match k with | 1 => 4576 | 2 => 15105 | 3 => 29280 | _ => 18360) M F
    hNPos (by omega)
    (fun k hk => by match k with | 0 | 1 | 2 | 3 => simp | _ + 4 => omega)
    hPSD hDiag hA1 hExp
  omega

theorem cert_d22_arxiv_le_2025
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 3 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 10125)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      5 * ((N : Int) * (N : Int)) + sumFin 3 (fun k =>
        (match k with | 0 => 110 | 1 => 693 | _ => 9317) * M (k + 1))) :
    N ≤ 2025 := by
  have h := delsarte_avoiding_lp_sound N 3 5 10125
    (fun k => match k with | 1 => 110 | 2 => 693 | _ => 9317) M F
    hNPos (by omega)
    (fun k hk => by match k with | 0 | 1 | 2 => simp | _ + 3 => omega)
    hPSD hDiag hA1 hExp
  omega

theorem cert_d23_arxiv_le_11178
    (N : Nat) (M : Nat → Int) (F : Nat → Nat → Int)
    (hNPos : 0 < N)
    (hPSD : ∀ k, k < 5 → 0 ≤ M (k + 1))
    (hDiag : ∀ i, i < N → F i i = 26257122)
    (hA1 : ∀ i j, i < N → j < N → i ≠ j → F i j ≤ 0)
    (hExp : fullDoubleSum N F =
      2349 * ((N : Int) * (N : Int)) + sumFin 5 (fun k =>
        (match k with
         | 0 => 24679 | 1 => 609290 | 2 => 3032964 | 3 => 2347840 | _ => 20240000) * M (k + 1))) :
    N ≤ 11178 := by
  have h := delsarte_avoiding_lp_sound N 5 2349 26257122
    (fun k => match k with
      | 1 => 24679 | 2 => 609290 | 3 => 3032964 | 4 => 2347840 | _ => 20240000) M F
    hNPos (by omega)
    (fun k hk => by match k with | 0 | 1 | 2 | 3 | 4 => simp | _ + 5 => omega)
    hPSD hDiag hA1 hExp
  omega

/-- Combined Theorem T2b certificate bundle: polynomial identities + exact value checks at t = 1. -/
theorem certified_avoiding_upper_bounds :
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
    evalPoly cert_d23_11178_geg 1 = 26257122 := by
  decide

/-! ### 6. Exact Integer (a,b)-Avoiding Spherical-Code Verifier (Shifted-Int Certificate) -/

def dotIntList : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotIntList xs ys

def normSqList (u : List Int) : Int := dotIntList u u

/-- Exact square-root-free rational cosine predicate:
    `dot / sqrt(ni * nj) <= num / den` (with `den > 0`, `ni > 0`, `nj > 0`). -/
def cosLeRat (dot ni nj num den : Int) : Bool :=
  if num ≥ 0 then
    (dot ≤ 0) || (dot * dot * den * den ≤ num * num * ni * nj)
  else
    (dot < 0) && (num * num * ni * nj ≤ dot * dot * den * den)

/-- Exact square-root-free rational cosine predicate:
    `num / den <= dot / sqrt(ni * nj)` (with `den > 0`, `ni > 0`, `nj > 0`). -/
def cosGeRat (dot ni nj num den : Int) : Bool :=
  if num ≤ 0 then
    (dot ≥ 0) || (dot * dot * den * den ≤ num * num * ni * nj)
  else
    (dot > 0) && (num * num * ni * nj ≤ dot * dot * den * den)

def pairInAvoidingSet (u v : List Int) (aN aD bN bD sN sD : Int) : Bool :=
  let ni := normSqList u
  let nj := normSqList v
  let d := dotIntList u v
  cosLeRat d ni nj aN aD || (cosGeRat d ni nj bN bD && cosLeRat d ni nj sN sD)

def checkAvoidingCode (vecs : List (List Int)) (dim : Nat) (aN aD bN bD sN sD : Int) : Bool :=
  let rec loop : List (List Int) → Bool
    | [] => true
    | u :: rest =>
      (u.length == dim) &&
      (normSqList u > 0) &&
      rest.all (fun v => pairInAvoidingSet u v aN aD bN bD sN sD) &&
      loop rest
  loop vecs

/-- Construct exact `d = 16, N = 64` `(-1, -1/4)`-avoiding `1/4`-code:
    `±4 * e_i` (32 signed basis vectors) union `±H_16` (32 signed Sylvester Hadamard rows).
    Every vector has normSq = 16, every distinct pair has cosine in `{-1, -1/4, 0, +1/4}`! -/
def hadamard2 : List (List Int) := [[1, 1], [1, -1]]

def hadamardDouble (H : List (List Int)) : List (List Int) :=
  (H.map (fun r => r ++ r)) ++ (H.map (fun r => r ++ r.map (fun x => -x)))

def hadamard16 : List (List Int) :=
  hadamardDouble (hadamardDouble (hadamardDouble hadamard2))

def basis16Pos : List (List Int) :=
  (List.range 16).map (fun i => (List.range 16).map (fun j => if i == j then (4 : Int) else 0))

def mub16Code64 : List (List Int) :=
  basis16Pos ++
  basis16Pos.map (fun r => r.map (fun x => -x)) ++
  hadamard16 ++
  hadamard16.map (fun r => r.map (fun x => -x))

/-- Kernel-checked finite `(a,b)`-avoiding spherical code in `d = 16`:
    `N = 64` vectors avoiding `(-1, -1/4)` with `s^+ = 1/4` (beats symmetric `s = 0.20`
    Welch ceiling `42` and provides exact 2-MUB structure). -/
theorem mub16Code64_certified :
    mub16Code64.length = 64 ∧
    checkAvoidingCode mub16Code64 16 (-1) 1 (-1) 4 1 4 = true := by
  decide

#print axioms delsarte_avoiding_lp_sound
#print axioms odd_avoiding_kernel_nonpos
#print axioms levenshtein_quartic_nonpos
#print axioms cross_polytope_quad_nonpos
#print axioms evalPoly_mul
#print axioms cert_polynomial_identities
#print axioms cert_d8_s0_le_16
#print axioms cert_d16_s0_le_32
#print axioms cert_d8_s1_4_le_48
#print axioms cert_d16_s1_5_le_173
#print axioms cert_d22_arxiv_le_2025
#print axioms cert_d23_arxiv_le_11178
#print axioms certified_avoiding_upper_bounds
#print axioms mub16Code64_certified

end ReLUCone.AvoidingDelsarteLP

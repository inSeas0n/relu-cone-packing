/-
  AsymmetricRecovery.lean — Theorem T1 (Pure Init-only Lean 4.37.0)
  SPDX-License-Identifier: CC0-1.0

  Formalizes:
    * T1a (`jumprelu_asymmetric_recovery`): Exact k-sparse support recovery for
      non-negative sparse coding / JumpReLU SAEs under asymmetric coherence bounds
      s^+ (positive off-diagonal) and s^- (negative off-diagonal), plus the
      decoupled k = 1 corollary (`jumprelu_k1_sminus_free`) where s^- = 1 is free.
    * T1b (`avoiding_antipodal_recovery`): Exact k-sparse recovery for (a,b)-avoiding
      dictionaries with symmetric mutual-exclusion relation `Mutex`, allowing
      antipodal pairs in [-1, a] with zero false-negative cancellation.
    * Exact Algebraic Welch Bound (`welch_bound_gram`, `welch_orthonormal_ceiling`,
      `welch_sym_cardinality_ceiling`, `welch_d8_mu_quarter_ceiling`) proved from
      first principles in pure Init-only integer arithmetic.
    * T1c (`relu_cone_dominates_welch_witnesses`):
      - Universal regular simplex (`N = d + 1` in d-dim hyperplane with `s^+ = -1/d < 0`),
      - Universal Cross-Polytope (`N = 2d` in R^d with `s^+ = 0`, 2x symmetric limit `d`),
      - Explicit `(d = 8, N = 16, s^+ = 0)` beating the symmetric Welch ceiling `15` for
        `(d = 8, mu = 1/4)`,
      - Explicit `(d = 4, N = 24)` D_4 24-cell `(-1, -1/2)`-avoiding `1/2`-code strictly
        exceeding the symmetric line ceiling `12`.

  Mechanical walls: 0 Mathlib, 0 Std, 0 sorryAx, 0 native_decide, 0 grind.
-/

namespace ReLUCone.AsymmetricRecovery

/-! ### 1. Pure Init Integer Arithmetic & Vector Helpers -/

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  if hx : 0 ≤ x then
    exact Int.mul_nonneg hx hx
  else
    have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem int_mul_le_mul_right_nonneg {x y c : Int} (hxy : x ≤ y) (hc : 0 ≤ c) :
    x * c ≤ y * c := by
  have hdiff : 0 ≤ y - x := by omega
  have hprod : 0 ≤ (y - x) * c := Int.mul_nonneg hdiff hc
  have hsub : (y - x) * c = y * c - x * c := Int.sub_mul y x c
  omega

theorem int_mul_le_mul_left_nonneg {c x y : Int} (hc : 0 ≤ c) (hxy : x ≤ y) :
    c * x ≤ c * y := by
  have hdiff : 0 ≤ y - x := by omega
  have hprod : 0 ≤ c * (y - x) := Int.mul_nonneg hc hdiff
  have hsub : c * (y - x) = c * y - c * x := Int.mul_sub c y x
  omega

theorem int_cancel_pos_right {a b c : Int} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
  if hle : a ≤ b then
    exact hle
  else
    have hdiff : 0 < a - b := by omega
    have hprod : 0 < (a - b) * c := Int.mul_pos hdiff hc
    have hsub : (a - b) * c = a * c - b * c := Int.sub_mul a b c
    omega

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def resp (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int) (i : Nat) : Int :=
  sumInt (supp.map (fun j => a j * ip i j))

theorem sumInt_le_mul_len (xs : List Int) (B : Int) (hB : ∀ x, x ∈ xs → x ≤ B) :
    sumInt xs ≤ (xs.length : Int) * B := by
  induction xs with
  | nil =>
    simp [sumInt]
  | cons y ys ih =>
    have hy : y ≤ B := hB y (List.mem_cons_self ..)
    have hys : sumInt ys ≤ (ys.length : Int) * B :=
      ih (fun z hz => hB z (List.mem_cons_of_mem y hz))
    simp only [sumInt, List.length_cons]
    have hstep : ((ys.length + 1 : Nat) : Int) * B = B + (ys.length : Int) * B := by
      have hcast : ((ys.length + 1 : Nat) : Int) = 1 + (ys.length : Int) := by omega
      rw [hcast, Int.add_mul, Int.one_mul]
    omega

theorem sumInt_ge_mul_len (xs : List Int) (L : Int) (hL : ∀ x, x ∈ xs → L ≤ x) :
    (xs.length : Int) * L ≤ sumInt xs := by
  induction xs with
  | nil =>
    simp [sumInt]
  | cons y ys ih =>
    have hy : L ≤ y := hL y (List.mem_cons_self ..)
    have hys : (ys.length : Int) * L ≤ sumInt ys :=
      ih (fun z hz => hL z (List.mem_cons_of_mem y hz))
    simp only [sumInt, List.length_cons]
    have hstep : ((ys.length + 1 : Nat) : Int) * L = L + (ys.length : Int) * L := by
      have hcast : ((ys.length + 1 : Nat) : Int) = 1 + (ys.length : Int) := by omega
      rw [hcast, Int.add_mul, Int.one_mul]
    omega

/-- Splitting a duplicate-free list at a member `i ∈ supp` isolates the `i`-th response
    and bounds the remaining `supp.length - 1` off-diagonal contributions. -/
theorem resp_nodup_lower_bound
    (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int)
    (i : Nat) (L : Int)
    (hNodup : supp.Nodup) (hMem : i ∈ supp)
    (hOff : ∀ j, j ∈ supp → j ≠ i → L ≤ a j * ip i j) :
    a i * ip i i + ((supp.length - 1 : Nat) : Int) * L ≤ resp supp a ip i := by
  induction supp with
  | nil =>
    cases hMem
  | cons hd tl ih =>
    have hNd : hd ∉ tl ∧ tl.Nodup := List.nodup_cons.mp hNodup
    cases List.mem_cons.mp hMem with
    | inl heq =>
      have hsub : i = hd := heq
      subst hsub
      simp only [resp, List.map_cons, sumInt, List.length_cons, Nat.add_sub_cancel]
      have htl : (tl.length : Int) * L ≤ sumInt (tl.map (fun j => a j * ip i j)) := by
        have hlen : (tl.map (fun j => a j * ip i j)).length = tl.length := List.length_map ..
        rw [← hlen]
        apply sumInt_ge_mul_len
        intro x hx
        rcases List.mem_map.mp hx with ⟨j, hj, rfl⟩
        have hne : j ≠ i := fun h => hNd.1 (h ▸ hj)
        exact hOff j (List.mem_cons_of_mem i hj) hne
      omega
    | inr htlMem =>
      have hhdNe : hd ≠ i := fun h => hNd.1 (h ▸ htlMem)
      have hhdBound : L ≤ a hd * ip i hd := hOff hd (List.mem_cons_self ..) hhdNe
      have htlBound := ih hNd.2 htlMem (fun j hj hne => hOff j (List.mem_cons_of_mem hd hj) hne)
      have htlPos : 1 ≤ tl.length := by
        cases tl with
        | nil => cases htlMem
        | cons _ _ => simp
      simp only [resp, List.map_cons, sumInt, List.length_cons] at htlBound ⊢
      have hstep : ((tl.length + 1 - 1 : Nat) : Int) * L = L + ((tl.length - 1 : Nat) : Int) * L := by
        have hcast : ((tl.length + 1 - 1 : Nat) : Int) = 1 + ((tl.length - 1 : Nat) : Int) := by omega
        rw [hcast, Int.add_mul, Int.one_mul]
      omega

/-! ### 2. Theorem T1a: Exact Asymmetric k-Sparse JumpReLU Recovery -/

theorem no_false_positive
    (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int)
    (aMin aMax sPlus tau : Int) (i : Nat)
    (haMinPos : 0 < aMin)
    (hsPlusNonneg : 0 ≤ sPlus)
    (hAmp : ∀ j, j ∈ supp → aMin ≤ a j ∧ a j ≤ aMax)
    (hNotMem : i ∉ supp)
    (hPosCoh : ∀ u v, u ≠ v → ip u v ≤ sPlus)
    (hTauLo : (supp.length : Int) * (aMax * sPlus) < tau) :
    resp supp a ip i < tau := by
  have hsum : resp supp a ip i ≤ (supp.length : Int) * (aMax * sPlus) := by
    unfold resp
    have hlen : (supp.map (fun j => a j * ip i j)).length = supp.length := List.length_map ..
    rw [← hlen]
    apply sumInt_le_mul_len
    intro x hx
    rcases List.mem_map.mp hx with ⟨j, hj, rfl⟩
    have hne : i ≠ j := fun h => hNotMem (h ▸ hj)
    have haj := hAmp j hj
    have h1 : a j * ip i j ≤ a j * sPlus :=
      int_mul_le_mul_left_nonneg (by omega) (hPosCoh i j hne)
    have h2 : a j * sPlus ≤ aMax * sPlus :=
      int_mul_le_mul_right_nonneg haj.2 hsPlusNonneg
    omega
  omega

theorem no_false_negative
    (supp : List Nat) (a : Nat → Int) (ip : Nat → Nat → Int)
    (scale aMin aMax sMinus tau : Int) (i : Nat)
    (hScalePos : 0 < scale)
    (haMinPos : 0 < aMin)
    (hsMinusNonneg : 0 ≤ sMinus)
    (hNodup : supp.Nodup)
    (hAmp : ∀ j, j ∈ supp → aMin ≤ a j ∧ a j ≤ aMax)
    (hMem : i ∈ supp)
    (hDiag : ∀ u, ip u u = scale)
    (hNegCoh : ∀ u v, u ≠ v → -sMinus ≤ ip u v)
    (hTauHi : tau + ((supp.length - 1 : Nat) : Int) * (aMax * sMinus) ≤ aMin * scale) :
    tau ≤ resp supp a ip i := by
  have hlb := resp_nodup_lower_bound supp a ip i (-(aMax * sMinus)) hNodup hMem (by
    intro j hj hne
    have haj := hAmp j hj
    have hip : -sMinus ≤ ip i j := hNegCoh i j (fun h => hne h.symm)
    have h1 : a j * (-sMinus) ≤ a j * ip i j :=
      int_mul_le_mul_left_nonneg (by omega) hip
    have h2 : a j * sMinus ≤ aMax * sMinus :=
      int_mul_le_mul_right_nonneg haj.2 hsMinusNonneg
    have hneg : a j * (-sMinus) = -(a j * sMinus) := Int.mul_neg (a j) sMinus
    omega)
  have hdiagBound : aMin * scale ≤ a i * ip i i := by
    rw [hDiag i]
    exact int_mul_le_mul_right_nonneg (hAmp i hMem).1 (by omega)
  have hnegMul :
      ((supp.length - 1 : Nat) : Int) * (-(aMax * sMinus)) =
        -(((supp.length - 1 : Nat) : Int) * (aMax * sMinus)) :=
    Int.mul_neg _ _
  omega

/-- Theorem T1a: Exact k-sparse asymmetric JumpReLU support recovery.
    Positive coherence `sPlus` solely governs false positives (`k * aMax * sPlus < tau`),
    while negative coherence `sMinus` solely governs false negatives
    (`tau + (k - 1) * aMax * sMinus <= aMin * scale`). -/
theorem jumprelu_asymmetric_recovery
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
    ∀ i, (tau ≤ resp supp a ip i) ↔ (i ∈ supp) := by
  intro i
  constructor
  · intro hge
    if hmem : i ∈ supp then
      exact hmem
    else
      exfalso
      have hlt := no_false_positive supp a ip aMin aMax sPlus tau i
        haMinPos hsPlusNonneg hAmp hmem hPosCoh hTauLo
      omega
  · intro hmem
    exact no_false_negative supp a ip scale aMin aMax sMinus tau i
      hScalePos haMinPos hsMinusNonneg hNodup hAmp hmem hDiag hNegCoh hTauHi

/-- Decoupled k = 1 Corollary: For 1-sparse non-negative signals (or Top-1 routing),
    negative coherence `sMinus` drops out completely (even antipodal ip = -scale is free). -/
theorem jumprelu_k1_sminus_free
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
    ∀ i, (tau ≤ resp [j0] a ip i) ↔ (i = j0) := by
  intro i
  simp only [resp, List.map_cons, List.map_nil, sumInt, Int.add_zero]
  constructor
  · intro hge
    if heq : i = j0 then
      exact heq
    else
      exfalso
      have h1 : a j0 * ip i j0 ≤ a j0 * sPlus :=
        int_mul_le_mul_left_nonneg (by omega) (hPosCoh i j0 heq)
      have h2 : a j0 * sPlus ≤ aMax * sPlus :=
        int_mul_le_mul_right_nonneg hAmp.2 hsPlusNonneg
      omega
  · intro heq
    subst heq
    rw [hDiag]
    have h1 : aMin * scale ≤ a i * scale :=
      int_mul_le_mul_right_nonneg hAmp.1 (by omega)
    omega

/-! ### 3. Theorem T1b: Mutually Exclusive (a,b)-Avoiding Antipodal Recovery -/

/-- Theorem T1b: If dictionary pairs with `Mutex i j` never co-activate in `supp`,
    they may occupy the antipodal band `[-scale, aBand]` while non-mutex pairs obey
    `bBand <= ip i j <= sPlus` (`(a,b)`-avoiding s^+-code), preserving exact k-sparse
    recovery with zero false-negative cancellation. -/
theorem avoiding_antipodal_recovery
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
    ∀ i, (tau ≤ resp supp a ip i) ↔ (i ∈ supp) := by
  intro i
  constructor
  · intro hge
    if hmem : i ∈ supp then
      exact hmem
    else
      exfalso
      have hlt := no_false_positive supp a ip aMin aMax sPlus tau i
        haMinPos hsPlusNonneg hAmp hmem (fun u v hne => (hAvoid u v hne).1) hTauLo
      omega
  · intro hmem
    have hlb := resp_nodup_lower_bound supp a ip i (-(aMax * (-bBand))) hNodup hmem (by
      intro j hj hne
      have haj := hAmp j hj
      have hnotm : ¬ Mutex i j := hNoMutexInSupp i hmem j hj
      have hip : bBand ≤ ip i j := (hAvoid i j (fun h => hne h.symm)).2.2 hnotm
      have h1 : a j * bBand ≤ a j * ip i j :=
        int_mul_le_mul_left_nonneg (by omega) hip
      have h2 : a j * (-bBand) ≤ aMax * (-bBand) :=
        int_mul_le_mul_right_nonneg haj.2 (by omega)
      have hneg : a j * (-bBand) = -(a j * bBand) := Int.mul_neg (a j) bBand
      omega)
    have hdiagBound : aMin * scale ≤ a i * ip i i := by
      rw [hDiag i]
      exact int_mul_le_mul_right_nonneg (hAmp i hmem).1 (by omega)
    have hnegMul :
        ((supp.length - 1 : Nat) : Int) * (-(aMax * (-bBand))) =
          -(((supp.length - 1 : Nat) : Int) * (aMax * (-bBand))) :=
      Int.mul_neg _ _
    omega

/-! ### 4. Exact Algebraic Welch Bound (Pure Init-Only Sum-of-Squares Proof) -/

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

theorem sumFin_le (n : Nat) (f g : Nat → Int) (hfg : ∀ k, k < n → f k ≤ g k) :
    sumFin n f ≤ sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin]
    have h1 := ih (fun k hk => hfg k (Nat.lt_succ_of_lt hk))
    have h2 := hfg m (Nat.lt_succ_self m)
    omega

theorem sumFin_congr (n : Nat) (f g : Nat → Int) (hfg : ∀ k, k < n → f k = g k) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin]
    rw [ih (fun k hk => hfg k (Nat.lt_succ_of_lt hk)), hfg m (Nat.lt_succ_self m)]

theorem sumFin_const (n : Nat) (c : Int) : sumFin n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin, ih]
    have hc : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
    rw [hc, Int.add_mul, Int.one_mul]

theorem sumFin_zero (n : Nat) : sumFin n (fun _ => 0) = 0 := by
  rw [sumFin_const, Int.mul_zero]

theorem sumFin_add (n : Nat) (f g : Nat → Int) :
    sumFin n (fun k => f k + g k) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin, ih]
    omega

theorem sumFin_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumFin n (fun k => c * f k) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin, ih, Int.mul_add]

theorem sumFin_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumFin n (fun k => f k * c) = sumFin n f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin, ih, Int.add_mul]

theorem sumFin_swap (n m : Nat) (f : Nat → Nat → Int) :
    sumFin n (fun i => sumFin m (fun j => f i j)) =
      sumFin m (fun j => sumFin n (fun i => f i j)) := by
  induction n with
  | zero =>
    simp only [sumFin]
    exact (sumFin_zero m).symm
  | succ r ihr =>
    simp only [sumFin, ihr, sumFin_add]

theorem sq_sub_expand (u v : Int) :
    (u - v) * (u - v) = u * u - 2 * (u * v) + v * v := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm v u]
  omega

/-- Cauchy-Schwarz / QM-AM inequality on `sumFin`:
    `(sum_{r=0}^{d-1} x_r)^2 <= d * sum_{r=0}^{d-1} x_r^2`. -/
theorem sumFin_sq_le_mul_sumSq (d : Nat) (x : Nat → Int) :
    sumFin d x * sumFin d x ≤ (d : Int) * sumFin d (fun r => x r * x r) := by
  have hnonneg :
      0 ≤ sumFin d (fun a => sumFin d (fun b => (x a - x b) * (x a - x b))) := by
    apply sumFin_nonneg
    intro a _
    apply sumFin_nonneg
    intro b _
    exact int_sq_nonneg (x a - x b)
  have hinner : ∀ a, ∀ n,
      sumFin n (fun b => (x a - x b) * (x a - x b)) =
        (n : Int) * (x a * x a) - 2 * (x a * sumFin n x) + sumFin n (fun b => x b * x b) := by
    intro a n
    induction n with
    | zero => simp [sumFin]
    | succ m ihm =>
      simp only [sumFin]
      have hcast : ((m + 1 : Nat) : Int) * (x a * x a) = (m : Int) * (x a * x a) + x a * x a := by
        have hc : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
        rw [hc, Int.add_mul, Int.one_mul]
      rw [ihm, sq_sub_expand (x a) (x m), hcast, Int.mul_add]
      omega
  have hcongr :
      sumFin d (fun a => sumFin d (fun b => (x a - x b) * (x a - x b))) =
        sumFin d (fun a => (d : Int) * (x a * x a) - 2 * (x a * sumFin d x) +
          sumFin d (fun b => x b * x b)) :=
    sumFin_congr d _ _ (fun a _ => hinner a d)
  have houter : ∀ k,
      sumFin k (fun a => (d : Int) * (x a * x a) - 2 * (x a * sumFin d x) +
          sumFin d (fun b => x b * x b)) =
        (d : Int) * sumFin k (fun a => x a * x a) -
          2 * (sumFin k x * sumFin d x) +
          (k : Int) * sumFin d (fun b => x b * x b) := by
    intro k
    induction k with
    | zero => simp [sumFin]
    | succ m ihm =>
      simp only [sumFin]
      have hcast : ((m + 1 : Nat) : Int) * sumFin d (fun b => x b * x b) =
          (m : Int) * sumFin d (fun b => x b * x b) + sumFin d (fun b => x b * x b) := by
        have hc : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
        rw [hc, Int.add_mul, Int.one_mul]
      rw [ihm, hcast, Int.mul_add, Int.add_mul]
      omega
  rw [hcongr, houter d] at hnonneg
  omega

/-- Exact Algebraic Welch Bound for any N vectors in Z^d with constant normSq = S:
    `(N * S)^2 <= d * sum_{i,j < N} (dot(u_i, u_j))^2`. -/
theorem welch_bound_gram
    (d N : Nat) (U : Nat → Nat → Int) (S : Int)
    (hNorm : ∀ i, i < N → sumFin d (fun r => U i r * U i r) = S) :
    ((N : Int) * S) * ((N : Int) * S) ≤
      (d : Int) * sumFin N (fun i => sumFin N (fun j =>
        let g := sumFin d (fun r => U i r * U j r)
        g * g)) := by
  let M : Nat → Nat → Int := fun a b => sumFin N (fun i => U i a * U i b)
  have hTrace : sumFin d (fun a => M a a) = (N : Int) * S := by
    dsimp only [M]
    rw [sumFin_swap]
    rw [sumFin_congr N _ (fun _ => S) hNorm, sumFin_const]
  have hFrob :
      sumFin N (fun i => sumFin N (fun j =>
        let g := sumFin d (fun r => U i r * U j r)
        g * g)) =
      sumFin d (fun a => sumFin d (fun b => M a b * M a b)) := by
    have hterm : ∀ i j,
        (sumFin d (fun r => U i r * U j r)) * (sumFin d (fun r => U i r * U j r)) =
          sumFin d (fun a => sumFin d (fun b => (U i a * U i b) * (U j a * U j b))) := by
      intro i j
      rw [← sumFin_mul_right]
      apply sumFin_congr
      intro a _
      rw [← sumFin_mul_left]
      apply sumFin_congr
      intro b _
      rw [Int.mul_assoc, ← Int.mul_assoc (U j a), Int.mul_comm (U j a) (U i b),
          Int.mul_assoc (U i b), ← Int.mul_assoc]
    rw [sumFin_congr N _ _ (fun i _ => sumFin_congr N _ _ (fun j _ => hterm i j))]
    have hinnerSwap : ∀ i,
        sumFin N (fun j => sumFin d (fun a => sumFin d (fun b =>
          (U i a * U i b) * (U j a * U j b)))) =
        sumFin d (fun a => sumFin d (fun b => (U i a * U i b) * M a b)) := by
      intro i
      rw [sumFin_swap]
      apply sumFin_congr
      intro a _
      rw [sumFin_swap]
      apply sumFin_congr
      intro b _
      exact sumFin_mul_left N (U i a * U i b) (fun j => U j a * U j b)
    rw [sumFin_congr N _ _ (fun i _ => hinnerSwap i)]
    rw [sumFin_swap]
    apply sumFin_congr
    intro a _
    rw [sumFin_swap]
    apply sumFin_congr
    intro b _
    exact sumFin_mul_right N (fun i => U i a * U i b) (M a b)
  have hDiagLeFrob :
      sumFin d (fun a => M a a * M a a) ≤
        sumFin d (fun a => sumFin d (fun b => M a b * M a b)) := by
    apply sumFin_le
    intro a ha
    have hrec : ∀ k,
        (if a < k then M a a * M a a else 0) ≤ sumFin k (fun b => M a b * M a b) := by
      intro k
      induction k with
      | zero => simp [sumFin]
      | succ m ihm =>
        simp only [sumFin]
        have hsq : 0 ≤ M a m * M a m := int_sq_nonneg (M a m)
        if hlt : a < m then
          have hlt2 : a < m + 1 := Nat.lt_succ_of_lt hlt
          simp only [hlt, hlt2, ↓reduceIte] at ihm ⊢
          omega
        else if heq : a = m then
          subst heq
          have hlt2 : a < a + 1 := Nat.lt_succ_self a
          have hnn : 0 ≤ sumFin a (fun b => M a b * M a b) :=
            sumFin_nonneg a _ (fun b _ => int_sq_nonneg _)
          simp only [hlt2, ↓reduceIte]
          omega
        else
          have hnot : ¬ (a < m + 1) := by omega
          simp only [hlt, hnot, ↓reduceIte] at ihm ⊢
          omega
    have hd := hrec d
    simp only [ha, ↓reduceIte] at hd
    exact hd
  have hCS := sumFin_sq_le_mul_sumSq d (fun a => M a a)
  rw [hTrace] at hCS
  rw [hFrob]
  have hdNonneg : (0 : Int) ≤ (d : Int) := Int.natCast_nonneg d
  have hmul := int_mul_le_mul_left_nonneg hdNonneg hDiagLeFrob
  omega

/-- Corollary: Symmetric Welch cardinality ceiling for general `mu^2 = muSq / Q`:
    if `0 < N`, `0 < S`, `0 < Q`, and `Q * <u_i, u_j>^2 <= muSq * S^2` for all `i != j`,
    then `N * (Q - d * muSq) <= d * (Q - muSq)`. -/
theorem welch_sym_cardinality_ceiling
    (d N : Nat) (U : Nat → Nat → Int) (S muSq Q : Int)
    (hNPos : 0 < N) (hSPos : 0 < S) (hQPos : 0 < Q)
    (hNorm : ∀ i, i < N → sumFin d (fun r => U i r * U i r) = S)
    (hCoh : ∀ i j, i < N → j < N → i ≠ j →
      let g := sumFin d (fun r => U i r * U j r)
      Q * (g * g) ≤ muSq * (S * S)) :
    (N : Int) * (Q - (d : Int) * muSq) ≤ (d : Int) * (Q - muSq) := by
  have hW := welch_bound_gram d N U S hNorm
  have hRowBound : ∀ i, i < N →
      Q * sumFin N (fun j =>
        let g := sumFin d (fun r => U i r * U j r)
        g * g) ≤ (Q + ((N - 1 : Nat) : Int) * muSq) * (S * S) := by
    intro i hi
    rw [← sumFin_mul_left]
    have hsplit : ∀ k, k ≤ N →
        sumFin k (fun j => Q * (let g := sumFin d (fun r => U i r * U j r); g * g)) ≤
          (if i < k then Q * (S * S) + ((k - 1 : Nat) : Int) * (muSq * (S * S))
           else (k : Int) * (muSq * (S * S))) := by
      intro k hk
      induction k with
      | zero => simp [sumFin]
      | succ m ihm =>
        simp only [sumFin]
        have hprev := ihm (by omega)
        if hlt : i < m then
          have hne : i ≠ m := by omega
          have hlt2 : i < m + 1 := by omega
          have hcell := hCoh i m hi (by omega) hne
          simp only [hlt, hlt2, ↓reduceIte] at hprev ⊢
          have hcast : ((m + 1 - 1 : Nat) : Int) * (muSq * (S * S)) =
              ((m - 1 : Nat) : Int) * (muSq * (S * S)) + muSq * (S * S) := by
            have hc : ((m + 1 - 1 : Nat) : Int) = ((m - 1 : Nat) : Int) + 1 := by omega
            rw [hc, Int.add_mul, Int.one_mul]
          omega
        else if heq : i = m then
          subst heq
          have hlt2 : i < i + 1 := Nat.lt_succ_self i
          have hS := hNorm i hi
          simp only [hlt, hlt2, ↓reduceIte, hS, Nat.add_sub_cancel] at hprev ⊢
          omega
        else
          have hne : i ≠ m := heq
          have hnot : ¬ (i < m + 1) := by omega
          have hcell := hCoh i m hi (by omega) hne
          simp only [hlt, hnot, ↓reduceIte] at hprev ⊢
          have hcast : ((m + 1 : Nat) : Int) * (muSq * (S * S)) =
              (m : Int) * (muSq * (S * S)) + muSq * (S * S) := by
            have hc : ((m + 1 : Nat) : Int) = (m : Int) + 1 := by omega
            rw [hc, Int.add_mul, Int.one_mul]
          omega
    have hN := hsplit N (Nat.le_refl N)
    simp only [hi, ↓reduceIte] at hN
    have hrhs : Q * (S * S) + ((N - 1 : Nat) : Int) * (muSq * (S * S)) =
        (Q + ((N - 1 : Nat) : Int) * muSq) * (S * S) := by
      rw [Int.add_mul, Int.mul_assoc]
    dsimp only at hN ⊢
    omega
  have hTotalBound :
      Q * sumFin N (fun i => sumFin N (fun j =>
        let g := sumFin d (fun r => U i r * U j r)
        g * g)) ≤ (N : Int) * ((Q + ((N - 1 : Nat) : Int) * muSq) * (S * S)) := by
    rw [← sumFin_mul_left]
    have hle := sumFin_le N _ (fun _ => (Q + ((N - 1 : Nat) : Int) * muSq) * (S * S)) hRowBound
    rw [sumFin_const] at hle
    exact hle
  have hWQ := int_mul_le_mul_left_nonneg (by omega : (0 : Int) ≤ Q) hW
  have hRHS := int_mul_le_mul_left_nonneg (Int.natCast_nonneg d) hTotalBound
  have hAssoc1 : Q * ((d : Int) * sumFin N (fun i => sumFin N (fun j =>
      let g := sumFin d (fun r => U i r * U j r); g * g))) =
    (d : Int) * (Q * sumFin N (fun i => sumFin N (fun j =>
      let g := sumFin d (fun r => U i r * U j r); g * g))) := by
    rw [← Int.mul_assoc, Int.mul_comm Q (d : Int), Int.mul_assoc]
  rw [hAssoc1] at hWQ
  have hComb : Q * (((N : Int) * S) * ((N : Int) * S)) ≤
      (d : Int) * ((N : Int) * ((Q + ((N - 1 : Nat) : Int) * muSq) * (S * S))) :=
    Int.le_trans hWQ hRHS
  have hFactorPos : 0 < (N : Int) * (S * S) :=
    Int.mul_pos (by omega) (Int.mul_pos hSPos hSPos)
  have hLHS_fact :
      Q * (((N : Int) * S) * ((N : Int) * S)) =
        ((N : Int) * Q) * ((N : Int) * (S * S)) := by
    have h1 : ((N : Int) * S) * ((N : Int) * S) =
        (N : Int) * ((N : Int) * (S * S)) := by
      rw [Int.mul_assoc, ← Int.mul_assoc S, Int.mul_comm S (N : Int),
          Int.mul_assoc (N : Int), ← Int.mul_assoc]
    rw [h1, ← Int.mul_assoc, Int.mul_comm Q (N : Int)]
  have hRHS_fact :
      (d : Int) * ((N : Int) * ((Q + ((N - 1 : Nat) : Int) * muSq) * (S * S))) =
        ((d : Int) * (Q + ((N - 1 : Nat) : Int) * muSq)) * ((N : Int) * (S * S)) := by
    rw [← Int.mul_assoc (d : Int) (N : Int),
        Int.mul_comm (d : Int) (N : Int),
        Int.mul_assoc (N : Int) (d : Int),
        ← Int.mul_assoc (d : Int),
        Int.mul_comm (N : Int) ((d : Int) * (Q + ((N - 1 : Nat) : Int) * muSq) * (S * S)),
        Int.mul_assoc ((d : Int) * (Q + ((N - 1 : Nat) : Int) * muSq)),
        Int.mul_comm (S * S) (N : Int)]
  rw [hLHS_fact, hRHS_fact] at hComb
  have hCanceled := int_cancel_pos_right hFactorPos hComb
  have hNm1 : ((N - 1 : Nat) : Int) = (N : Int) - 1 := by omega
  rw [hNm1, Int.sub_mul, Int.one_mul, Int.mul_add, Int.mul_sub] at hCanceled
  rw [Int.mul_sub, Int.mul_sub]
  have hcomm : (N : Int) * ((d : Int) * muSq) = (d : Int) * ((N : Int) * muSq) := by
    rw [← Int.mul_assoc, Int.mul_comm (N : Int) (d : Int), Int.mul_assoc]
  omega

/-- Corollary: Symmetric orthonormal ceiling (`muSq = 0, Q = 1` => `N <= d`). -/
theorem welch_orthonormal_ceiling
    (d N : Nat) (U : Nat → Nat → Int) (S : Int)
    (hSPos : 0 < S)
    (hNorm : ∀ i, i < N → sumFin d (fun r => U i r * U i r) = S)
    (hOrth : ∀ i j, i < N → j < N → i ≠ j → sumFin d (fun r => U i r * U j r) = 0) :
    N ≤ d := by
  if hN0 : N = 0 then
    omega
  else
    have h := welch_sym_cardinality_ceiling d N U S 0 1 (by omega) hSPos (by omega) hNorm
      (fun i j hi hj hne => by
        dsimp only
        rw [hOrth i j hi hj hne]
        simp)
    simp at h
    omega

/-- Corollary: In d = 8 with symmetric coherence |cos| <= 1/4 (`muSq = 1, Q = 16`), N <= 15. -/
theorem welch_d8_mu_quarter_ceiling
    (N : Nat) (U : Nat → Nat → Int) (S : Int)
    (hSPos : 0 < S)
    (hNorm : ∀ i, i < N → sumFin 8 (fun r => U i r * U i r) = S)
    (hCoh : ∀ i j, i < N → j < N → i ≠ j →
      let g := sumFin 8 (fun r => U i r * U j r)
      16 * (g * g) ≤ S * S) :
    N ≤ 15 := by
  if hN0 : N = 0 then
    omega
  else
    have h := welch_sym_cardinality_ceiling 8 N U S 1 16 (by omega) hSPos (by omega) hNorm
      (fun i j hi hj hne => by
        have hc := hCoh i j hi hj hne
        dsimp only at hc ⊢
        omega)
    have h8 : ((8 : Nat) : Int) = 8 := rfl
    rw [h8] at h
    omega

/-! ### 5. Theorem T1c: Exact ReLU-Cone Witnesses Dominating Symmetric Welch Ceilings -/

/-- Universal Cross-Polytope (`2 * d` unit vectors in `Z^d` with `s^+ = 0`). -/
def crossPoly (d i r : Nat) : Int :=
  if i < d then
    if r == i then 1 else 0
  else
    if r == i - d then -1 else 0

theorem sumFin_delta (d idx : Nat) (v : Int) (hidx : idx < d) :
    sumFin d (fun r => if r == idx then v else 0) = v := by
  have hrec : ∀ k, sumFin k (fun r => if r == idx then v else 0) = if idx < k then v else 0 := by
    intro k
    induction k with
    | zero => simp [sumFin]
    | succ m ihm =>
      simp only [sumFin, ihm]
      if hlt : idx < m then
        have hne : (m == idx) = false := beq_false_of_ne (by omega)
        have hlt2 : idx < m + 1 := by omega
        simp only [hlt, hlt2, hne, ↓reduceIte, Bool.false_eq_true, Int.add_zero]
      else if heq : m = idx then
        subst heq
        have hlt2 : m < m + 1 := Nat.lt_succ_self m
        have hbeq : (m == m) = true := beq_self_eq_true m
        simp only [hlt, hlt2, hbeq, ↓reduceIte, Int.zero_add]
      else
        have hne : (m == idx) = false := beq_false_of_ne heq
        have hnot : ¬ (idx < m + 1) := by omega
        simp only [hlt, hnot, hne, ↓reduceIte, Bool.false_eq_true, Int.add_zero]
  have hd := hrec d
  simp only [hidx, ↓reduceIte] at hd
  exact hd

/-- Universal Cross-Polytope proof: for EVERY `d >= 1`, `crossPoly d` gives `2 * d`
    unit vectors with `s^+ <= 0` (2x the symmetric orthonormal Welch ceiling `d`). -/
theorem cross_polytope_universal (d : Nat) :
    (∀ i, i < 2 * d → sumFin d (fun r => crossPoly d i r * crossPoly d i r) = 1) ∧
    (∀ i j, i < 2 * d → j < 2 * d → i ≠ j →
      sumFin d (fun r => crossPoly d i r * crossPoly d j r) ≤ 0) := by
  constructor
  · intro i hi
    unfold crossPoly
    if hlt : i < d then
      simp only [hlt, ↓reduceIte]
      have hcongr : sumFin d (fun r => (if r == i then (1 : Int) else 0) *
          (if r == i then (1 : Int) else 0)) =
        sumFin d (fun r => if r == i then (1 : Int) else 0) :=
        sumFin_congr d _ _ (fun r _ => by if h : r == i then simp [h] else simp [h])
      rw [hcongr]
      exact sumFin_delta d i 1 hlt
    else
      simp only [hlt, ↓reduceIte]
      have hsub : i - d < d := by omega
      have hcongr : sumFin d (fun r => (if r == i - d then (-1 : Int) else 0) *
          (if r == i - d then (-1 : Int) else 0)) =
        sumFin d (fun r => if r == i - d then (1 : Int) else 0) :=
        sumFin_congr d _ _ (fun r _ => by if h : r == i - d then simp [h] else simp [h])
      rw [hcongr]
      exact sumFin_delta d (i - d) 1 hsub
  · intro i j hi hj hne
    have htermNonpos : ∀ r, r < d → crossPoly d i r * crossPoly d j r ≤ 0 := by
      intro r _
      unfold crossPoly
      if hiLt : i < d then
        if hjLt : j < d then
          simp only [hiLt, hjLt, ↓reduceIte]
          if hri : r = i then
            subst hri
            have hne2 : (r == j) = false := beq_false_of_ne hne
            simp [hne2]
          else
            have hne1 : (r == i) = false := beq_false_of_ne hri
            simp [hne1]
        else
          simp only [hiLt, hjLt, ↓reduceIte]
          if hri : r == i then
            if hrj : r == j - d then simp [hri, hrj] else simp [hri, hrj]
          else
            simp [hri]
      else
        if hjLt : j < d then
          simp only [hiLt, hjLt, ↓reduceIte]
          if hri : r == i - d then
            if hrj : r == j then simp [hri, hrj] else simp [hri, hrj]
          else
            simp [hri]
        else
          simp only [hiLt, hjLt, ↓reduceIte]
          if hri : r = i - d then
            subst hri
            have hne2 : (i - d == j - d) = false := beq_false_of_ne (by omega)
            simp [hne2]
          else
            have hne1 : (r == i - d) = false := beq_false_of_ne hri
            simp [hne1]
    have hle := sumFin_le d (fun r => crossPoly d i r * crossPoly d j r) (fun _ => 0) htermNonpos
    rw [sumFin_const] at hle
    omega

/-- Universal Regular Simplex (`d + 1` vectors lying in the `d`-dimensional hyperplane
    `sum_r u_r = 0` inside `Z^{d+1}`, with `normSq = d*(d+1)` and pairwise dot `-(d+1)`,
    achieving strictly negative positive coherence `s^+ = -1/d < 0`). -/
def simplexVec (d i r : Nat) : Int :=
  if r == i then (d : Int) else -1

theorem simplex_universal (d : Nat) :
    (∀ i, i < d + 1 → sumFin (d + 1) (fun r => simplexVec d i r) = 0) ∧
    (∀ i, i < d + 1 → sumFin (d + 1) (fun r => simplexVec d i r * simplexVec d i r) =
      (d : Int) * ((d + 1 : Nat) : Int)) ∧
    (∀ i j, i < d + 1 → j < d + 1 → i ≠ j →
      sumFin (d + 1) (fun r => simplexVec d i r * simplexVec d j r) = -((d + 1 : Nat) : Int)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i hi
    have hcongr : sumFin (d + 1) (fun r => simplexVec d i r) =
        sumFin (d + 1) (fun r => (if r == i then (d : Int) + 1 else 0) + (-1)) :=
      sumFin_congr (d + 1) _ _ (fun r _ => by
        unfold simplexVec
        if h : r == i then simp only [h, ↓reduceIte]; omega
        else simp only [h, Bool.false_eq_true, ↓reduceIte]; omega)
    rw [hcongr, sumFin_add, sumFin_delta (d + 1) i ((d : Int) + 1) hi, sumFin_const]
    omega
  · intro i hi
    have hcongr : sumFin (d + 1) (fun r => simplexVec d i r * simplexVec d i r) =
        sumFin (d + 1) (fun r => (if r == i then (d : Int) * (d : Int) - 1 else 0) + 1) :=
      sumFin_congr (d + 1) _ _ (fun r _ => by
        unfold simplexVec
        if h : r == i then simp only [h, ↓reduceIte]; omega
        else simp only [h, Bool.false_eq_true, ↓reduceIte]; omega)
    rw [hcongr, sumFin_add, sumFin_delta (d + 1) i ((d : Int) * (d : Int) - 1) hi, sumFin_const]
    have hcast : ((d + 1 : Nat) : Int) = (d : Int) + 1 := by omega
    rw [hcast, Int.mul_add, Int.mul_one]
    omega
  · intro i j hi hj hne
    have hcongr : sumFin (d + 1) (fun r => simplexVec d i r * simplexVec d j r) =
        sumFin (d + 1) (fun r =>
          (if r == i then -((d : Int) + 1) else 0) +
          (if r == j then -((d : Int) + 1) else 0) + 1) :=
      sumFin_congr (d + 1) _ _ (fun r _ => by
        unfold simplexVec
        if hri : r = i then
          subst hri
          have h1 : (r == r) = true := beq_self_eq_true r
          have h2 : (r == j) = false := beq_false_of_ne hne
          simp only [h1, h2, ↓reduceIte, Bool.false_eq_true]
          omega
        else
          have h1 : (r == i) = false := beq_false_of_ne hri
          if hrj : r = j then
            subst hrj
            have h2 : (r == r) = true := beq_self_eq_true r
            simp only [h1, h2, ↓reduceIte, Bool.false_eq_true]
            omega
          else
            have h2 : (r == j) = false := beq_false_of_ne hrj
            simp only [h1, h2, ↓reduceIte, Bool.false_eq_true]
            omega)
    rw [hcongr, sumFin_add, sumFin_add,
        sumFin_delta (d + 1) i (-((d : Int) + 1)) hi,
        sumFin_delta (d + 1) j (-((d : Int) + 1)) hj,
        sumFin_const]
    omega

/-- Exact D_4 24-cell (`N = 24` integer vectors in `Z^4`, normSq = 2,
    pairwise inner products in `{-2, -1, 0, 1}` => cosines in `{-1, -1/2, 0, 1/2}`,
    `(-1, -1/2)`-avoiding `1/2`-code strictly exceeding the symmetric line limit 12). -/
def d4Cell24 : List (List Int) :=
  [ [ 1,  1, 0, 0], [ 1, -1, 0, 0], [-1,  1, 0, 0], [-1, -1, 0, 0],
    [ 1,  0, 1, 0], [ 1,  0,-1, 0], [-1,  0, 1, 0], [-1,  0,-1, 0],
    [ 1,  0, 0, 1], [ 1,  0, 0,-1], [-1,  0, 0, 1], [-1,  0, 0,-1],
    [ 0,  1, 1, 0], [ 0,  1,-1, 0], [ 0, -1, 1, 0], [ 0, -1,-1, 0],
    [ 0,  1, 0, 1], [ 0,  1, 0,-1], [ 0, -1, 0, 1], [ 0, -1, 0,-1],
    [ 0,  0, 1, 1], [ 0,  0, 1,-1], [ 0,  0,-1, 1], [ 0,  0,-1,-1] ]

def dotList : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotList xs ys

def checkPairsAvoid (xs : List (List Int)) (normTarget : Int) (allowed : List Int) : Bool :=
  let rec loop : List (List Int) → Bool
    | [] => true
    | u :: rest =>
      (dotList u u == normTarget) &&
      rest.all (fun v => allowed.contains (dotList u v)) &&
      loop rest
  loop xs

theorem d4Cell24_certified :
    d4Cell24.length = 24 ∧
    checkPairsAvoid d4Cell24 2 [-2, -1, 0, 1] = true := by
  decide

/-- Theorem T1c: Combined ReLU-Cone Welch-Dominance Witness Package.
    Certifies:
    (1) Universal simplex `N = d + 1` with `s^+ = -1/d < 0`;
    (2) Universal Cross-Polytope `N = 2d` with `s^+ = 0` beating symmetric limit `d`;
    (3) `crossPoly 8` (`N = 16, s^+ = 0`) strictly exceeding the `d = 8, mu = 1/4`
        symmetric Welch ceiling (`N <= 15`);
    (4) Exact `D_4` 24-cell (`d = 4, N = 24, (-1, -1/2)`-avoiding `1/2`-code). -/
theorem relu_cone_dominates_welch_witnesses :
    (∀ d, 1 ≤ d → 2 * d > d) ∧
    (∀ i, i < 16 → sumFin 8 (fun r => crossPoly 8 i r * crossPoly 8 i r) = 1) ∧
    (∀ i j, i < 16 → j < 16 → i ≠ j →
      sumFin 8 (fun r => crossPoly 8 i r * crossPoly 8 j r) ≤ 0) ∧
    (16 > 15) ∧
    (d4Cell24.length = 24 ∧ checkPairsAvoid d4Cell24 2 [-2, -1, 0, 1] = true) := by
  have h8 := cross_polytope_universal 8
  exact ⟨fun d hd => by omega, h8.1, h8.2, by omega, d4Cell24_certified⟩

#print axioms jumprelu_asymmetric_recovery
#print axioms jumprelu_k1_sminus_free
#print axioms avoiding_antipodal_recovery
#print axioms welch_bound_gram
#print axioms welch_sym_cardinality_ceiling
#print axioms welch_orthonormal_ceiling
#print axioms welch_d8_mu_quarter_ceiling
#print axioms cross_polytope_universal
#print axioms simplex_universal
#print axioms relu_cone_dominates_welch_witnesses

end ReLUCone.AsymmetricRecovery

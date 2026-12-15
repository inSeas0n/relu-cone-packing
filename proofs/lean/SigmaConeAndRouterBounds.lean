/-
  SigmaConeAndRouterBounds.lean — Theorem T3 (Pure Init-only Lean 4.37.0)
  SPDX-License-Identifier: CC0-1.0

  Formalizes:
    * Exact Cauchy-Schwarz inequality (`cauchy_schwarz_fin`) in pure Init-only integer
      arithmetic via Lagrange's identity.
    * T3a (`moe_top1_margin_bound`): Deterministic Top-1 MoE routing margin
      `<w_{i*}, x> - <w_j, x> >= alpha * (scale - sPlus) - 2 * eta * scale`
      under router positive coherence `sPlus` and token perturbation `||e|| <= eta`,
      plus the exact norm-free Cauchy-Schwarz perturbation bound.
    * T3b (`tempered_sigma_warp_coherence_bound`): Exact coherence distortion ceiling
      for tempered covariance-warped atoms `d_hat_i = Sigma^{gamma/2} u_i / ||Sigma^{gamma/2} u_i||`:
        `wMinSq * |<Wu, Wv> * S - D * <u, v>| <= (wMaxSq - wMinSq) * D * S`
      i.e., `|<d_hat_i, d_hat_j> - <u_i, u_j>| <= kappa(Sigma)^gamma - 1`,
      proving exact convergence to unwarped `s^+` as `gamma -> 0` (`wMaxSq = wMinSq`),
      paired with an explicit 2D sharpness witness achieving `(K - 1) / (K + 1)`.

  Mechanical walls: 0 Mathlib, 0 Std, 0 sorryAx, 0 native_decide, 0 grind.
-/

namespace ReLUCone.SigmaConeAndRouterBounds

/-! ### 1. Pure Init Integer Helpers & Vector Sums -/

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  if hx : 0 ≤ x then
    exact Int.mul_nonneg hx hx
  else
    have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem int_mul_le_mul_left_nonneg {c x y : Int} (hc : 0 ≤ c) (hxy : x ≤ y) :
    c * x ≤ c * y := by
  have hdiff : 0 ≤ y - x := by omega
  have hprod : 0 ≤ c * (y - x) := Int.mul_nonneg hc hdiff
  rw [Int.mul_sub] at hprod
  omega

theorem int_mul_le_mul_right_nonneg {x y c : Int} (hxy : x ≤ y) (hc : 0 ≤ c) :
    x * c ≤ y * c := by
  have hdiff : 0 ≤ y - x := by omega
  have hprod : 0 ≤ (y - x) * c := Int.mul_nonneg hdiff hc
  rw [Int.sub_mul] at hprod
  omega

/-- If `a^2 <= b^2` and `0 <= b`, then `-b <= a ∧ a <= b`. -/
theorem abs_le_of_sq_le {a b : Int} (hb : 0 ≤ b) (hsq : a * a ≤ b * b) :
    -b ≤ a ∧ a ≤ b := by
  constructor
  · if hle : -b ≤ a then
      exact hle
    else
      have hpos : 0 < (-a) - b := by omega
      have hsum : 0 < (-a) + b := by omega
      have hmul : 0 < ((-a) - b) * ((-a) + b) := Int.mul_pos hpos hsum
      have hexp : ((-a) - b) * ((-a) + b) = a * a - b * b := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.neg_mul_neg, Int.mul_comm b (-a)]
        omega
      omega
  · if hle : a ≤ b then
      exact hle
    else
      have hpos : 0 < a - b := by omega
      have hsum : 0 < a + b := by omega
      have hmul : 0 < (a - b) * (a + b) := Int.mul_pos hpos hsum
      have hexp : (a - b) * (a + b) = a * a - b * b := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
        omega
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

theorem sumFin_add (n : Nat) (f g : Nat → Int) :
    sumFin n (fun k => f k + g k) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin, ih]
    omega

theorem sumFin_sub (n : Nat) (f g : Nat → Int) :
    sumFin n (fun k => f k - g k) = sumFin n f - sumFin n g := by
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

def dotFin (d : Nat) (u v : Nat → Int) : Int :=
  sumFin d (fun r => u r * v r)

def normSqFin (d : Nat) (u : Nat → Int) : Int :=
  dotFin d u u

theorem normSqFin_nonneg (d : Nat) (u : Nat → Int) : 0 ≤ normSqFin d u := by
  unfold normSqFin dotFin
  exact sumFin_nonneg d _ (fun r _ => int_sq_nonneg (u r))

/-- Exact Cauchy-Schwarz Inequality in pure Init-only Lean 4 via Lagrange's identity:
    `dotFin d u v ^ 2 <= normSqFin d u * normSqFin d v`. -/
theorem cauchy_schwarz_fin (d : Nat) (u v : Nat → Int) :
    dotFin d u v * dotFin d u v ≤ normSqFin d u * normSqFin d v := by
  induction d with
  | zero => simp [dotFin, normSqFin, sumFin]
  | succ m ih =>
    unfold dotFin normSqFin at ih ⊢
    simp only [sumFin]
    let S_uv := sumFin m (fun r => u r * v r)
    let S_uu := sumFin m (fun r => u r * u r)
    let S_vv := sumFin m (fun r => v r * v r)
    have hNonneg : 0 ≤ sumFin m (fun r => (u r * v m - u m * v r) * (u r * v m - u m * v r)) :=
      sumFin_nonneg m _ (fun r _ => int_sq_nonneg _)
    have hLagrange :
        sumFin m (fun r => (u r * v m - u m * v r) * (u r * v m - u m * v r)) =
          S_uu * (v m * v m) - 2 * (S_uv * (u m * v m)) + S_vv * (u m * u m) := by
      have hterm : ∀ r,
          (u r * v m - u m * v r) * (u r * v m - u m * v r) =
            (u r * u r) * (v m * v m) - 2 * ((u r * v r) * (u m * v m)) +
              (v r * v r) * (u m * u m) := by
        intro r
        have h1 : (u r * v m - u m * v r) * (u r * v m - u m * v r) =
            (u r * v m) * (u r * v m) - 2 * ((u r * v m) * (u m * v r)) +
              (u m * v r) * (u m * v r) := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (u m * v r) (u r * v m)]
          omega
        have h2 : (u r * v m) * (u r * v m) = (u r * u r) * (v m * v m) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (v m), Int.mul_comm (v m) (u r),
              Int.mul_assoc (u r), ← Int.mul_assoc]
        have h3 : (u m * v r) * (u m * v r) = (v r * v r) * (u m * u m) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (v r), Int.mul_comm (v r) (u m),
              Int.mul_assoc (u m), ← Int.mul_assoc, Int.mul_comm (u m * u m)]
        have h4 : (u r * v m) * (u m * v r) = (u r * v r) * (u m * v m) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (v m), Int.mul_comm (v m) (u m),
              Int.mul_assoc (u m), Int.mul_comm (v m) (v r), ← Int.mul_assoc (u m),
              Int.mul_comm (u m) (v r), Int.mul_assoc (v r), ← Int.mul_assoc]
        rw [h1, h2, h3, h4]
      rw [sumFin_congr m _ _ (fun r _ => hterm r)]
      have hrec : ∀ k,
          sumFin k (fun r => (u r * u r) * (v m * v m) - 2 * ((u r * v r) * (u m * v m)) +
              (v r * v r) * (u m * u m)) =
            sumFin k (fun r => u r * u r) * (v m * v m) -
              2 * (sumFin k (fun r => u r * v r) * (u m * v m)) +
              sumFin k (fun r => v r * v r) * (u m * u m) := by
        intro k
        induction k with
        | zero => simp [sumFin]
        | succ r ihr =>
          simp only [sumFin, ihr, Int.add_mul]
          omega
      exact hrec m
    have hLHS : (S_uv + u m * v m) * (S_uv + u m * v m) =
        S_uv * S_uv + 2 * (S_uv * (u m * v m)) + (u m * v m) * (u m * v m) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (u m * v m) S_uv]
      omega
    have hRHS : (S_uu + u m * u m) * (S_vv + v m * v m) =
        S_uu * S_vv + S_uu * (v m * v m) + S_vv * (u m * u m) + (u m * v m) * (u m * v m) := by
      have hmid : (u m * u m) * (v m * v m) = (u m * v m) * (u m * v m) := by
        rw [Int.mul_assoc, ← Int.mul_assoc (u m) (v m), Int.mul_comm (u m) (v m),
            Int.mul_assoc (v m), ← Int.mul_assoc, Int.mul_comm (v m) (u m)]
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (u m * u m) S_vv, hmid]
      omega
    have hGoal : (S_uv + u m * v m) * (S_uv + u m * v m) ≤ (S_uu + u m * u m) * (S_vv + v m * v m) := by
      have hih : S_uv * S_uv ≤ S_uu * S_vv := ih
      omega
    exact hGoal

/-! ### 2. Theorem T3a: Overcomplete Top-1 MoE Routing Margin Bound -/

/-- Exact dot-product linearity for perturbed token `x = alpha * wStar + e`. -/
theorem dotFin_linear_perturb (d : Nat) (w wStar e : Nat → Int) (alpha : Int) :
    dotFin d w (fun r => alpha * wStar r + e r) =
      alpha * dotFin d w wStar + dotFin d w e := by
  unfold dotFin
  have hcongr : sumFin d (fun r => w r * (alpha * wStar r + e r)) =
      sumFin d (fun r => alpha * (w r * wStar r) + w r * e r) :=
    sumFin_congr d _ _ (fun r _ => by
      rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm (w r) alpha, Int.mul_assoc])
  rw [hcongr, sumFin_add, sumFin_mul_left]

/-- Theorem T3a (`moe_top1_margin_bound`):
    Let router keys `wStar, wj` have squared norm `scaleSq = S * S` (`S > 0`),
    positive coherence `dotFin d wj wStar <= sPlus`, and token `x = alpha * wStar + e`
    with `alpha >= 0` and perturbation `normSqFin d e <= eta * eta` (`eta >= 0`).
    Then the Top-1 routing margin satisfies:
      `dotFin d wStar x - dotFin d wj x >= alpha * (S * S - sPlus) - 2 * (eta * S)`. -/
theorem moe_top1_margin_bound
    (d : Nat) (wStar wj e : Nat → Int) (S sPlus alpha eta : Int)
    (hSPos : 0 < S) (hAlphaNonneg : 0 ≤ alpha) (hEtaNonneg : 0 ≤ eta)
    (hNormStar : normSqFin d wStar = S * S)
    (hNormJ : normSqFin d wj = S * S)
    (hCoh : dotFin d wj wStar ≤ sPlus)
    (hPerturb : normSqFin d e ≤ eta * eta) :
    alpha * (S * S - sPlus) - 2 * (eta * S) ≤
      dotFin d wStar (fun r => alpha * wStar r + e r) -
      dotFin d wj (fun r => alpha * wStar r + e r) := by
  rw [dotFin_linear_perturb, dotFin_linear_perturb]
  have hSelf : dotFin d wStar wStar = S * S := hNormStar
  rw [hSelf]
  have hCS1 : dotFin d wStar e * dotFin d wStar e ≤ (eta * S) * (eta * S) := by
    have hcs := cauchy_schwarz_fin d wStar e
    rw [hNormStar] at hcs
    have hmul := int_mul_le_mul_left_nonneg (int_sq_nonneg S) hPerturb
    have hre : (S * S) * (eta * eta) = (eta * S) * (eta * S) := by
      rw [Int.mul_comm (S * S), Int.mul_assoc, ← Int.mul_assoc eta S,
          Int.mul_comm eta S, Int.mul_assoc S, ← Int.mul_assoc, Int.mul_comm S eta]
    omega
  have hCS2 : dotFin d wj e * dotFin d wj e ≤ (eta * S) * (eta * S) := by
    have hcs := cauchy_schwarz_fin d wj e
    rw [hNormJ] at hcs
    have hmul := int_mul_le_mul_left_nonneg (int_sq_nonneg S) hPerturb
    have hre : (S * S) * (eta * eta) = (eta * S) * (eta * S) := by
      rw [Int.mul_comm (S * S), Int.mul_assoc, ← Int.mul_assoc eta S,
          Int.mul_comm eta S, Int.mul_assoc S, ← Int.mul_assoc, Int.mul_comm S eta]
    omega
  have hBound1 := abs_le_of_sq_le (Int.mul_nonneg hEtaNonneg (by omega)) hCS1
  have hBound2 := abs_le_of_sq_le (Int.mul_nonneg hEtaNonneg (by omega)) hCS2
  have hSig : alpha * sPlus ≥ alpha * dotFin d wj wStar :=
    int_mul_le_mul_left_nonneg hAlphaNonneg hCoh
  rw [Int.mul_sub]
  omega

/-- Strict Top-1 routing correctness corollary: whenever `2 * (eta * S) < alpha * (S * S - sPlus)`,
    expert `i*` strictly wins over every competing expert `j != i*`. -/
theorem moe_top1_exact_routing
    (d : Nat) (wStar wj e : Nat → Int) (S sPlus alpha eta : Int)
    (hSPos : 0 < S) (hAlphaNonneg : 0 ≤ alpha) (hEtaNonneg : 0 ≤ eta)
    (hNormStar : normSqFin d wStar = S * S)
    (hNormJ : normSqFin d wj = S * S)
    (hCoh : dotFin d wj wStar ≤ sPlus)
    (hPerturb : normSqFin d e ≤ eta * eta)
    (hMarginPos : 2 * (eta * S) < alpha * (S * S - sPlus)) :
    dotFin d wj (fun r => alpha * wStar r + e r) <
      dotFin d wStar (fun r => alpha * wStar r + e r) := by
  have hm := moe_top1_margin_bound d wStar wj e S sPlus alpha eta
    hSPos hAlphaNonneg hEtaNonneg hNormStar hNormJ hCoh hPerturb
  omega

/-! ### 3. Theorem T3b: Tempered Covariance-Warped Coherence Distortion Bound -/

/-- Weighted inner product `<W u, W v> = sum_{r=0}^{d-1} wSq(r) * u(r) * v(r)`
    in the eigenbasis of `Sigma` where `wSq(r) = lambda_r^gamma`. -/
def dotWeighted (d : Nat) (wSq u v : Nat → Int) : Int :=
  sumFin d (fun r => wSq r * (u r * v r))

def normSqWeighted (d : Nat) (wSq u : Nat → Int) : Int :=
  dotWeighted d wSq u u

theorem normSqWeighted_bounds
    (d : Nat) (wSq u : Nat → Int) (wMinSq wMaxSq : Int)
    (hSpec : ∀ r, r < d → wMinSq ≤ wSq r ∧ wSq r ≤ wMaxSq) :
    wMinSq * normSqFin d u ≤ normSqWeighted d wSq u ∧
    normSqWeighted d wSq u ≤ wMaxSq * normSqFin d u := by
  unfold normSqWeighted dotWeighted normSqFin dotFin
  rw [← sumFin_mul_left, ← sumFin_mul_left]
  constructor
  · apply sumFin_le
    intro r hr
    exact int_mul_le_mul_right_nonneg (hSpec r hr).1 (int_sq_nonneg (u r))
  · apply sumFin_le
    intro r hr
    exact int_mul_le_mul_right_nonneg (hSpec r hr).2 (int_sq_nonneg (u r))

/-- Midpoint deviation bound:
    `|2 * dotWeighted wSq u v - (wMaxSq + wMinSq) * dot u v| <= (wMaxSq - wMinSq) * S`
    for all vectors `u, v` with `normSq u = normSq v = S`. -/
theorem weighted_dot_midpoint_deviation
    (d : Nat) (wSq u v : Nat → Int) (wMinSq wMaxSq S : Int)
    (hSNonneg : 0 ≤ S)
    (hMinLeMax : wMinSq ≤ wMaxSq)
    (hNormU : normSqFin d u = S)
    (hNormV : normSqFin d v = S)
    (hSpec : ∀ r, r < d → wMinSq ≤ wSq r ∧ wSq r ≤ wMaxSq) :
    -((wMaxSq - wMinSq) * S) ≤ 2 * dotWeighted d wSq u v - (wMaxSq + wMinSq) * dotFin d u v ∧
    2 * dotWeighted d wSq u v - (wMaxSq + wMinSq) * dotFin d u v ≤ (wMaxSq - wMinSq) * S := by
  let a : Nat → Int := fun r => (2 * wSq r - (wMaxSq + wMinSq)) * u r
  have hDiffEq :
      2 * dotWeighted d wSq u v - (wMaxSq + wMinSq) * dotFin d u v = dotFin d a v := by
    unfold dotWeighted dotFin
    rw [← sumFin_mul_left, ← sumFin_mul_left, ← sumFin_sub]
    apply sumFin_congr
    intro r _
    dsimp only [a]
    rw [Int.sub_mul, Int.sub_mul, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
  rw [hDiffEq]
  have hNormA : normSqFin d a ≤ (wMaxSq - wMinSq) * (wMaxSq - wMinSq) * S := by
    unfold normSqFin dotFin
    rw [← hNormU]
    unfold normSqFin dotFin
    rw [← sumFin_mul_left]
    apply sumFin_le
    intro r hr
    dsimp only [a]
    have hsp := hSpec r hr
    let c := 2 * wSq r - (wMaxSq + wMinSq)
    let delta := wMaxSq - wMinSq
    have hcBound : c * c ≤ delta * delta := by
      have h1 : 0 ≤ delta - c := by omega
      have h2 : 0 ≤ delta + c := by omega
      have hm := Int.mul_nonneg h1 h2
      have hexp : (delta - c) * (delta + c) = delta * delta - c * c := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm c delta]
        omega
      omega
    have hre : (c * u r) * (c * u r) = (c * c) * (u r * u r) := by
      rw [Int.mul_assoc, ← Int.mul_assoc (u r) c, Int.mul_comm (u r) c,
          Int.mul_assoc c, ← Int.mul_assoc]
    change (c * u r) * (c * u r) ≤ delta * delta * (u r * u r)
    rw [hre]
    exact int_mul_le_mul_right_nonneg hcBound (int_sq_nonneg (u r))
  have hCS := cauchy_schwarz_fin d a v
  rw [hNormV] at hCS
  have hSqBound : dotFin d a v * dotFin d a v ≤ ((wMaxSq - wMinSq) * S) * ((wMaxSq - wMinSq) * S) := by
    have hmul := int_mul_le_mul_right_nonneg hNormA hSNonneg
    have hre : (wMaxSq - wMinSq) * (wMaxSq - wMinSq) * S * S =
        ((wMaxSq - wMinSq) * S) * ((wMaxSq - wMinSq) * S) := by
      rw [Int.mul_assoc ((wMaxSq - wMinSq) * (wMaxSq - wMinSq)),
          Int.mul_assoc (wMaxSq - wMinSq) (wMaxSq - wMinSq),
          ← Int.mul_assoc (wMaxSq - wMinSq) S S,
          Int.mul_comm (wMaxSq - wMinSq) S,
          Int.mul_assoc S (wMaxSq - wMinSq) S,
          ← Int.mul_assoc (wMaxSq - wMinSq) S,
          Int.mul_comm S (wMaxSq - wMinSq)]
    omega
  exact abs_le_of_sq_le (Int.mul_nonneg (by omega) hSNonneg) hSqBound

/-- Theorem T3b (`tempered_sigma_warp_coherence_bound`):
    For unit-scaled vectors `u, v` (`normSq u = normSq v = S > 0`) warped by tempered
    covariance eigenvalues `0 < wMinSq <= lambda_r^gamma <= wMaxSq`, let `D >= 0` represent
    the warped norm product `D^2 = normSqWeighted wSq u * normSqWeighted wSq v`.
    Then `wMinSq * S <= D <= wMaxSq * S`, and the exact cleared coherence distortion satisfies:
      `wMinSq * |dotWeighted wSq u v * S - D * dot u v| <= (wMaxSq - wMinSq) * D * S`,
    equivalently `|<d_hat_i, d_hat_j> - <u_i, u_j>| <= (wMaxSq - wMinSq) / wMinSq = kappa(Sigma)^gamma - 1`. -/
theorem tempered_sigma_warp_coherence_bound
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
    wMinSq * (dotWeighted d wSq u v * S - D * dotFin d u v) ≤ (wMaxSq - wMinSq) * D * S := by
  have hBU := normSqWeighted_bounds d wSq u wMinSq wMaxSq hSpec
  have hBV := normSqWeighted_bounds d wSq v wMinSq wMaxSq hSpec
  rw [hNormU] at hBU
  rw [hNormV] at hBV
  -- Show wMinSq * S <= D <= wMaxSq * S from D^2 bounds
  have hDLo : wMinSq * S ≤ D := by
    have hnnU : 0 ≤ wMinSq * S := Int.mul_nonneg (by omega) (by omega)
    have hnnV : 0 ≤ normSqWeighted d wSq v := Int.le_trans hnnU hBV.1
    have hprod1 : (wMinSq * S) * (wMinSq * S) ≤ (wMinSq * S) * normSqWeighted d wSq v :=
      int_mul_le_mul_left_nonneg hnnU hBV.1
    have hprod2 : (wMinSq * S) * normSqWeighted d wSq v ≤
        normSqWeighted d wSq u * normSqWeighted d wSq v :=
      int_mul_le_mul_right_nonneg hBU.1 hnnV
    have hsq : (wMinSq * S) * (wMinSq * S) ≤ D * D := by omega
    exact (abs_le_of_sq_le hDNonneg hsq).2
  have hDHi : D ≤ wMaxSq * S := by
    have hnnU : 0 ≤ normSqWeighted d wSq u := Int.le_trans (Int.mul_nonneg (by omega) (by omega)) hBU.1
    have hnnM : 0 ≤ wMaxSq * S := Int.mul_nonneg (by omega) (by omega)
    have hprod1 : normSqWeighted d wSq u * normSqWeighted d wSq v ≤
        normSqWeighted d wSq u * (wMaxSq * S) :=
      int_mul_le_mul_left_nonneg hnnU hBV.2
    have hprod2 : normSqWeighted d wSq u * (wMaxSq * S) ≤ (wMaxSq * S) * (wMaxSq * S) :=
      int_mul_le_mul_right_nonneg hBU.2 hnnM
    have hsq : D * D ≤ (wMaxSq * S) * (wMaxSq * S) := by omega
    exact (abs_le_of_sq_le hnnM hsq).2
  -- Show |dotFin d u v| <= S by Cauchy-Schwarz
  have hDotBound : -S ≤ dotFin d u v ∧ dotFin d u v ≤ S := by
    have hcs := cauchy_schwarz_fin d u v
    rw [hNormU, hNormV] at hcs
    exact abs_le_of_sq_le (by omega) hcs
  -- Midpoint deviation of dotWeighted
  have hMid := weighted_dot_midpoint_deviation d wSq u v wMinSq wMaxSq S
    (by omega) hMinLeMax hNormU hNormV hSpec
  -- Bound |(wMaxSq + wMinSq) * S - 2 * D| * |dot u v| <= (wMaxSq - wMinSq) * S * S
  let errD := (wMaxSq + wMinSq) * S - 2 * D
  let delta := wMaxSq - wMinSq
  have herrDBound : -(delta * S) ≤ errD ∧ errD ≤ delta * S := by
    have h1 : 2 * (wMinSq * S) ≤ 2 * D := by omega
    have h2 : 2 * D ≤ 2 * (wMaxSq * S) := by omega
    have hadd : (wMaxSq + wMinSq) * S = wMaxSq * S + wMinSq * S := Int.add_mul ..
    have hsub : delta * S = wMaxSq * S - wMinSq * S := Int.sub_mul ..
    omega
  have herrDotBound : -(delta * S * S) ≤ errD * dotFin d u v ∧ errD * dotFin d u v ≤ delta * S * S := by
    have hsq1 : errD * errD ≤ (delta * S) * (delta * S) := by
      have h1 : 0 ≤ delta * S - errD := by omega
      have h2 : 0 ≤ delta * S + errD := by omega
      have hm := Int.mul_nonneg h1 h2
      have hexp : (delta * S - errD) * (delta * S + errD) = (delta * S) * (delta * S) - errD * errD := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm errD (delta * S)]
        omega
      omega
    have hsq2 : dotFin d u v * dotFin d u v ≤ S * S := by
      have hcs := cauchy_schwarz_fin d u v
      rw [hNormU, hNormV] at hcs
      exact hcs
    have hprod1 : errD * errD * (dotFin d u v * dotFin d u v) ≤ errD * errD * (S * S) :=
      int_mul_le_mul_left_nonneg (int_sq_nonneg errD) hsq2
    have hprod2 : errD * errD * (S * S) ≤ (delta * S) * (delta * S) * (S * S) :=
      int_mul_le_mul_right_nonneg hsq1 (int_sq_nonneg S)
    have hreL : (errD * dotFin d u v) * (errD * dotFin d u v) =
        errD * errD * (dotFin d u v * dotFin d u v) := by
      rw [Int.mul_assoc, ← Int.mul_assoc (dotFin d u v) errD, Int.mul_comm (dotFin d u v) errD,
          Int.mul_assoc errD, ← Int.mul_assoc]
    have hreR : (delta * S * S) * (delta * S * S) = (delta * S) * (delta * S) * (S * S) := by
      rw [Int.mul_assoc, ← Int.mul_assoc S (delta * S), Int.mul_comm S (delta * S),
          Int.mul_assoc (delta * S), ← Int.mul_assoc]
    have hsqTot : (errD * dotFin d u v) * (errD * dotFin d u v) ≤
        (delta * S * S) * (delta * S * S) := by omega
    exact abs_le_of_sq_le (Int.mul_nonneg (Int.mul_nonneg (by omega) (by omega)) (by omega)) hsqTot
  -- Multiply hMid by S > 0 and combine:
  -- 2 * (dotWeighted * S - D * dot) = (2 * dotWeighted - (wMaxSq + wMinSq) * dot) * S + errD * dot
  have hMidS1 : -(delta * S * S) ≤ (2 * dotWeighted d wSq u v - (wMaxSq + wMinSq) * dotFin d u v) * S := by
    have h := int_mul_le_mul_right_nonneg hMid.1 (by omega : 0 ≤ S)
    rw [Int.neg_mul] at h
    exact h
  have hMidS2 : (2 * dotWeighted d wSq u v - (wMaxSq + wMinSq) * dotFin d u v) * S ≤ delta * S * S :=
    int_mul_le_mul_right_nonneg hMid.2 (by omega : 0 ≤ S)
  have hSplitEq :
      2 * (dotWeighted d wSq u v * S - D * dotFin d u v) =
        (2 * dotWeighted d wSq u v - (wMaxSq + wMinSq) * dotFin d u v) * S +
        errD * dotFin d u v := by
    dsimp only [errD]
    rw [Int.sub_mul, Int.sub_mul, Int.mul_sub]
    have h1 : 2 * (dotWeighted d wSq u v * S) = 2 * dotWeighted d wSq u v * S := by
      rw [Int.mul_assoc]
    have h2 : (wMaxSq + wMinSq) * dotFin d u v * S = (wMaxSq + wMinSq) * S * dotFin d u v := by
      rw [Int.mul_assoc, Int.mul_comm (dotFin d u v) S, ← Int.mul_assoc]
    have h3 : 2 * (D * dotFin d u v) = 2 * D * dotFin d u v := by
      rw [Int.mul_assoc]
    omega
  have hCore1 : -(delta * S * S) ≤ dotWeighted d wSq u v * S - D * dotFin d u v := by omega
  have hCore2 : dotWeighted d wSq u v * S - D * dotFin d u v ≤ delta * S * S := by omega
  -- Multiply by wMinSq > 0 and use wMinSq * S <= D => wMinSq * (delta * S * S) <= delta * D * S
  have hStep : wMinSq * (delta * S * S) ≤ delta * D * S := by
    have h1 : delta * (wMinSq * S) ≤ delta * D := int_mul_le_mul_left_nonneg (by omega) hDLo
    have h2 : delta * (wMinSq * S) * S ≤ delta * D * S := int_mul_le_mul_right_nonneg h1 (by omega)
    have hre : wMinSq * (delta * S * S) = delta * (wMinSq * S) * S := by
      rw [← Int.mul_assoc wMinSq (delta * S), ← Int.mul_assoc wMinSq delta,
          Int.mul_comm wMinSq delta, Int.mul_assoc delta wMinSq S]
    omega
  have hFin1 : -(wMinSq * (delta * S * S)) ≤ wMinSq * (dotWeighted d wSq u v * S - D * dotFin d u v) := by
    have h := int_mul_le_mul_left_nonneg (by omega : 0 ≤ wMinSq) hCore1
    rw [Int.mul_neg] at h
    exact h
  have hFin2 : wMinSq * (dotWeighted d wSq u v * S - D * dotFin d u v) ≤ wMinSq * (delta * S * S) :=
    int_mul_le_mul_left_nonneg (by omega : 0 ≤ wMinSq) hCore2
  dsimp only [delta] at hStep hFin1 hFin2
  exact ⟨by omega, by omega⟩

/-- Exact zero-distortion convergence corollary as `gamma -> 0` (`wMaxSq = wMinSq`):
    warped inner product equals unwarped inner product identically. -/
theorem tempered_sigma_warp_gamma_zero
    (d : Nat) (wSq u v : Nat → Int) (w0 S D : Int)
    (hMinPos : 0 < w0) (hSPos : 0 < S) (hDNonneg : 0 ≤ D)
    (hNormU : normSqFin d u = S) (hNormV : normSqFin d v = S)
    (hConst : ∀ r, r < d → w0 ≤ wSq r ∧ wSq r ≤ w0)
    (hDSq : D * D = normSqWeighted d wSq u * normSqWeighted d wSq v) :
    dotWeighted d wSq u v * S = D * dotFin d u v := by
  have hb := tempered_sigma_warp_coherence_bound d wSq u v w0 w0 S D
    hMinPos (Int.le_refl w0) hSPos hDNonneg hNormU hNormV hConst hDSq
  simp only [Int.sub_self, Int.zero_mul, Int.neg_zero] at hb
  have hzero : w0 * (dotWeighted d wSq u v * S - D * dotFin d u v) = 0 := by omega
  have h1 : w0 * (dotWeighted d wSq u v * S - D * dotFin d u v) ≤ w0 * 0 := by omega
  have h2 : w0 * 0 ≤ w0 * (dotWeighted d wSq u v * S - D * dotFin d u v) := by omega
  have hc1 : dotWeighted d wSq u v * S - D * dotFin d u v ≤ 0 := by
    if hle : dotWeighted d wSq u v * S - D * dotFin d u v ≤ 0 then exact hle
    else
      have hp := Int.mul_pos hMinPos (by omega : 0 < dotWeighted d wSq u v * S - D * dotFin d u v)
      omega
  have hc2 : 0 ≤ dotWeighted d wSq u v * S - D * dotFin d u v := by
    if hle : 0 ≤ dotWeighted d wSq u v * S - D * dotFin d u v then exact hle
    else
      have hp := Int.mul_pos hMinPos (by omega : 0 < -(dotWeighted d wSq u v * S - D * dotFin d u v))
      rw [Int.mul_neg] at hp
      omega
  omega

/-- Sharpness Witness (`d = 2`): for orthogonal `u = (1, 1), v = (1, -1)` warped by
    `wSq = (K, 1)`, the warped cosine equals `(K - 1) / (K + 1)`, proving the distortion
    ceiling MUST depend on `kappa(Sigma)^gamma = K`. -/
theorem tempered_sigma_warp_sharpness_2d (K : Int) :
    let u : Nat → Int := fun r => if r = 0 then 1 else 1
    let v : Nat → Int := fun r => if r = 0 then 1 else -1
    let wSq : Nat → Int := fun r => if r = 0 then K else 1
    dotFin 2 u v = 0 ∧
    normSqWeighted 2 wSq u = K + 1 ∧
    normSqWeighted 2 wSq v = K + 1 ∧
    dotWeighted 2 wSq u v = K - 1 := by
  simp [dotFin, normSqWeighted, dotWeighted, sumFin]
  omega

#print axioms cauchy_schwarz_fin
#print axioms moe_top1_margin_bound
#print axioms moe_top1_exact_routing
#print axioms tempered_sigma_warp_coherence_bound
#print axioms tempered_sigma_warp_gamma_zero
#print axioms tempered_sigma_warp_sharpness_2d

end ReLUCone.SigmaConeAndRouterBounds

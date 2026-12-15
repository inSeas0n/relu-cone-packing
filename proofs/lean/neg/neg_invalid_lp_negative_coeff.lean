/-
  NEGATIVE CONTROL 3 (MUST FAIL WITH rc = 1):
  Violates condition (A2) of Theorem T2a by supplying a negative Gegenbauer coefficient f_1 = -2 < 0.
-/

def invalidGegCoeffs : List Int := [1, -2, 7]

theorem neg_false_invalid_lp_negative_coeff :
    invalidGegCoeffs.all (fun c => 0 ≤ c) = true := by
  decide

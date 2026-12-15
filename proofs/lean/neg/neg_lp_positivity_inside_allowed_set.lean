/-
  NEGATIVE CONTROL 4 (MUST FAIL WITH rc = 1):
  Violates condition (A1) of Theorem T2a: polynomial f(t) = 1 + t^2 is strictly positive
  at t = 0 in the allowed set X_{-17/20, -1/2, 1/4}.
-/

def invalidPolyAtZero : Int := 1 + 0 * 0

theorem neg_false_lp_positivity_inside_allowed_set :
    invalidPolyAtZero ≤ 0 := by
  decide

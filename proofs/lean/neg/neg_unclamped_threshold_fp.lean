/-
  NEGATIVE CONTROL 5 (MUST FAIL WITH rc = 1):
  Sets threshold tau = k * aMax * sPlus (violating strict `< tau` in T1a) and falsely
  claims zero false positives on an inactive atom achieving the boundary response.
-/

def kSparse : Int := 3
def aMaxVal : Int := 12
def sPlusVal : Int := 2
def tauUnclamped : Int := kSparse * aMaxVal * sPlusVal
def inactiveResp : Int := 12 * 2 + 12 * 2 + 12 * 2

theorem neg_false_unclamped_threshold_fp :
    inactiveResp < tauUnclamped := by
  decide

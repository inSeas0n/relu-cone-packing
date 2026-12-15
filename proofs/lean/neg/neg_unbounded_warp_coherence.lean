/-
  NEGATIVE CONTROL 6 (MUST FAIL WITH rc = 1):
  Falsely claims arbitrary ill-conditioned Sigma^{gamma/2} (kappa^gamma = 100) preserves
  orthogonality within a kappa-independent distortion cap <= 1/2.
  Refuted by u = (1, 1), v = (1, -1) where warped cosine is 99/101 > 1/2.
-/

def warpedDotK100 : Int := 100 * 1 * 1 + 1 * 1 * (-1)
def warpedNormK100 : Int := 100 * 1 * 1 + 1 * 1 * 1

theorem neg_false_unbounded_warp_coherence :
    2 * warpedDotK100 ≤ warpedNormK100 := by
  decide

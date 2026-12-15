/-
  NEGATIVE CONTROL 1 (MUST FAIL WITH rc = 1):
  Falsely claims that a spherical code with s^+ = 0 in d = 8 must obey the symmetric
  orthonormal ceiling N <= 8. Refuted by the 16-vector Cross-Polytope in R^8.
-/

def crossPoly8 (i r : Nat) : Int :=
  if i < 8 then (if r == i then 1 else 0) else (if r == i - 8 then -1 else 0)

def dot8 (i j : Nat) : Int :=
  (List.range 8).foldl (fun acc r => acc + crossPoly8 i r * crossPoly8 j r) 0

def allCrossPoly8Valid : Bool :=
  (List.range 16).all (fun i =>
    dot8 i i == 1 &&
    (List.range 16).all (fun j => (i == j) || (dot8 i j ≤ 0)))

theorem neg_false_symmetric_beats_asymmetric :
    allCrossPoly8Valid = true ∧ (16 : Nat) ≤ 8 := by
  decide

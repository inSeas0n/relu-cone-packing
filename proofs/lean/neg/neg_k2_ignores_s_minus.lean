/-
  NEGATIVE CONTROL 2 (MUST FAIL WITH rc = 1):
  Falsely claims k = 2 JumpReLU recovery holds when s^- = 1 (antipodal pair ip = -1)
  without a Mutex constraint. Refuted by exact antipodal cancellation: a_0 * 1 + a_1 * (-1) = 0 < tau.
-/

def ipAntipodal (i j : Nat) : Int :=
  if i == j then 100 else -100

def respAntipodal (i : Nat) : Int :=
  10 * ipAntipodal i 0 + 10 * ipAntipodal i 1

theorem neg_false_k2_ignores_s_minus :
    (500 : Int) ≤ respAntipodal 0 := by
  decide

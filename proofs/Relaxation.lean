import Std

namespace Sim.Relaxation

structure System (n : Nat) where
  projected : Bool
  interior : Fin n → Bool
  zeroWeight : Fin n → Bool
  shellZero : ∀ i, projected → interior i = false → zeroWeight i

variable {n : Nat}

def guarded (s : System n) (i : Fin n) : Bool :=
  !s.interior i || s.zeroWeight i

def cached (s : System n) (i : Fin n) : Bool :=
  (!s.projected && !s.interior i) || s.zeroWeight i

theorem sameGuards (s : System n) : cached s = guarded s := by
  funext i
  cases projected : s.projected with
  | false => simp [cached, guarded, projected]
  | true =>
    cases inside : s.interior i with
    | true => simp [cached, guarded, inside]
    | false => simp [cached, guarded, s.shellZero i projected inside]

structure Cell where
  pressure : UInt32
  rounding : UInt32

abbrev State (n : Nat) := Fin n → Cell

def sweep (skip : Fin n → Bool) (update : State n → Fin n → Cell) (current : State n) : State n :=
  fun i => if skip i then current i else update current i

theorem sameSweeps (s : System n) (update : State n → Fin n → Cell) (k : Nat) (initial : State n) :
    Nat.repeat (sweep (cached s) update) k initial = Nat.repeat (sweep (guarded s) update) k initial := by
  rw [sameGuards]

theorem neighborBounds (s : System n) (i : Fin n) (active : cached s i = false)
    (base coord stride rem extent : Nat) (address : i.val = base + coord * stride + rem)
    (axis : s.interior i → 0 < coord ∧ coord + 1 < extent)
    (offset : rem < stride) (fits : base + extent * stride ≤ n) :
    base + stride ≤ i.val ∧ i.val + stride < base + extent * stride ∧ i.val + stride < n := by
  rw [sameGuards] at active
  simp [guarded] at active
  obtain ⟨lo, hi⟩ := axis active.1
  have lower := Nat.mul_le_mul_right stride (show 1 ≤ coord from lo)
  have upper := Nat.mul_le_mul_right stride (show coord + 1 + 1 ≤ extent from hi)
  rw [Nat.one_mul] at lower
  rw [Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.one_mul] at upper
  omega

end Sim.Relaxation

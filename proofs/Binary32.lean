import Std

namespace Sim.Binary32

def nearest (n d : Nat) : Nat :=
  let q := n / d
  if n % d * 2 < d then q else if n % d * 2 > d then q + 1 else q + q % 2

theorem nearestEven (n d : Nat) (pos : 0 < d) :
    let q := nearest n d
    2 * n ≤ 2 * (q * d) + d ∧ 2 * (q * d) ≤ 2 * n + d ∧
      (2 * (n % d) = d → q % 2 = 0) := by
  have split := Nat.mod_add_div n d
  rw [Nat.mul_comm d] at split
  have bound := Nat.mod_lt n pos
  have parity : n / d % 2 = 0 ∨ n / d % 2 = 1 := by omega
  unfold nearest
  dsimp
  split
  · omega
  split
  · rw [Nat.add_mul, Nat.one_mul]
    omega
  rcases parity with h | h <;> simp [h, Nat.add_mul] <;> omega

-- Finite binary32 numbers in units of 2^-149. The examples have no overflow.
def units (bits : Nat) : Int :=
  let e := bits / 2^23 % 256
  let m : Nat := bits % 2^23
  let v : Nat := if e = 0 then m else (2^23 + m) * 2^(e - 1)
  if bits < 2^31 then v else -(v : Int)

-- Round a value with extra fractional bits back to binary32 units.
def rounded (value : Int) (extra : Nat) : Int :=
  let shift := max extra (value.natAbs.log2 - 23)
  let result := nearest value.natAbs (2^shift) * 2^(shift - extra)
  if value < 0 then -(result : Int) else result

def mul (a b : Int) : Int := rounded (a * b) 149

def add (a b : Int) : Int := rounded (a + b) 0

end Sim.Binary32

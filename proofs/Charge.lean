import Binary32

namespace Sim.Charge

structure Arithmetic (α : Type) where
  bits : Nat → α
  mul : α → α → α
  add : α → α → α
  ofInt : Int → α
  toInt : α → Int
  minimum : α → α → α

def clamp (q : Int) : Int := max (-127) (min q 127)

private def factor (f : Arithmetic α) (dt : α) : α :=
  f.minimum (f.mul dt (f.bits 0x40400000)) (f.bits 0x3e2aaaab)

-- The caller supplies the tick duration, signed sum of conducting face differences and cell charge.
def diffuse (f : Arithmetic α) (dt : α) (delta q : Int) : Int :=
  let change := f.mul (factor f dt) (f.ofInt delta)
  clamp (f.toInt (f.add change (f.ofInt q)))

theorem storage (q : Int) : -127 ≤ clamp q ∧ clamp q ≤ 127 := by
  unfold clamp
  omega

-- The final integer conversion takes a rounded binary32 value in units of 2^-149.
def integer (v : Int) : Int :=
  let magnitude := Binary32.nearest v.natAbs (2^149)
  if v < 0 then -(magnitude : Int) else magnitude

theorem quantization (v : Int) :
    -2^148 ≤ integer v * 2^149 - v ∧ integer v * 2^149 - v ≤ 2^148 := by
  have h := Binary32.nearestEven v.natAbs (2^149) (by decide)
  dsimp at h
  unfold integer
  dsimp
  split <;> omega

theorem integerTie (v : Int) (tie : v.natAbs % 2^149 = 2^148) : integer v % 2 = 0 := by
  have even := (Binary32.nearestEven v.natAbs (2^149) (by decide)).2.2 (by omega)
  dsimp at even
  unfold integer
  dsimp
  split <;> omega

-- Sum conversion errors before clamping or material absorption. Each conversion costs at most half a charge.
theorem summedError (values : List Int) :
    let net := (values.map integer).sum * 2^149 - values.sum
    let total := (values.map fun v => (integer v * 2^149 - v).natAbs).sum
    net.natAbs ≤ total ∧ total ≤ values.length * 2^148 := by
  induction values with
  | nil => decide
  | cons v vs ih =>
    have h := quantization v
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    omega

-- Signed bytes and sums of six byte differences convert exactly to binary32.
def finite : Arithmetic Int where
  bits := Binary32.units
  mul := Binary32.mul
  add := Binary32.add
  ofInt q := q * 2^149
  toInt := integer
  minimum := min

-- A 0.05 second tick with metal at ±1 and one water neighbor at ∓9.
theorem bothSigns :
    let dt := finite.bits 0x3d4ccccd
    diffuse finite dt (-10) 1 = 0 ∧ diffuse finite dt 10 (-1) = 0 ∧
      diffuse finite dt 10 (-9) = -8 ∧ diffuse finite dt (-10) 9 = 8 := by decide +kernel

-- The explicit fused CPU replay changes the metal result before the material consumes the charge.
private def fused (dt delta q : Int) : Int :=
  let value := Binary32.rounded (factor finite dt * finite.ofInt delta + finite.ofInt q * 2^149) 149
  clamp (integer value)

theorem fusedChangesBoth :
    let dt := finite.bits 0x3d4ccccd
    fused dt (-10) 1 = -1 ∧ fused dt 10 (-1) = 1 ∧
      fused dt 10 (-9) = -8 ∧ fused dt (-10) 9 = 8 := by decide +kernel

end Sim.Charge

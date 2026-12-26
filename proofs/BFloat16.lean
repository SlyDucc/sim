import Std

namespace Sim.BFloat16

def roundMagnitude (bits : Nat) : Nat :=
  (bits + 0x7fff + bits / 65536 % 2) / 65536

theorem nearestEven (bits : Nat) :
    let rounded := roundMagnitude bits
    let restored := rounded * 65536
    bits ≤ restored + 32768 ∧ restored ≤ bits + 32768 ∧
      (bits % 65536 = 32768 → rounded % 2 = 0) := by
  unfold roundMagnitude
  dsimp
  have parity : bits / 65536 % 2 = 0 ∨ bits / 65536 % 2 = 1 := by omega
  rcases parity with h | h <;> rw [h] <;> omega

theorem finiteRange (bits : Nat) (finite : bits < 0x7f800000) :
    roundMagnitude bits ≤ 0x7f80 ∧ (roundMagnitude bits = 0x7f80 ↔ 0x7f7f8000 ≤ bits) := by
  unfold roundMagnitude
  omega

theorem subnormalRange (bits : Nat) (small : bits < 0x800000) :
    let restored := roundMagnitude bits * 65536
    restored ≤ 0x800000 ∧ (restored = 0 ↔ bits ≤ 32768) ∧
      (restored = 0x800000 ↔ 0x7f8000 ≤ bits) ∧
      bits ≤ restored + 32768 ∧ restored ≤ bits + 32768 := by
  have ⟨lo, hi, even⟩ := nearestEven bits
  dsimp
  omega

theorem normalRelativeError (bits : Nat) (normal : 0x800000 ≤ bits) (noOverflow : bits < 0x7f7f8000) :
    let implicitBit := 0x800000
    let base := bits / implicitBit * implicitBit
    let inputSignificand := implicitBit + (bits - base)
    let alignedOutputSignificand := implicitBit + (roundMagnitude bits * 65536 - base)
    implicitBit ≤ base ∧ roundMagnitude bits < 0x7f80 ∧
      base ≤ roundMagnitude bits * 65536 ∧ alignedOutputSignificand ≤ 2 * implicitBit ∧
      256 * (alignedOutputSignificand - inputSignificand) ≤ inputSignificand ∧
      256 * (inputSignificand - alignedOutputSignificand) ≤ inputSignificand := by
  have ⟨lo, hi, _⟩ := nearestEven bits
  have ⟨bound, overflow⟩ := finiteRange bits (by omega)
  dsimp
  omega

theorem roundTrip (bits : Nat) : roundMagnitude (bits * 65536) = bits := by
  unfold roundMagnitude
  omega

end Sim.BFloat16

import Charge

namespace Sim.Charge

-- Interpret the two rounded binary operators without relying on host floating-point arithmetic.
def binary (f : Arithmetic α) (op : String) (a b : α) : Option α :=
  match op with
  | "mul.rn.f32" => some (f.mul a b)
  | "add.rn.f32" => some (f.add a b)
  | _ => none

abbrev Row := List String

-- Tick duration, integer face sum and signed cell charge are inputs to the block.
-- Check the register links. The extractor rejects register redefinition and extra instructions.
def evaluate (rows : List Row) (f : Arithmetic α) (dt : α) (delta q : Int) : Option Int := do
  let [[scale, rate, _, "0f40400000"], ["cvt.rn.f32.s32", d, _], ["cvt.s16.s8", short, _],
        ["cvt.rn.f32.s16", base, sign], ["min.f32", factor, r, "0f3E2AAAAB"],
        [product, offset, x, y], [sum, value, z, b], ["cvt.rni.s32.f32", rounded, v],
        ["min.s32", limited, charge, "127"], ["max.s32", _, limit, "-127"]] := rows | none
  guard (rate == r && d == y && short == sign && base == b && x == factor &&
    z == offset && v == value && charge == rounded && limit == limited)
  let coeff ← binary f scale dt (f.bits 0x40400000)
  let change ← binary f product (f.minimum coeff (f.bits 0x3e2aaaab)) (f.ofInt delta)
  let result ← binary f sum change (f.ofInt q)
  return max (-127) (min (f.toInt result) 127)

end Sim.Charge

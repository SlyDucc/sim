import Binary32

namespace Sim.Thermal

open Sim.Binary32

-- The PTX check instantiates this signature with arbitrary operations, including
-- distinct rounded products and sums. The finite examples below use integer arithmetic.
structure Arithmetic (α : Type) where
  bits : Nat → α
  mul : α → α → α
  add : α → α → α
  sub : α → α → α
  le : α → α → Bool
  gt : α → α → Bool
  eq : α → α → Bool
  nan : α → Bool

structure Inputs (α : Type) where
  body : α
  cell : UInt16
  temp_comfort_lo : α
  temp_comfort_hi : α
  temp_harm_rate : α
  contact : α
  submerged : Bool
  oxygen : α
  energy : α
  max_energy : α
  health : α
  max_health : α
  drown_damage : α
  starve_damage : α
  heal_rate : α

variable {α : Type}

def clip (f : Arithmetic α) (value cap : α) : α :=
  if f.le value (f.bits 0) then f.bits 0 else if f.gt value cap then cap else value

-- The inputs are the live agent's values after contact and oxygen have been computed.
def settle (f : Arithmetic α) (x : Inputs α) : α × α × α × Bool :=
  let ambient := f.bits (x.cell.toNat * 65536)
  let temp := f.add (f.mul x.body (f.bits 0x3f59999a)) (f.mul ambient (f.bits 0x3e19999a))
  let cold := f.sub x.temp_comfort_lo temp
  let hot := f.sub temp x.temp_comfort_hi
  let worst := if f.nan cold then cold else if f.gt cold hot then cold else hot
  let excess := if f.le worst (f.bits 0) then f.bits 0 else worst
  let harm := f.add x.contact (f.mul x.temp_harm_rate excess)
  let harm := if x.submerged then
    if f.le x.oxygen (f.bits 0) then f.add x.drown_damage harm else harm
    else harm
  let harm := if !f.le x.energy (f.bits 0) then harm else f.add x.starve_damage harm
  let rested := f.gt x.energy (f.mul x.max_energy (f.bits 0x3f000000))
  let heal := if f.eq harm (f.bits 0) then (if rested then x.heal_rate else f.bits 0) else f.bits 0
  let health := clip f (f.add heal (f.sub x.health harm)) x.max_health
  (temp, health, clip f x.energy x.max_energy, f.gt health (f.bits 0))

def finite : Arithmetic Int where
  bits := units
  mul := Binary32.mul
  add := Binary32.add
  sub a b := rounded (a - b) 0
  le a b := decide (a ≤ b)
  gt a b := decide (a > b)
  eq a b := a == b
  nan _ := false

private def initial : Inputs Int where
  body := units 0x41880000  -- 17°C
  cell := 0xc27c            -- −63°C
  temp_comfort_lo := units 0x40a00000
  temp_comfort_hi := units 0x42340000
  temp_harm_rate := units 0x3e4ccccd
  contact := 0
  submerged := false
  oxygen := units 0x3f800000
  energy := units 0x42c80000
  max_energy := units 0x43160000
  health := units 0x42b40000
  max_health := units 0x42c80000
  drown_damage := units 0x40a00000
  starve_damage := units 0x40800000
  heal_rate := units 0x3f000000

theorem comfort :
    settle finite initial = (units 0x40a00000, units 0x42b50000, initial.energy, true) := by decide +kernel

theorem justCold :
    let cold := settle finite { initial with body := units 0x41a00000, cell := 0xc2c8 }
    let next := settle finite { initial with body := cold.1, health := cold.2.1, cell := 0x41b0 }
    next.1 = units 0x409fffff ∧ next.2.1 = cold.2.1 := by decide +kernel

theorem lethal :
    let hot := { initial with body := units 0x42840000, cell := 0x4284, contact := units 0x40a00000,
                              health := units 0x41133334 }
    settle finite hot = (hot.body, 0, hot.energy, false) := by decide +kernel

-- A single rounding after multiplication and addition changes both decisions.
private def fused (a b c : Int) : Int := rounded (a * b + c * 2^149) 149

theorem fusedThresholds :
    let absorbed := finite.mul (units (initial.cell.toNat * 65536)) (units 0x3e19999a)
    let temp := fused initial.body (units 0x3f59999a) absorbed
    let excess := finite.sub (units 0x42840000) initial.temp_comfort_hi
    let damage := fused initial.temp_harm_rate excess (units 0x40a00000)
    temp = units 0x409fffff ∧ temp < initial.temp_comfort_lo ∧
    damage = units 0x41133333 ∧ damage < units 0x41133334 := by decide +kernel

end Sim.Thermal

import Swaps

namespace Sim.Blocks

open Sim.Transport

private def pair {m n : Nat} (row : Fin m) (col : Fin n) : Fin (m * n) :=
  ⟨row.val * n + col.val, by
    have bound := Nat.mul_le_mul_right n (show row.val + 1 ≤ m from row.isLt)
    rw [Nat.add_mul, Nat.one_mul] at bound
    omega⟩

private def unpair {m n : Nat} (i : Fin (m * n)) : Fin m × Fin n :=
  let width := Nat.pos_of_mul_pos_left i.pos
  (⟨i.val / n, (Nat.div_lt_iff_lt_mul width).mpr i.isLt⟩, ⟨i.val % n, Nat.mod_lt _ width⟩)

private theorem unpair_pair {m n : Nat} (row : Fin m) (col : Fin n) :
    unpair (pair row col) = (row, col) := by
  apply Prod.ext <;> apply Fin.ext <;> simp only [pair, unpair]
  · rw [Nat.mul_comm, Nat.mul_add_div col.pos, Nat.div_eq_of_lt col.isLt, Nat.add_zero]
  · rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt col.isLt]

private theorem pair_unpair {m n : Nat} (i : Fin (m * n)) :
    pair (unpair i).1 (unpair i).2 = i := by
  apply Fin.ext
  simp only [pair, unpair]
  rw [Nat.mul_comm, Nat.div_add_mod]

variable {x y z : Nat}

abbrev Coordinates (x y z : Nat) := Fin x × Fin y × Fin z

def index (v : Coordinates x y z) : Fin (x * y * z) := pair (pair v.1 v.2.1) v.2.2

def coordinates (i : Fin (x * y * z)) : Coordinates x y z :=
  let (xy, c) := unpair i
  let (a, b) := unpair xy
  (a, b, c)

theorem coordinates_index (v : Coordinates x y z) : coordinates (index v) = v := by
  simp [index, coordinates, unpair_pair]

theorem index_coordinates (i : Fin (x * y * z)) : index (coordinates i) = i := by
  simp [index, coordinates, pair_unpair]

def axisSite {n : Nat} (phase : Fin 2) (block : Fin n) (corner : Fin 2) : Fin (2 * n) :=
  let base := 2 * block.val + phase.val
  ⟨if corner.val = 0 then base else if base + 1 < 2 * n then base + 1 else 0, by repeat' first | omega | split⟩

def axisOwner {n : Nat} (phase : Fin 2) (i : Fin (2 * n)) : Fin n × Fin 2 :=
  let raw := if i.val < phase.val then 2 * n - 1 else i.val - phase.val
  (⟨raw / 2, by dsimp [raw]; split <;> omega⟩, ⟨raw % 2, by omega⟩)

theorem axis_owner_site {n : Nat} (phase : Fin 2) (b : Fin n) (c : Fin 2) :
    axisOwner phase (axisSite phase b c) = (b, c) := by
  apply Prod.ext <;> apply Fin.ext <;> simp only [axisOwner, axisSite]
  all_goals repeat' first | omega | split

theorem axis_site_owner {n : Nat} (phase : Fin 2) (i : Fin (2 * n)) :
    axisSite phase (axisOwner phase i).1 (axisOwner phase i).2 = i := by
  apply Fin.ext
  simp only [axisSite, axisOwner]
  repeat' first | omega | split

abbrev BlockIndex (x y z : Nat) := Fin (x * y * z)

abbrev SiteIndex (x y z : Nat) := Fin (2 * x * (2 * y) * (2 * z))

def bits (c : Corner) : Coordinates 2 2 2 := coordinates c

def shift (phase : Fin 8) : Coordinates 2 2 2 :=
  let v := bits phase
  (v.2.2, v.2.1, v.1)

theorem corner_bits : ∀ i : Corner,
    ((bits i).1.val, (bits i).2.1.val, (bits i).2.2.val) =
    ((i.val >>> 2) &&& 1, (i.val >>> 1) &&& 1, i.val &&& 1) := by decide

theorem phase_bits : ∀ i : Fin 8,
    ((shift i).1.val, (shift i).2.1.val, (shift i).2.2.val) =
    (i.val &&& 1, (i.val >>> 1) &&& 1, (i.val >>> 2) &&& 1) := by decide

def site (phase : Fin 8) (address : BlockIndex x y z × Corner) : SiteIndex x y z :=
  let (a, b, c) := coordinates address.1
  let (u, v, w) := bits address.2
  let (p, q, r) := shift phase
  index (axisSite p a u, axisSite q b v, axisSite r c w)

def owner (phase : Fin 8) (i : SiteIndex x y z) : BlockIndex x y z × Corner :=
  let (a, b, c) := coordinates i
  let (p, q, r) := shift phase
  let (blockX, u) := axisOwner p a
  let (blockY, v) := axisOwner q b
  let (blockZ, w) := axisOwner r c
  (index (blockX, blockY, blockZ), index (u, v, w))

theorem owner_site (phase : Fin 8) (address : BlockIndex x y z × Corner) :
    owner phase (site phase address) = address := by
  simp only [owner, site, bits, coordinates_index, axis_owner_site]
  exact Prod.ext (index_coordinates address.1) (index_coordinates (x := 2) (y := 2) (z := 2) address.2)

theorem site_owner (phase : Fin 8) (i : SiteIndex x y z) : site phase (owner phase i) = i := by
  simp only [site, owner, bits, coordinates_index, axis_site_owner]
  exact index_coordinates i

theorem block_count (x y z : Nat) : 2 * x * (2 * y) * (2 * z) / 8 = x * y * z := by
  have h : 2 * x * (2 * y) * (2 * z) = x * y * z * (2 * 2 * 2) := by ac_rfl
  rw [h, Nat.mul_div_cancel _ (by decide)]

def movement (phase : Fin 8) (locked : BlockIndex x y z → Corner → Bool)
    (proposals : BlockIndex x y z → List (Corner × Corner)) : Phase (2 * x * (2 * y) * (2 * z)) where
  blocks := x * y * z
  owner := owner phase
  site := site phase
  owner_site := owner_site phase
  site_owner := site_owner phase
  locked := locked
  proposals := proposals

def orient (flip : Bool) (i : Corner) : Corner :=
  if flip then ⟨i.val ^^^ 5, (show ∀ i : Corner, i.val ^^^ 5 < 8 by decide) i⟩ else i

theorem orient_twice : ∀ flip i, orient flip (orient flip i) = i := by decide

variable (phase : Fin 8) (flip : BlockIndex x y z → Bool)

def visits (order : List (BlockIndex x y z)) : List (SiteIndex x y z) :=
  order.flatMap fun b => (List.finRange 8).map fun i => site phase (b, orient (flip b) i)

theorem visits_once (order : List (BlockIndex x y z)) (all : order.Perm (List.finRange _)) :
    (visits phase flip order).Perm (List.finRange _) := by
  have distinct : (visits phase flip order).Nodup := by
    apply List.pairwise_flatMap.mpr
    constructor
    · intro b _
      apply List.Pairwise.map _ _ (List.nodup_finRange 8)
      intro i j ne eq
      apply ne
      have same := congrArg (fun s => orient (flip b) (owner phase s).2) eq
      simpa only [owner_site, orient_twice] using same
    · apply List.Pairwise.imp _ (all.nodup_iff.mpr (List.nodup_finRange _))
      intro a b ne s hs t ht eq
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp hs
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp ht
      apply ne
      simpa only [owner_site] using congrArg (fun u => (owner phase u).1) eq
  apply (List.perm_ext_iff_of_nodup distinct (List.nodup_finRange _)).mpr
  intro i
  refine ⟨fun _ => List.mem_finRange i, fun _ => ?_⟩
  let b := (owner phase i).1
  let c := (owner phase i).2
  apply List.mem_flatMap.mpr
  refine ⟨b, all.mem_iff.mpr (List.mem_finRange b), List.mem_map.mpr ?_⟩
  refine ⟨orient (flip b) c, List.mem_finRange _, ?_⟩
  rw [orient_twice]
  exact site_owner phase i

theorem movement_conserves (locked : BlockIndex x y z → Corner → Bool)
    (proposals : BlockIndex x y z → List (Corner × Corner)) (order : List (BlockIndex x y z))
    (all : order.Perm (List.finRange _)) {Parcel : Type} (w : SiteIndex x y z → Parcel) :
    (parcels ((visits phase flip order).foldl (movement phase locked proposals).exchange w)).Perm (parcels w) :=
  (movement phase locked proposals).exchange_conserves _ (visits_once phase flip order all) w

end Sim.Blocks

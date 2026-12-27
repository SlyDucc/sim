import Std

namespace Sim.Launch

def index (block threads lane : Nat) : Nat := (block * threads + lane) % 2^32

def tail (i width : Nat) : Bool := decide (width ≤ i)

def flat (rows width count : Nat) : Bool := decide (rows < 2) && decide (width ≠ count)

def blocks (width threads : Nat) : Nat := 1 + (width - 1) / threads

variable {width threads block lane worlds count : Nat}

theorem blocks_cover (nonempty : 0 < width) (positive : 0 < threads) :
    blocks width threads ≤ width ∧ width ≤ blocks width threads * threads ∧
    blocks width threads * threads < width + threads := by
  have lower := Nat.lt_mul_div_succ (width - 1) positive
  rw [Nat.mul_comm, Nat.add_mul, Nat.one_mul] at lower
  have upper := Nat.div_mul_le_self (width - 1) threads
  have size := Nat.div_le_self (width - 1) threads
  rw [blocks, Nat.add_mul, Nat.one_mul]
  omega

theorem index_no_wrap (nonempty : 0 < width) (fits : width ≤ 2^31 - 1) (limit : threads ≤ 1024)
    (bx : block < blocks width threads) (tx : lane < threads) :
    index block threads lane = block * threads + lane := by
  have positive : 0 < threads := by omega
  have bound := (blocks_cover nonempty positive).2.2
  have finish := Nat.mul_le_mul_right threads (show block + 1 ≤ blocks width threads from bx)
  rw [Nat.add_mul, Nat.one_mul] at finish
  exact Nat.mod_eq_of_lt (by omega)

def entry (width threads block lane i : Nat) : Prop :=
  block < blocks width threads ∧ lane < threads ∧ tail (index block threads lane) width = false ∧
    index block threads lane = i

private theorem split_index {n a b : Nat} (h : b < n) :
    (a * n + b) / n = a ∧ (a * n + b) % n = b := by
  have pos : 0 < n := by omega
  rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt h, Nat.mul_comm, Nat.mul_add_div pos,
    Nat.div_eq_of_lt h, Nat.add_zero]
  exact ⟨rfl, rfl⟩

theorem entry_iff (nonempty : 0 < width) (fits : width ≤ 2^31 - 1)
    (positive : 0 < threads) (limit : threads ≤ 1024) (block lane i : Nat) :
    entry width threads block lane i ↔ i < width ∧ block = i / threads ∧ lane = i % threads := by
  constructor
  · rintro ⟨bx, tx, active, rfl⟩
    rw [index_no_wrap nonempty fits limit bx tx] at active ⊢
    obtain ⟨div, mod⟩ := split_index (a := block) tx
    exact ⟨by simpa [tail] using active, div.symm, mod.symm⟩
  · rintro ⟨inside, rfl, rfl⟩
    have bx := (Nat.div_lt_iff_lt_mul positive).mpr (Nat.lt_of_lt_of_le inside (blocks_cover nonempty positive).2.1)
    have tx := Nat.mod_lt i positive
    refine ⟨bx, tx, ?_⟩
    rw [index_no_wrap nonempty fits limit bx tx, Nat.div_add_mod']
    simp [tail, inside]

structure Grid where
  rows : Nat
  width : Nat

def launch (worlds count threads : Nat) : Option Grid :=
  if worlds * count = 0 then none
  else some (if worlds ≤ 65535 ∧ threads ≤ count then ⟨worlds, count⟩ else ⟨1, worlds * count⟩)

theorem skipped (worlds count threads : Nat) :
    launch worlds count threads = none ↔ worlds = 0 ∨ count = 0 := by
  rw [← Nat.mul_eq_zero]
  simp [launch]

-- With one world the two host layouts coincide and the kernel takes the row path.
theorem dispatch (hw : 0 < worlds) (hc : 0 < count) (threads : Nat) :
    if worlds = 1 ∨ worlds ≤ 65535 ∧ threads ≤ count then
      launch worlds count threads = some ⟨worlds, count⟩ ∧ flat worlds count count = false
    else
      launch worlds count threads = some ⟨1, worlds * count⟩ ∧ flat 1 (worlds * count) count = true := by
  have nonempty := Nat.ne_of_gt (Nat.mul_pos hw hc)
  by_cases single : worlds = 1
  · simp [single, launch, flat, Nat.ne_of_gt hc]
  by_cases rows : worlds ≤ 65535 ∧ threads ≤ count
  · simp [rows, launch, nonempty, flat]
  · simp [single, rows, launch, nonempty, flat, Nat.mul_eq_right (Nat.ne_of_gt hc)]

structure Thread where
  row : Nat
  block : Nat
  lane : Nat

def calls (g : Grid) (count threads : Nat) (t : Thread) (world item : Nat) : Prop :=
  t.row < g.rows ∧ ∃ i, entry g.width threads t.block t.lane i ∧
    (if flat g.rows g.width count then (i / count, i % count) else (t.row, i)) = (world, item)

def owner (g : Grid) (count threads world item : Nat) : Thread :=
  if flat g.rows g.width count then
    let i := world * count + item
    ⟨0, i / threads, i % threads⟩
  else ⟨world, item / threads, item % threads⟩

private theorem flat_iff {i world item : Nat} (hc : 0 < count) :
    i < worlds * count ∧ (i / count, i % count) = (world, item) ↔
    world < worlds ∧ item < count ∧ i = world * count + item := by
  constructor
  · rintro ⟨inside, same⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj same
    exact ⟨(Nat.div_lt_iff_lt_mul hc).mpr inside, Nat.mod_lt i hc, (Nat.div_add_mod' _ _).symm⟩
  · rintro ⟨hw, hi, rfl⟩
    obtain ⟨div, mod⟩ := split_index (a := world) hi
    exact ⟨(Nat.div_lt_iff_lt_mul hc).mp (by rwa [div]), Prod.ext div mod⟩

theorem calls_iff {g : Grid} (hw : 0 < worlds) (hc : 0 < count) (fits : worlds * count ≤ 2^31 - 1)
    (positive : 0 < threads) (limit : threads ≤ 1024) (launched : launch worlds count threads = some g)
    (t : Thread) (world item : Nat) :
    calls g count threads t world item ↔
    world < worlds ∧ item < count ∧ t = owner g count threads world item := by
  have layout := dispatch hw hc threads
  cases t
  split at layout <;> rw [layout.1] at launched <;> cases launched
  · have bound := Nat.le_trans (Nat.le_mul_of_pos_left count hw) fits
    simp [calls, owner, layout.2, entry_iff hc bound positive limit]
    grind
  · simp only [calls, owner, layout.2, ite_true, entry_iff (Nat.mul_pos hw hc) fits positive limit,
      Thread.mk.injEq, Nat.lt_one_iff]
    constructor
    · rintro ⟨row, i, ⟨inside, bx, tx⟩, target⟩
      obtain ⟨w, j, rfl⟩ := (flat_iff hc).mp ⟨inside, target⟩
      exact ⟨w, j, row, bx, tx⟩
    · rintro ⟨w, j, row, bx, tx⟩
      obtain ⟨inside, target⟩ := (flat_iff hc).mpr ⟨w, j, rfl⟩
      exact ⟨row, _, ⟨inside, bx, tx⟩, target⟩

-- The movement kernels number blocks by world, then by plane and tile.
def tileOwner (block x z height : Nat) := block / (x * z % 2^32) / height

theorem tile_owner {b x z h : Nat} (hw : 0 < worlds) (hh : 0 < h) (hx : 0 < x) (hz : 0 < z)
    (fits : worlds * (x * z * h) < 2^31) (inside : b < worlds * (x * z * h)) :
    tileOwner b x z h = b / (x * z * h) ∧ tileOwner b x z h < worlds := by
  have size := Nat.le_trans (Nat.le_mul_of_pos_right (x * z) hh) (Nat.le_mul_of_pos_left (x * z * h) hw)
  rw [tileOwner, Nat.mod_eq_of_lt (show x * z < 2^32 by omega), Nat.div_div_eq_div_mul]
  exact ⟨rfl, (Nat.div_lt_iff_lt_mul (Nat.mul_pos (Nat.mul_pos hx hz) hh)).mpr inside⟩

-- Compare clock bits so crossing INT32_MAX has the same meaning on both devices.
def advance (tick count : Nat) := (tick + count) % 2^32

theorem clock_compose (tick a b : Nat) : advance (advance tick a) b = advance tick (a + b) := by
  simp only [advance, Nat.mod_add_mod, Nat.add_assoc]

theorem clock_wrap : advance (2^31 - 1) 1 = 2^31 ∧ advance (2^32 - 1) 1 = 0 := by decide

end Sim.Launch

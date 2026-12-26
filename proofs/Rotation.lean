import CycleSearch

namespace Sim.Fluid

open Sim.Transport
variable {n : Nat} {Parcel : Type} {target : Fin n → Fin n} {i j : Fin n} {d : Nat}

structure Lap (target : Fin n → Fin n) (i : Fin n) (d : Nat) : Prop where
  positive : 0 < d
  back : walk target i d = i
  first : ∀ k, 0 < k → k < d → walk target i k ≠ i

theorem first_return (ci : Cyclic target i) : ∃ d, Lap target i d := by
  obtain ⟨d, pos, back⟩ := ci
  induction d using Nat.strongRecOn with
  | ind d ih =>
    by_cases earlier : ∃ k, 0 < k ∧ k < d ∧ walk target i k = i
    · obtain ⟨k, hp, lt, eq⟩ := earlier
      exact ih k lt hp eq
    · exact ⟨d, pos, back, fun k hp lt eq => earlier ⟨k, hp, lt, eq⟩⟩

def Visited (target : Fin n → Fin n) (i : Fin n) (k : Nat) (j : Fin n) : Prop :=
  ∃ a, 0 < a ∧ a ≤ k ∧ walk target i a = j

theorem Lap.fresh (lap : Lap target i d) {k : Nat} (lt : k < d) :
    ¬Visited target i k (walk target i (k + 1)) := by
  rintro ⟨a, pos, ha, same⟩
  have ci : Cyclic target i := ⟨d, lap.positive, lap.back⟩
  apply lap.first (k + 1 - a) (by omega) (by omega)
  apply Cyclic.cancel_walk (ci.reaches ⟨_, rfl⟩) ci (t := a)
  rw [← walk_add, Nat.sub_add_cancel (by omega), same]

theorem Lap.visited (lap : Lap target i d) : Visited target i d j ↔ Reaches target i j := by
  refine ⟨fun ⟨k, _, _, h⟩ => ⟨k, h⟩, fun seen => ?_⟩
  obtain ⟨k, lt, rfl⟩ := before_return lap.positive lap.back j seen
  cases k with
  | zero => exact ⟨d, lap.positive, Nat.le_refl _, lap.back⟩
  | succ k => exact ⟨k + 1, by omega, by omega, rfl⟩

def rotate (target : Fin n → Fin n) (i : Fin n) (w : World n Parcel) : Nat → World n Parcel × Parcel
  | 0 => (w, w i)
  | k + 1 =>
    let (cells, carry) := rotate target i w k
    let next := walk target i (k + 1)
    (fun j => if j = next then carry else cells j, cells next)

open Classical in
theorem Lap.carried (lap : Lap target i d) (w : World n Parcel) {k : Nat} (le : k ≤ d) :
    (rotate target i w k).2 = w (walk target i k) ∧
    ∀ j, (rotate target i w k).1 j = if Visited target i k j then w (source target j) else w j := by
  induction k with
  | zero =>
    refine ⟨rfl, fun j => ?_⟩
    have none : ¬Visited target i 0 j := by rintro ⟨a, pos, le, _⟩; omega
    rw [ite_eq_right none]
    rfl
  | succ k ih =>
    obtain ⟨carry, cells⟩ := ih (by omega)
    rw [rotate]
    constructor
    · exact (cells _).trans (ite_eq_right (lap.fresh le))
    intro j
    by_cases eq : j = walk target i (k + 1)
    · subst j
      have hit : Visited target i (k + 1) (walk target i (k + 1)) := ⟨k + 1, by omega, by omega, rfl⟩
      have ci : Cyclic target i := ⟨d, lap.positive, lap.back⟩
      have prev : source target (walk target i (k + 1)) = walk target i k := sent (ci.reaches ⟨k, rfl⟩)
      simp only [hit, ite_true, carry, prev]
    · have old : Visited target i (k + 1) j ↔ Visited target i k j := by
        constructor
        · rintro ⟨a, pos, bound, same⟩
          have ne : a ≠ k + 1 := by intro e; subst a; exact eq same.symm
          exact ⟨a, pos, by omega, same⟩
        · rintro ⟨a, pos, bound, same⟩
          exact ⟨a, pos, by omega, same⟩
      simp only [eq, ite_false, cells, old]

theorem elected : ownsCycle target i = some true ↔ Owner target i := by
  simp [ownsCycle_correct]

noncomputable def perform (target : Fin n → Fin n) (w : World n Parcel) (i : Fin n) : World n Parcel :=
  if found : ownsCycle target i = some true then
    (rotate target i w (Classical.choose (first_return (elected.mp found).cycle))).1
  else w

open Classical in
theorem perform_site (target : Fin n → Fin n) (w : World n Parcel) (i j : Fin n) :
    perform target w i j = if Writes target i j then w (source target j) else w j := by
  unfold perform
  split
  · rename_i found
    have owner := elected.mp found
    have lap := Classical.choose_spec (first_return owner.cycle)
    have path : Writes target i j ↔ Reaches target i j := ⟨Writes.path, fun h => ⟨owner, h⟩⟩
    rw [(lap.carried w (Nat.le_refl _)).2 j]
    simp only [lap.visited, path]
  · rename_i absent
    rw [ite_eq_right (fun writer => absent (elected.mpr writer.owner))]

theorem Writes.predecessor (w : Writes target i j) : Writes target i (source target j) := by
  refine ⟨w.owner, w.path.trans ?_⟩
  rw [source, dite_eq_left w.moves.cycle]
  exact ⟨_, rfl⟩

def owners (target : Fin n → Fin n) : Ownership (source target) where
  writes := Writes target
  assigned j changed := (has_writer j).mp (Classical.byContradiction fun h => changed (fixed h))
  unique := Writes.unique
  reads := Writes.predecessor

theorem rotation_result (target : Fin n → Fin n) (order : List (Fin n)) (all : order.Perm (List.finRange n))
    (w : World n Parcel) : order.foldl (perform target) w = w ∘ source target :=
  (owners target).result (perform target) (perform_site target) order all w

theorem rotation_conserves (target : Fin n → Fin n) (order : List (Fin n)) (all : order.Perm (List.finRange n))
    (w : World n Parcel) : (parcels (order.foldl (perform target) w)).Perm (parcels w) := by
  rw [rotation_result target order all]
  exact conserves target w

end Sim.Fluid

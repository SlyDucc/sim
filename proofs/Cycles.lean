import Transport

namespace Sim.Fluid

variable {n : Nat} (target : Fin n → Fin n)

def walk (i : Fin n) : Nat → Fin n
  | 0 => i
  | k + 1 => target (walk i k)

def Reaches (i j : Fin n) : Prop := ∃ k, walk target i k = j

def Cyclic (i : Fin n) : Prop := ∃ d, 0 < d ∧ walk target i d = i

structure Moves (i : Fin n) : Prop where
  cycle : Cyclic target i
  different : target i ≠ i

structure Owner (i : Fin n) : Prop extends Moves target i where
  least : ∀ j, Reaches target i j → i ≤ j

structure Writes (start site : Fin n) : Prop where
  owner : Owner target start
  path : Reaches target start site

variable {target} {i j k : Fin n}

theorem walk_add (target : Fin n → Fin n) (i : Fin n) (a b : Nat) :
    walk target i (a + b) = walk target (walk target i a) b := by
  induction b with
  | zero => rfl
  | succ b ih => exact congrArg target ih

theorem commute (target : Fin n → Fin n) (i : Fin n) (a b : Nat) :
    walk target (walk target i a) b = walk target (walk target i b) a := by
  rw [← walk_add, Nat.add_comm, walk_add]

theorem before_return {d : Nat} (positive : 0 < d) (back : walk target i d = i) (j : Fin n)
    (seen : Reaches target i j) : ∃ t, t < d ∧ walk target i t = j := by
  obtain ⟨t, ht⟩ := seen
  induction t using Nat.strongRecOn with
  | ind t ih =>
    by_cases early : t < d
    · exact ⟨t, early, ht⟩
    apply ih (t - d) (by omega)
    rw [← show d + (t - d) = t by omega, walk_add, back] at ht
    exact ht

theorem Reaches.trans (ij : Reaches target i j) (jk : Reaches target j k) : Reaches target i k := by
  obtain ⟨a, rfl⟩ := ij
  obtain ⟨b, rfl⟩ := jk
  exact ⟨a + b, walk_add ..⟩

theorem Cyclic.reaches (ci : Cyclic target i) (ij : Reaches target i j) : Cyclic target j := by
  obtain ⟨d, hd, back⟩ := ci
  obtain ⟨a, rfl⟩ := ij
  exact ⟨d, hd, by rw [commute, back]⟩

theorem Cyclic.reverse (ci : Cyclic target i) (ij : Reaches target i j) : Reaches target j i := by
  obtain ⟨d, hd, back⟩ := ci
  obtain ⟨a, ha, rfl⟩ := before_return hd back j ij
  exact ⟨d - a, by rw [← walk_add, Nat.add_sub_of_le (by omega), back]⟩

theorem Moves.reaches (mi : Moves target i) (ij : Reaches target i j) : Moves target j := by
  refine ⟨mi.cycle.reaches ij, ?_⟩
  intro self
  obtain ⟨k, hk⟩ := mi.cycle.reverse ij
  have fixed : walk target j k = j := by
    clear hk
    induction k with
    | zero => rfl
    | succ k ih => rw [walk, ih, self]
  apply mi.different
  rw [← hk, fixed, self]

theorem Writes.moves (w : Writes target i j) : Moves target j := w.owner.toMoves.reaches w.path

theorem Writes.unique (a : Writes target i k) (b : Writes target j k) : i = j := by
  apply Fin.le_antisymm
  · exact a.owner.least j (a.path.trans (b.owner.cycle.reverse b.path))
  · exact b.owner.least i (b.path.trans (a.owner.cycle.reverse a.path))

theorem has_writer (j : Fin n) : Moves target j ↔ ∃ i, Writes target i j := by
  classical
  refine ⟨fun moved => ?_, fun ⟨_, writer⟩ => writer.moves⟩
  let orbit := (List.finRange n).filter (fun i => decide (Reaches target j i))
  have mem (i) : i ∈ orbit ↔ Reaches target j i := by simp [orbit]
  have nonempty := List.ne_nil_of_mem ((mem j).mpr ⟨0, rfl⟩)
  let i := orbit.min nonempty
  have ji : Reaches target j i := (mem i).mp (List.min_mem nonempty)
  refine ⟨i, ⟨moved.reaches ji, fun k ik => ?_⟩, moved.cycle.reverse ji⟩
  exact List.min_le_of_mem ((mem k).mpr (ji.trans ik))

theorem Cyclic.cancel (ci : Cyclic target i) (cj : Cyclic target j) (eq : target i = target j) : i = j := by
  obtain ⟨a, ha, ia⟩ := ci
  obtain ⟨b, hb, jb⟩ := cj
  have same (t : Nat) (ht : 0 < t) : walk target i t = walk target j t := by
    rw [← show 1 + (t - 1) = t by omega, walk_add, walk_add target j]
    simp only [walk, eq]
  have h := commute target i a b
  rw [ia, same b hb, jb, ← same a ha, ia] at h
  exact h.symm

theorem Cyclic.cancel_walk (ci : Cyclic target i) (cj : Cyclic target j) {t : Nat}
    (eq : walk target i t = walk target j t) : i = j := by
  induction t with
  | zero => exact eq
  | succ t ih => exact ih (Cyclic.cancel (ci.reaches ⟨t, rfl⟩) (cj.reaches ⟨t, rfl⟩) eq)

variable (target)

open Classical in
noncomputable def source (i : Fin n) : Fin n :=
  if h : Cyclic target i then walk target i (Classical.choose h - 1) else i

open Classical in
noncomputable def destination (i : Fin n) : Fin n :=
  if Cyclic target i then target i else i

variable {target}

theorem predecessor (ci : Cyclic target i) :
    Cyclic target (source target i) ∧ target (source target i) = i := by
  rw [source, dite_eq_left ci]
  obtain ⟨positive, back⟩ := Classical.choose_spec ci
  refine ⟨ci.reaches ⟨_, rfl⟩, ?_⟩
  change walk target i (Classical.choose ci - 1 + 1) = i
  rw [Nat.sub_add_cancel positive, back]

theorem sent (ci : Cyclic target i) : source target (target i) = i := by
  obtain ⟨cycle, step⟩ := predecessor (ci.reaches (j := target i) ⟨1, rfl⟩)
  exact cycle.cancel ci step

theorem fixed (still : ¬Moves target i) : source target i = i := by
  by_cases ci : Cyclic target i
  · have h : target i = i := Classical.byContradiction fun diff => still ⟨ci, diff⟩
    simpa only [h] using sent ci
  · rw [source, dite_eq_right ci]

noncomputable def transport (target : Fin n → Fin n) : Sim.Transport.Closed n where
  source := source target
  distinct := by
    apply Function.LeftInverse.injective (g := destination target)
    intro i
    unfold destination
    by_cases ci : Cyclic target i
    · rw [ite_eq_left (predecessor ci).1, (predecessor ci).2]
    · rw [source, dite_eq_right ci, ite_eq_right ci]
  covers i := by
    by_cases ci : Cyclic target i
    · exact ⟨target i, sent ci⟩
    · exact ⟨i, fixed (fun m => ci m.cycle)⟩

open Sim.Transport in
theorem conserves {Parcel : Type} (target : Fin n → Fin n) (w : World n Parcel) :
    (parcels (w ∘ source target)).Perm (parcels w) :=
  (transport target).conserves w

end Sim.Fluid

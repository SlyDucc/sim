import Cycles

namespace Sim.Fluid

variable {n : Nat} (target : Fin n → Fin n)

def scan (i : Fin n) : Nat → Fin n → Fin n → Option Bool
  | 0, _, _ => none
  | fuel + 1, slow, fast =>
    if slow ≤ i then some (decide (slow = i))
    else if slow = fast then some false
    else scan i fuel (target slow) (target (target fast))

def ownsCycle (i : Fin n) : Option Bool :=
  if target i ≤ i then some false else scan target i n (target i) (target (target i))

private theorem repeat_visit (path : Nat → Fin n) : ∃ a b, a < b ∧ b ≤ n ∧ path a = path b := by
  apply Classical.byContradiction
  intro none
  let visits := (List.range (n + 1)).map path
  have unique : visits.Nodup := by
    apply List.pairwise_iff_getElem.mpr
    intro a b ha hb ab
    simp [visits] at hb ⊢
    exact fun eq => none ⟨a, b, ab, by omega, eq⟩
  have bound := unique.length_le_of_subset (l₂ := List.finRange n) (fun j _ => List.mem_finRange j)
  simp [visits] at bound
  omega

theorem meeting (i : Fin n) :
    ∃ k, 0 < k ∧ k ≤ n ∧ walk target i k = walk target i (k + k) := by
  obtain ⟨a, b, ab, bn, repeated⟩ := repeat_visit (walk target i)
  let period := b - a
  let k := period * (b / period)
  have in_range : a < k ∧ k ≤ b := by
    have rem := Nat.mod_lt b (show 0 < period by omega)
    have decomp := Nat.mod_add_div b period
    omega
  have turns (m : Nat) : walk target (walk target i a) (period * m) = walk target i a := by
    induction m with
    | zero => rfl
    | succ m ih =>
      rw [Nat.mul_succ, walk_add, ih, ← walk_add, Nat.add_sub_of_le (by omega : a ≤ b), ← repeated]
  refine ⟨k, by omega, by omega, ?_⟩
  have shift : walk target i k = walk target (walk target i a) (k - a) := by
    rw [← walk_add, Nat.add_sub_of_le (by omega)]
  rw [walk_add, shift, commute target (walk target i a) (k - a) k, turns (b / period)]

open Classical in
private theorem scan_result (i : Fin n) (higher : i < target i) {meet : Nat}
    (met : walk target i meet = walk target i (meet + meet))
    (fuel t : Nat) (positive : 0 < t) (pending : t ≤ meet) (enough : meet < t + fuel)
    (earlier : ∀ k, 0 < k → k < t → i < walk target i k) :
    scan target i fuel (walk target i t) (walk target i (t + t)) = some (decide (Owner target i)) := by
  induction fuel generalizing t with
  | zero => omega
  | succ fuel ih =>
    rw [scan]
    split
    · rename_i stop
      apply congrArg some
      apply decide_eq_decide.mpr
      constructor
      · intro back
        refine ⟨⟨⟨t, positive, back⟩, by omega⟩, fun j seen => ?_⟩
        obtain ⟨k, kt, rfl⟩ := before_return positive back j seen
        cases k with
        | zero => exact Fin.le_refl _
        | succ k => exact Fin.le_of_lt (earlier _ (by omega) kt)
      · intro owner
        exact Fin.le_antisymm stop (owner.least _ ⟨t, rfl⟩)
    rename_i above
    split
    · rename_i equal
      apply congrArg some
      symm
      apply decide_eq_false
      intro owner
      have ci := owner.cycle
      rw [walk_add] at equal
      exact above (Fin.le_of_eq (ci.cancel_walk (ci.reaches ⟨t, rfl⟩) equal).symm)
    rename_i apart
    have next : t + 1 ≤ meet := by
      have neq : t ≠ meet := fun e => apart (e.symm ▸ met)
      omega
    rw [show target (target (walk target i (t + t))) = walk target i (t + 1 + (t + 1)) by
      rw [show t + 1 + (t + 1) = t + t + 1 + 1 by omega]
      rfl]
    apply ih (t + 1) (by omega) next (by omega)
    intro k pos lt
    by_cases eq : k = t
    · subst k
      omega
    · exact earlier k pos (by omega)

open Classical in
theorem ownsCycle_correct (i : Fin n) :
    ownsCycle target i = some (decide (Owner target i)) := by
  rw [ownsCycle]
  split
  · rename_i small
    apply congrArg some
    symm
    apply decide_eq_false
    intro owner
    exact owner.different (Fin.le_antisymm small (owner.least (target i) ⟨1, rfl⟩))
  · obtain ⟨k, pos, bound, met⟩ := meeting target i
    exact scan_result target i (by omega) met n 1 (by omega) pos (by omega) (by intros; omega)

end Sim.Fluid

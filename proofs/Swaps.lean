import Transport

namespace Sim.Transport

variable {locked : Corner → Bool} {x y : Corner}

private theorem committed (p : Pairing locked) (pair : Corner × Corner) (used : p.source x ≠ x) :
    (propose locked p pair).source x = p.source x := by
  obtain ⟨a, b⟩ := pair
  simp only [propose]
  split
  · rename_i available
    obtain ⟨_, left, right, _, _⟩ := available
    have xa : x ≠ a := by intro e; subst a; exact used left
    have xb : x ≠ b := by intro e; subst b; exact used right
    simp [Pairing.take, xa, xb]
  · rfl

theorem keeps_partner (p : Pairing locked) (pairs : List (Corner × Corner)) (used : p.source x ≠ x) :
    (pairs.foldl (propose locked) p).source x = p.source x := by
  induction pairs generalizing p with
  | nil => rfl
  | cons pair rest ih =>
    have same := committed p pair used
    exact (ih _ (by rw [same]; exact used)).trans same

theorem priority (before after : List (Corner × Corner)) (different : x ≠ y)
    (freeX : (resolve locked before).source x = x) (freeY : (resolve locked before).source y = y)
    (openX : locked x = false) (openY : locked y = false) :
    let result := resolve locked (before ++ (x, y) :: after)
    result.source x = y ∧ result.source y = x := by
  let p := propose locked (resolve locked before) (x, y)
  have accepted : p.source x = y := by
    simp [p, propose, Pairing.take, different, freeX, freeY, openX, openY]
  have stable := (keeps_partner p after (x := x) (by rw [accepted]; exact different.symm)).trans accepted
  unfold resolve
  rw [List.foldl_append, List.foldl_cons]
  refine ⟨stable, ?_⟩
  exact (show (after.foldl (propose locked) p).source y = x by
    rw [← stable, Pairing.paired])

private theorem stays_paired (before after : List (Corner × Corner))
    (used : (resolve locked before).source x ≠ x) : (resolve locked (before ++ after)).source x ≠ x := by
  unfold resolve at *
  rw [List.foldl_append, keeps_partner _ _ used]
  exact used

theorem maximal (pairs : List (Corner × Corner)) (present : (x, y) ∈ pairs) (different : x ≠ y)
    (openX : locked x = false) (openY : locked y = false) :
    (resolve locked pairs).source x ≠ x ∨ (resolve locked pairs).source y ≠ y := by
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp present
  by_cases freeX : (resolve locked before).source x = x
  · by_cases freeY : (resolve locked before).source y = y
    · left
      rw [(priority before after different freeX freeY openX openY).1]
      exact different.symm
    · exact Or.inr (stays_paired _ _ freeY)
  · exact Or.inl (stays_paired _ _ freeX)

private theorem chosen (p : Pairing locked) (pairs : List (Corner × Corner)) (initial : p.source x ≠ y)
    (final : (pairs.foldl (propose locked) p).source x = y) : (x, y) ∈ pairs ∨ (y, x) ∈ pairs := by
  induction pairs generalizing p with
  | nil => exact False.elim (initial final)
  | cons pair rest ih =>
    by_cases accepted : (propose locked p pair).source x = y
    · obtain ⟨a, b⟩ := pair
      simp only [propose] at accepted
      split at accepted
      · simp only [Pairing.take] at accepted
        grind
      · exact False.elim (initial accepted)
    · exact (ih _ accepted final).imp (List.mem_cons_of_mem _) (List.mem_cons_of_mem _)

theorem proposed (pairs : List (Corner × Corner)) (different : x ≠ y)
    (paired : (resolve locked pairs).source x = y) : (x, y) ∈ pairs ∨ (y, x) ∈ pairs :=
  chosen (Pairing.idle locked) pairs different paired

namespace Phase

variable {n : Nat} {Parcel : Type} (p : Phase n)

def Writes (i j : Fin n) : Prop := i < p.source i ∧ (j = i ∨ j = p.source i)

theorem smaller {i j : Fin n} (h : p.Writes i j) : i.val = min j.val (p.source j).val := by
  rcases h with ⟨lt, rfl | rfl⟩
  · omega
  · rw [p.reciprocal]
    omega

theorem write_block {i j : Fin n} (h : p.Writes i j) : (p.owner j).1 = (p.owner i).1 := by
  rcases h with ⟨_, rfl | rfl⟩
  · rfl
  · simp [source, p.owner_site]

theorem write_unlocked {i : Fin n} {b : Fin p.blocks} {c : Corner} (h : p.Writes i (p.site (b, c))) :
    p.locked b c = false := by
  apply Bool.eq_false_iff.mpr
  intro locked
  have fixed := p.fixed b c locked
  obtain ⟨lt, first | second⟩ := h
  · rw [← first, fixed] at lt
    exact Nat.lt_irrefl _ lt
  · rw [second, p.reciprocal] at fixed
    exact (Nat.ne_of_lt lt) (congrArg Fin.val fixed)

def owners : Ownership p.source where
  writes := p.Writes
  assigned j moved := by
    by_cases lt : j < p.source j
    · exact ⟨j, lt, Or.inl rfl⟩
    · exact ⟨p.source j, by rw [p.reciprocal]; omega, Or.inr (p.reciprocal j).symm⟩
  unique a b := Fin.ext ((p.smaller a).trans (p.smaller b).symm)
  reads := by
    rintro i j ⟨lt, rfl | rfl⟩
    · exact ⟨lt, Or.inr rfl⟩
    · exact ⟨lt, Or.inl (p.reciprocal i)⟩

def exchange (w : World n Parcel) (i : Fin n) : World n Parcel :=
  if i < p.source i then
    fun j => if j = i then w (p.source i) else if j = p.source i then w i else w j
  else w

theorem exchange_rule : p.owners.Performs (p.exchange (Parcel := Parcel)) := by
  intro w i j
  by_cases lt : i < p.source i
  · by_cases first : j = i
    · subst j
      simp [exchange, owners, Writes, lt]
    by_cases second : j = p.source i
    · subst j
      simp [exchange, owners, Writes, lt, first, p.reciprocal]
    · simp [exchange, owners, Writes, lt, first, second]
  · simp [exchange, owners, Writes, lt]

theorem exchange_result (order : List (Fin n)) (all : order.Perm (List.finRange n)) (w : World n Parcel) :
    order.foldl p.exchange w = w ∘ p.source :=
  p.owners.result p.exchange p.exchange_rule order all w

theorem exchange_conserves (order : List (Fin n)) (all : order.Perm (List.finRange n)) (w : World n Parcel) :
    (parcels (order.foldl p.exchange w)).Perm (parcels w) := by
  rw [p.exchange_result order all]
  exact p.transport.conserves w

end Phase
end Sim.Transport

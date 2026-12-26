import Std

namespace Sim.Transport

abbrev Corner := Fin 8

structure Pairing (locked : Corner → Bool) where
  source : Corner → Corner
  paired : ∀ i, source (source i) = i
  fixed : ∀ i, locked i → source i = i

variable {locked : Corner → Bool}

def Pairing.idle (locked : Corner → Bool) : Pairing locked :=
  ⟨id, fun _ => rfl, fun _ _ => rfl⟩

def Pairing.take (p : Pairing locked) (x y : Corner)
    (different : x ≠ y) (freeX : p.source x = x) (freeY : p.source y = y)
    (openX : locked x = false) (openY : locked y = false) : Pairing locked where
  source i := if i = x then y else if i = y then x else p.source i
  paired i := by
    by_cases hx : i = x
    · subst i
      simp [Ne.symm different]
    by_cases hy : i = y
    · subst i
      simp [hx]
    have avoidX : p.source i ≠ x := fun h => hx (by rw [← p.paired i, h, freeX])
    have avoidY : p.source i ≠ y := fun h => hy (by rw [← p.paired i, h, freeY])
    simp [hx, hy, avoidX, avoidY, p.paired]
  fixed i h := by
    have hx : i ≠ x := by intro e; subst i; simp [openX] at h
    have hy : i ≠ y := by intro e; subst i; simp [openY] at h
    simp [hx, hy, p.fixed i h]

def propose (locked : Corner → Bool) (p : Pairing locked) (pair : Corner × Corner) : Pairing locked :=
  let (x, y) := pair
  if h : x ≠ y ∧ p.source x = x ∧ p.source y = y ∧ locked x = false ∧ locked y = false then by
    obtain ⟨different, freeX, freeY, openX, openY⟩ := h
    exact p.take x y different freeX freeY openX openY
  else p

def resolve (locked : Corner → Bool) (pairs : List (Corner × Corner)) : Pairing locked :=
  pairs.foldl (propose locked) (Pairing.idle locked)

structure Phase (cells : Nat) where
  blocks : Nat
  owner : Fin cells → Fin blocks × Corner
  site : Fin blocks × Corner → Fin cells
  owner_site : ∀ b, owner (site b) = b
  site_owner : ∀ i, site (owner i) = i
  locked : Fin blocks → Corner → Bool
  proposals : Fin blocks → List (Corner × Corner)

variable {n : Nat}

def Phase.pairs (p : Phase n) (b : Fin p.blocks) : Pairing (p.locked b) :=
  resolve (p.locked b) (p.proposals b)

def Phase.source (p : Phase n) (i : Fin n) : Fin n :=
  let (b, c) := p.owner i
  p.site (b, (p.pairs b).source c)

theorem Phase.reciprocal (p : Phase n) (i : Fin n) : p.source (p.source i) = i := by
  unfold source
  rw [p.owner_site]
  simp [Pairing.paired, p.site_owner]

theorem Phase.collision_free (p : Phase n) : Function.Injective p.source :=
  Function.LeftInverse.injective p.reciprocal

theorem Phase.fixed (p : Phase n) (b : Fin p.blocks) (c : Corner) (h : p.locked b c) :
    p.source (p.site (b, c)) = p.site (b, c) := by
  unfold source
  rw [p.owner_site]
  exact congrArg (fun d => p.site (b, d)) ((p.pairs b).fixed c h)

theorem Phase.single_writer (p : Phase n) (i : Fin n) (h : p.source i ≠ i) :
    i < p.source i ↔ ¬(p.source i < p.source (p.source i)) := by
  rw [p.reciprocal]
  omega

structure Closed (cells : Nat) where
  source : Fin cells → Fin cells
  distinct : Function.Injective source
  covers : Function.Surjective source

def Phase.transport (p : Phase n) : Closed n :=
  ⟨p.source, p.collision_free, fun i => ⟨p.source i, p.reciprocal i⟩⟩

variable {Parcel : Type}

abbrev World (n : Nat) (Parcel : Type) := Fin n → Parcel

def parcels (w : World n Parcel) : List Parcel := (List.finRange n).map w

theorem Closed.conserves (r : Closed n) (w : World n Parcel) :
    (parcels (w ∘ r.source)).Perm (parcels w) := by
  have unique : ((List.finRange n).map r.source).Nodup :=
    List.Pairwise.map r.source (fun _ _ h => r.distinct.ne h) (List.nodup_finRange n)
  have perm : ((List.finRange n).map r.source).Perm (List.finRange n) := by
    apply (List.perm_ext_iff_of_nodup unique (List.nodup_finRange n)).mpr
    intro i
    obtain ⟨j, h⟩ := r.covers i
    exact ⟨fun _ => List.mem_finRange i, fun _ => List.mem_map.mpr ⟨j, List.mem_finRange j, h⟩⟩
  simpa [parcels] using perm.map w

abbrev Step (n : Nat) (Parcel : Type) := World n Parcel → Closed n

def run (steps : List (Step n Parcel)) (w : World n Parcel) : World n Parcel :=
  steps.foldl (fun state step => state ∘ (step state).source) w

theorem run_conserves (steps : List (Step n Parcel)) (w : World n Parcel) :
    (parcels (run steps w)).Perm (parcels w) := by
  induction steps generalizing w with
  | nil => exact List.Perm.refl _
  | cons step steps ih => exact (ih _).trans ((step w).conserves w)

theorem count_conserved (steps : List (Step n Parcel)) (w : World n Parcel) (test : Parcel → Bool) :
    (parcels (run steps w)).countP test = (parcels w).countP test :=
  (run_conserves steps w).countP_eq test

structure Ownership (source : Fin n → Fin n) where
  writes : Fin n → Fin n → Prop
  assigned : ∀ j, source j ≠ j → ∃ i, writes i j
  unique : ∀ {i j k}, writes i k → writes j k → i = j
  reads : ∀ {i j}, writes i j → writes i (source j)

namespace Ownership

variable {source : Fin n → Fin n} (owners : Ownership source) (step : World n Parcel → Fin n → World n Parcel)

open Classical in
def Performs : Prop :=
  ∀ w i j, step w i j = if owners.writes i j then w (source j) else w j

open Classical in
private theorem partial_result (rule : owners.Performs step) (order : List (Fin n)) (once : order.Nodup)
    (w : World n Parcel) (j : Fin n) :
    order.foldl step w j = if ∃ i ∈ order, owners.writes i j then w (source j) else w j := by
  induction order generalizing w with
  | nil => simp
  | cons a rest ih =>
    obtain ⟨absent, unique⟩ := List.nodup_cons.mp once
    rw [List.foldl_cons, ih unique, rule, rule]
    by_cases later : ∃ i ∈ rest, owners.writes i j
    · obtain ⟨i, mem, writer⟩ := later
      have skipped : ¬owners.writes a (source j) := by
        intro other
        exact absent ((owners.unique (owners.reads writer) other) ▸ mem)
      rw [ite_eq_left ⟨i, mem, writer⟩, ite_eq_right skipped, ite_eq_left ⟨i, List.mem_cons_of_mem _ mem, writer⟩]
    · have head : (∃ i ∈ a :: rest, owners.writes i j) ↔ owners.writes a j := by
        constructor
        · rintro ⟨i, mem, writer⟩
          rcases List.mem_cons.mp mem with rfl | tail
          · exact writer
          · exact False.elim (later ⟨i, tail, writer⟩)
        · exact fun writer => ⟨a, List.mem_cons_self .., writer⟩
      simp only [later, ite_false, head]

theorem result (rule : owners.Performs step) (order : List (Fin n)) (all : order.Perm (List.finRange n))
    (w : World n Parcel) : order.foldl step w = w ∘ source := by
  funext j
  rw [owners.partial_result step rule order (all.nodup_iff.mpr (List.nodup_finRange _))]
  by_cases still : source j = j
  · simp [still]
  · obtain ⟨i, writer⟩ := owners.assigned j still
    exact ite_eq_left ⟨i, all.mem_iff.mpr (List.mem_finRange i), writer⟩

end Ownership

variable {W : Type}

def batch (steps : List (W → Step n Parcel)) (worlds : W → World n Parcel) : W → World n Parcel :=
  steps.foldl (fun state step w => state w ∘ (step w (state w)).source) worlds

theorem batch_project (steps : List (W → Step n Parcel)) (worlds : W → World n Parcel) (w : W) :
    batch steps worlds w = run (steps.map (fun s => s w)) (worlds w) := by
  induction steps generalizing worlds with
  | nil => rfl
  | cons step steps ih => exact ih (fun i => worlds i ∘ (step i (worlds i)).source)

theorem batch_reindex {V : Type} (steps : List (W → Step n Parcel)) (worlds : W → World n Parcel) (reindex : V → W) :
    batch (steps.map (· ∘ reindex)) (worlds ∘ reindex) = batch steps worlds ∘ reindex := by
  funext v
  simp [batch_project, List.map_map, Function.comp_def]

end Sim.Transport

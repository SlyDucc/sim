import Std

namespace Sim.Placement

def rank (agent lastAgent lastSite : Nat) : Nat :=
  let q := agent * lastSite / lastAgent
  let r := agent * lastSite % lastAgent
  if 2 * r > lastAgent ∨ (2 * r = lastAgent ∧ q % 2 = 1) then q + 1 else q

theorem nearestEven (a d last : Nat) (hd : 0 < d) :
    let n := a * last
    let rounded := rank a d last
    2 * n ≤ 2 * (rounded * d) + d ∧ 2 * (rounded * d) ≤ 2 * n + d ∧
      (2 * (n % d) = d → rounded % 2 = 0) := by
  have decomp := Nat.mod_add_div (a * last) d
  rw [Nat.mul_comm d] at decomp
  have rem := Nat.mod_lt (a * last) hd
  unfold rank
  dsimp
  split
  · rw [Nat.add_mul, Nat.one_mul]
    omega
  · omega

theorem full (a d : Nat) (hd : 0 < d) : rank a d d = a := by
  simp [rank, Nat.mul_div_cancel _ hd, Nat.ne_of_lt hd]

theorem increasing (a d last : Nat) (hd : 0 < d) (space : d ≤ last) :
    rank a d last < rank (a + 1) d last := by
  by_cases equal : d = last
  · subst last
    rw [full a d hd, full (a + 1) d hd]
    omega
  have step : a * last / d + 1 ≤ (a + 1) * last / d := by
    rw [Nat.le_div_iff_mul_le hd, Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.one_mul]
    exact Nat.add_le_add (Nat.div_mul_le_self _ _) space
  have carry : (a + 1) * last / d = a * last / d + 1 →
      a * last % d < (a + 1) * last % d := by
    intro h
    have left := Nat.mod_add_div (a * last) d
    have right := Nat.mod_add_div ((a + 1) * last) d
    rw [h, Nat.mul_add, Nat.mul_one, Nat.add_mul, Nat.one_mul] at right
    rw [Nat.add_mul, Nat.one_mul]
    omega
  unfold rank
  dsimp
  split <;> split <;> omega

theorem inBounds (a d last : Nat) (hd : 0 < d) (space : d ≤ last) (valid : a ≤ d) :
    rank a d last ≤ last := by
  have ordered : ∀ b, a ≤ b → rank a d last ≤ rank b d last := by
    intro b h
    induction h with
    | refl => exact Nat.le_refl _
    | step _ ih => exact Nat.le_trans ih (Nat.le_of_lt (increasing _ d last hd space))
  have endpoint : rank d d last = last := by
    rw [rank, Nat.mul_comm d last]
    simp [Nat.mul_div_cancel _ hd, Nat.ne_of_lt hd]
  simpa only [endpoint] using ordered d valid

end Sim.Placement

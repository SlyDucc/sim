import Launch

namespace Sim.Launch

abbrev Row := List String

-- Register links in the unsigned thread bounds check. The low halves agree for signed and unsigned products.
private def address (code : List Row) (b t l : Nat) : Option (String × Nat) := do
  match code with
  | [["mov.u32", x, "%ctaid.x"], ["mov.u32", block, "%ntid.x"], ["mov.u32", lane, "%tid.x"],
      ["mad.lo.s32", i, r, s, u]] =>
    guard (r == x && s == block && u == lane)
    return (i, (b * t + l) % 2^32)
  | [["mov.u32", x, "%ctaid.x"], ["mov.u32", block, "%ntid.x"], ["mul.lo.s32", p, r, s],
      ["mov.u32", lane, "%tid.x"], ["add.s32", i, a, u]] =>
    guard (r == x && s == block && a == p && u == lane)
    return (i, (b * t % 2^32 + l) % 2^32)
  | _ => none

private def boundary (op : String) (i width : Nat) : Option Bool :=
  match op with
  | "setp.ge.u32" => some (decide (width ≤ i))
  | "setp.gt.u32" => some (decide (width < i))
  | _ => none

def bounds (code : List Row) (widthReg : String) (b t l w : Nat) : Option (Nat × Bool) := do
  let len := code.length - 2
  let (idx, i) ← address (code.take len) b t l
  let [[op, p, lhs, rhs], [cond, "bra", _]] := code.drop len | none
  guard (lhs == idx && rhs == widthReg && cond == "@" ++ p)
  return (i, ← boundary op i w)

def layout (code : List Row) (widthReg countReg : String) (y w n : Nat) : Option Bool := do
  let [["mov.u32", grid, "%nctaid.y"], ["setp.lt.u32", a, rows, k], [eq, c, lhs, rhs],
       ["and.pred", out, small, diff], [cond, "bra", _]] := code | none
  guard (grid == rows && lhs == widthReg && rhs == countReg && a == small && c == diff && cond == "@" ++ out)
  guard (k == "2")
  let mismatch ← match eq with
    | "setp.ne.s32" => some (decide (w ≠ n))
    | "setp.eq.s32" => some (decide (w = n))
    | _ => none
  return decide (y < 2) && mismatch

-- The tick kernel reads and writes a single int32_t at the guarded thread index.
def clock (code : List Row) (base idx step : String) (i tick count : Nat) : Option (Nat × Nat) := do
  let [["cvta.to.global.u64", addr, p], ["mul.wide.u32", offset, j, "4"], ["add.s64", ptr, a, d],
       ["ld.global.u32", old, src], [op, value, t, n], ["st.global.u32", dest, v]] := code | none
  guard (p == base && idx == j && a == addr && d == offset && src == "[" ++ ptr ++ "]" && dest == src &&
      old == t && step == n && v == value)
  let result ← match op with
    | "add.s32" => some ((tick + count) % 2^32)
    | "sub.s32" => some ((tick + 2^32 - count) % 2^32)
    | _ => none
  return (i * 4, result)

-- On entry to cooperative passes, the first conditional branch skips inactive worlds.
-- The loader checks the byte offsets against the CUDA types and assumes a valid base pointer.
def activity (code : List Row) (world arg : String) (w value : Nat) : Option (Nat × Bool) := do
  let [["ld.param.u64", ptr, field], ["cvta.to.global.u64", base, p], [convert, _, c],
       [mul, delta, m, "68"], ["add.s64", addr, a, d], ["ld.global.u8", active, src],
       ["setp.eq.s16", flag, v, "0"], [cond, "bra", _]] := code | none
  guard ((convert == "cvt.u64.u32" && mul == "mul.wide.u32") ||
    (convert == "cvt.s64.s32" && mul == "mul.wide.s32"))
  guard (field == "[" ++ arg ++ "+592]" && p == ptr && world == c && m == world && a == base && d == delta &&
    src == "[" ++ addr ++ "+60]" && v == active && cond == "@" ++ flag)
  return (w * 68 + 60, decide (value == 0))

-- Grid dimensions and launched block indices are nonnegative and fit in a signed 32-bit integer.
def plane (code : List Row) (x z : String) (height : Option String)
    (b cols rows h : Nat) : Option (String × Nat) := do
  let ["mov.u32", block, "%ctaid.x"] :: ["mul.lo.s32", size, r, s] :: ["div.u32", p, i, n] :: rest := code | none
  guard (r == x && s == z && i == block && n == size)
  let layer := b / (cols * rows % 2^32)
  match height, rest with
  | none, [] => return (p, layer)
  | some y, [["div.s32", w, q, d]] =>
    guard (q == p && d == y)
    return (w, layer / h)
  | _, _ => none

def column (code : List Row) (base idx : String) (i x z : Nat) : Option (String × Nat) := do
  let [["ld.param.v2.u32", nx, _, a], ["ld.param.v2.u32", nz, _, b], ["mul.lo.s32", n, r, s],
       ["div.u32", w, j, size]] := code | none
  guard (a == "[" ++ base ++ "]" && b == "[" ++ base ++ "+8]" && r == nz && s == nx && j == idx && size == n)
  return (w, i / (z * x % 2^32))

end Sim.Launch

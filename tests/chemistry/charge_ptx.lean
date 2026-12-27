import ChargePTX

open Sim.Charge

def checkTick (before : Array Row) (rate : String) : IO Row := do
  let k := before.findIdx (·.contains rate)
  let #[["ld.param.u64", ptr, field], ["cvta.to.global.u64", addr, p],
        ["ld.global.f32", tick, a], [op, dst, t, three]] := before.extract (k-3) (k+1)
    | throw (IO.userError "no tick load")
  unless field.endsWith "+528]" && p == ptr && a == "[" ++ addr ++ "]" && tick == t && dst == rate &&
      (before.filter (·.contains rate)).size == 1 do throw (IO.userError "unexpected tick operand")
  return [op, dst, t, three]

-- The two byte conversions read the same charge. Track the register from the byte load to all six differences.
def checkCharge (before : Array Row) (byte q delta : String) : IO Unit := do
  let uses := before.filter (·.contains q)
  let some ["cvt.s32.s8", _, raw] := uses[0]? | throw (IO.userError "no sign extension")
  let #[["ld.global.u8", src, _], ["cvt.u32.u16", tmp, b]] := before.filter (·.contains byte)
    | throw (IO.userError "expected charge byte")
  unless src == byte && tmp == raw && b == byte && (before.filter (·.contains raw)).size == 2 do
    throw (IO.userError "wrong charge byte")
  let acc := before.filter (·.contains delta)
  unless acc.size == 7 && acc[0]! == ["mov.b32", delta, "0"] && uses.size == 7 do
    throw (IO.userError "wrong charge accumulator")
  for i in [1:7] do
    let ["sub.s32", diff, neighbor, base] := uses[i]! | throw (IO.userError "expected face difference")
    let #[["ld.global.s8", _, _], _] := before.filter (·.contains neighbor)
      | throw (IO.userError "expected signed neighbor")
    let #[_, ["selp.b32", term, "0", gap, _]] := before.filter (·.contains diff)
      | throw (IO.userError "expected masked difference")
    unless base == q && gap == diff && (if i == 1 then term == delta
        else acc[i]! == ["add.s32", delta, term, delta] && (before.filter (·.contains term)).size == 2) do
      throw (IO.userError "unexpected charge accumulator input")

-- Emit the PTX tokens so Lean can check the register links and rounding operations for arbitrary inputs.
def extract (code : Array Row) (first : Nat) : IO Unit := do
  let mut found := 0
  for i in [:code.size] do
    if code[i]!.head? != some "cvt.rni.s32.f32" then continue
    unless i ≥ 6 && i+1 < code.size do throw (IO.userError "incomplete charge block")
    let before := code.extract 0 (i-6)
    let block := code.extract (i-6) (i+1)
    unless block.all (·.length ≥ 3) do throw (IO.userError "incomplete charge instruction")
    let some rate := block[3]![2]? | throw (IO.userError "no charge coefficient")
    let scale ← checkTick before rate
    checkCharge before block[1]![2]! block[6]![1]! block[0]![2]!
    let dests := block.toList.map (fun row => row[1]!)
    unless dests.Nodup && !dests.contains rate do throw (IO.userError "overwritten charge operand")
    -- The non-conductor branch rejoins before the signed clamp. Only address arithmetic may intervene.
    let join := code[i+1]!
    unless join.length == 1 && join.head!.endsWith ":" do throw (IO.userError "unexpected charge branch")
    let mut endIndex := i + 2
    while endIndex < code.size && code[endIndex]!.head! != "min.s32" do
      let row := code[endIndex]!
      unless ["mul.lo.s64", "cvt.s64.s32", "cvt.u32.u64"].contains row.head! &&
          !row.contains dests.getLast! do throw (IO.userError "unexpected instruction before charge clamp")
      endIndex := endIndex + 1
    let rows := #[scale] ++ block ++ code.extract endIndex (endIndex+2)
    let name := "charge" ++ toString (first + found)
    IO.println s!"def {name} : List Row := {repr rows.toList}"
    IO.println s!"theorem {name}_ok (f : Arithmetic α) (dt : α) (delta q : Int) :"
    IO.println s!"    evaluate {name} f dt delta q = some (diffuse f dt delta q) := by rfl"
    found := found + 1
  unless found == 2 do throw (IO.userError "expected both charge paths")

-- PTX accepts aliases such as %f01 for %f1. Compare tokens only in the notation emitted by NVCC.
def canonical (word : String) : Bool :=
  if !word.contains '%' then true
  else if ["%ctaid.x", "%ctaid.y", "%nctaid.y", "%ntid.x", "%tid.x"].contains word then true
  else ["%p", "@%p", "%f", "%r", "%rd", "%rs"].any fun start =>
    let number := (word.drop start.length).toString
    word.startsWith start && number.toNat?.any (fun n => toString n == number)

def kernel (lines : Array String) (marker : String) : IO (Array Row) := do
  let mut code := #[]
  let mut inside := false
  for line in lines do
    if line.startsWith ".visible .entry " then
      if inside then throw (IO.userError "unclosed charge kernel")
      inside := line.contains "apply_pass" && line.contains marker
      if inside && !code.isEmpty then throw (IO.userError "duplicate charge kernel")
    if !inside then continue
    if line == "}" then
      inside := false
      continue
    if line.contains '/' then throw (IO.userError "unsupported comment in charge kernel")
    let parts := line.splitOn ";"
    unless parts.length == 1 || (parts.length == 2 && parts[1]!.trimAscii.isEmpty) do
      throw (IO.userError "multiple instructions on a PTX line")
    -- A vector destination such as {%f1, %f9} writes both registers (vector-write in check_charge_ptx.sh).
    let separator := fun (c : Char) => c.isWhitespace || c == ',' || c == '{' || c == '}'
    let words := (parts.head!.splitToList separator).filter (!·.isEmpty)
    if words.head? != some ".reg" then
      let registers := words.flatMap fun word => word.splitToList (fun c => c == '[' || c == ']' || c == '+')
      unless registers.all canonical do throw (IO.userError s!"unsupported register in {line}")
    if !words.isEmpty then code := code.push words
  if inside || code.isEmpty then throw (IO.userError "incomplete charge kernel")
  return code

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected simulation.ptx")
  let lines ← IO.FS.lines path
  IO.println "import ChargePTX\nopen Sim.Charge"
  extract (← kernel lines "7conductILb0") 0
  extract (← kernel lines "7conductILb1") 2

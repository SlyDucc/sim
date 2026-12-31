import LaunchPTX

open Sim.Launch

-- Only the release compiler's register spelling is valid. In particular %r01 can alias %r1.
private def register (token : String) : Bool :=
  ["%r", "%rd", "%rs", "%p"].any fun start =>
    let n := (token.drop start.length).toString
    token.startsWith start && n.toNat?.any (fun i => toString i == n)

private def checkWrites (code : Array Row) : IO Unit := do
  let mut seen := #[]
  for row in code do
    if row[0]!.startsWith "@" || row[0]!.startsWith "." then continue
    if row[0]! == "mov.b64" && row.length != 3 then throw (IO.userError "unexpected vector write")
    let writes := if row[0]! == "ld.param.v2.u32" then 2 else 1
    for reg in row.tail.take writes do
      unless (reg == "%SPL" || register reg) && !seen.contains reg do
        throw (IO.userError s!"unknown or rewritten register {reg}")
      seen := seen.push reg

private def indices (code : Array Row) (p : Row → Bool) : Array Nat :=
  (Array.range code.size).filter (fun i => p code[i]!)

private def requireReturn (code : Array Row) (branch : Row) : IO Unit := do
  let [_, "bra", target] := branch | throw (IO.userError "missing conditional branch")
  let markers := indices code (· == [target ++ ":"])
  let #[i] := markers | throw (IO.userError "ambiguous return target")
  unless code[i+1]? == some ["ret"] do throw (IO.userError "branch misses return")

private def parameter (code : Array Row) (arg : String) : IO String := do
  let #[["ld.param.u32", reg, _]] := code.filter (·.contains ("[K_param_" ++ arg ++ "]"))
    | throw (IO.userError s!"missing launch argument {arg}")
  return reg

-- Grid.ny is the second 32-bit word of Pass.grid (launch_layout.cu). NVCC can load it alongside Grid.nx.
private def gridHeight (code : Array Row) : Option String := do
  let heights := code.filterMap fun row =>
    match row with
    | ["ld.param.u32", reg, "[K_param_0+4]"] => some reg
    | ["ld.param.v2.u32", _, reg, "[K_param_0]"] => some reg
    | _ => none
  let #[height] := heights | none
  return height

#guard gridHeight #[["ld.param.u32", "%r6", "[K_param_0+4]"]] == some "%r6"
#guard gridHeight #[["ld.param.v2.u32", "%r7", "%r8", "[K_param_0]"]] == some "%r8"
#guard gridHeight #[["ld.param.v2.u32", "%r7", "%r8", "[K_param_0+8]"]] == none

private def start (code : Array Row) : IO Nat := do
  let mut first := 0
  for row in code do
    if row[0]! == "mov.u32" then break
    let supported := match row with
      | [op, _, _] => ["mov.b64", "ld.param.u32", "ld.param.u64", "cvta.to.global.u64", "mov.u64"].contains op
      | ["ld.param.v2.u32", _, _, _] => true
      -- Inlined actions form local addresses before reading the thread index. checkWrites enforces freshness.
      | ["add.u64", dest, "%SPL", "0"] => dest.startsWith "%rd" && register dest
      | [decl, ".align", _, ".b8", _] => decl == ".local" || decl == ".shared"
      | _ => false
    unless supported do
      throw (IO.userError s!"unexpected prologue {row}")
    first := first + 1
  return first

private def checkBounds (name width : String) (body : Array Row) : IO Unit := do
  let rows := body.toList
  IO.println s!"def {name} : List Row := {repr rows}"
  IO.println s!"theorem {name}_bounds (b t l w : Nat) :"
  IO.println s!"    bounds {name} {repr width} b t l w = some (index b t l, tail (index b t l) w) := by"
  if body.size == 7 then
    IO.println "  let i := (b * t % 2^32 + l) % 2^32"
    IO.println "  have h : i = index b t l := Nat.mod_add_mod _ _ _"
    IO.println "  rw [← h]"
  IO.println "  rfl"

private def applyPass (name : String) (code : Array Row) (catalog : Bool) : IO Unit := do
  let first ← start code
  let branches := indices code (fun row => row.head!.startsWith "@")
  let some stop := branches[0]? | throw (IO.userError "missing bounds check")
  let some split := branches[1]? | throw (IO.userError "missing layout check")
  let headRows := code.extract 0 (split+1)
  requireReturn code code[stop]!
  let width ← parameter headRows "1"
  let count ← parameter headRows "2"
  checkBounds name width (code.extract first (stop+1))
  let test := code.extract (stop+1) (split+1)
  let test := if test[0]? == some ["ld.param.u32", count, "[K_param_2]"] then test.extract 1 test.size else test
  let [_, "bra", target] := code[split]! | throw (IO.userError "missing layout branch")
  let #[alt] := indices code (· == [target ++ ":"]) | throw (IO.userError "ambiguous layout target")
  let idx := code[stop-1]![2]!
  let (pos, divisor) := match code[alt+1]? with
    | some ["ld.param.u32", reg, "[K_param_2]"] => (alt+2, reg)
    | _ => (alt+1, count)
  let some [op, _, lhs, rhs] := code[pos]? | throw (IO.userError "missing flat path")
  -- The first flat-path instruction must leave the thread index available for the item calculation.
  checkWrites (headRows ++ code.extract (alt+1) (pos+1))
  -- prepare() uses only the item. Its single world has no row register.
  if !catalog then
    let some ["mov.u32", world, "%ctaid.y"] := code[split+1]? | throw (IO.userError "wrong world row")
    unless register world && world != idx do throw (IO.userError "row overwrites index")
  let expected := if catalog then "rem.u32" else "div.u32"
  unless alt > split+1 && op == expected && lhs == idx && rhs == divisor && register divisor && divisor != idx do
    throw (IO.userError "wrong flat path")
  IO.println s!"def {name}_branch : List Row := {repr test.toList}"
  IO.println s!"theorem {name}_layout (y w n : Nat) :"
  IO.println s!"    layout {name}_branch {repr width} {repr count} y w n = some (flat y w n) := by rfl"

private def phase (name world arg : String) (body : Array Row) : IO Unit := do
  IO.println s!"def {name}Phase : List Row := {repr body.toList}"
  IO.println s!"theorem {name}_active (w v : Nat) :"
  IO.println s!"    activity {name}Phase {repr world} {repr arg} w v = some (w * 68 + 60, v == 0) := by rfl"

private def cooperative (name : String) (code : Array Row) : IO Unit := do
  let first ← start code
  let stop := code.findIdx (fun row => row.head!.startsWith "@")
  unless stop < code.size && stop ≥ first+8 do throw (IO.userError "incomplete activity check")
  checkWrites (code.extract 0 (stop+1))
  requireReturn code code[stop]!
  let body := code.extract first (stop-7)
  let world := body.back![1]!
  if name == "pressure" then
    let #[["mov.u32", _, "%ctaid.x"]] := body | throw (IO.userError "wrong pressure index")
  else
    let downhill := name == "downhill"
    let arg := if downhill then "2" else "1"
    let params := code.extract 0 first
    let x ← parameter params (arg ++ "+16")
    let z ← parameter params (arg ++ "+20")
    let height := if downhill then gridHeight params else none
    if downhill && height.isNone then throw (IO.userError "missing or ambiguous grid height")
    IO.println s!"def {name}Tiles : List Row := {repr body.toList}"
    let h := if downhill then "h" else "1"
    let vars := if downhill then "b x z h" else "b x z"
    IO.println s!"theorem {name}_world ({vars} : Nat) :"
    IO.println s!"    plane {name}Tiles {repr x} {repr z} ({repr height}) b x z {h} ="
    IO.println s!"      some ({repr world}, tileOwner b x z {h}) := by simp [tileOwner] <;> rfl"
  phase name world "K_param_0" (code.extract (stop-7) (stop+1))

private def linear (name : String) (code : Array Row) : IO Unit := do
  let first ← start code
  let branches := indices code (fun row => row.head!.startsWith "@")
  let some stop := branches[0]? | throw (IO.userError "missing bounds check")
  let arg := match name with
    | "pipes" => "0+16"
    | "ticks" => "1"
    | _ => "2"
  let headRows := code.extract 0 (stop+1)
  let width ← parameter headRows arg
  checkWrites headRows
  requireReturn code code[stop]!
  checkBounds name width (headRows.extract first headRows.size)
  let idx := code[stop-1]![2]!
  if name == "ticks" then
    let [["ld.param.u64", base, "[K_param_0]"], _, _] := (headRows.extract 0 first).toList
      | throw (IO.userError "missing clock pointer")
    let step ← parameter headRows "2"
    let tailRows := code.extract (stop+1) code.size
    let [_, _, target] := code[stop]! | throw (IO.userError "missing clock branch")
    unless tailRows.size == 8 && tailRows[6]! == [target ++ ":"] do throw (IO.userError "unexpected clock body")
    checkWrites (code.extract 0 (stop+6))
    IO.println s!"def clockBody : List Row := {repr (tailRows.extract 0 6).toList}"
    IO.println "theorem clock_step (i t n : Nat) :"
    IO.println s!"    clock clockBody {repr base} {repr idx} {repr step} i t n = some (i * 4, advance t n) := by rfl"
  if name == "deferred" then
    let ["mov.b64", base, "K_param_0"] := headRows[0]! | throw (IO.userError "wrong deferred grid")
    let some branch := branches[1]? | throw (IO.userError "missing deferred activity check")
    unless branch == stop+12 do throw (IO.userError "unexpected column instructions")
    checkWrites (code.extract 0 (branch+1))
    requireReturn code code[branch]!
    let body := code.extract (stop+1) (branch-7)
    let world := body.back![1]!
    IO.println s!"def columns : List Row := {repr body.toList}"
    IO.println "theorem column_world (i x z : Nat) :"
    IO.println s!"    column columns {repr base} {repr idx} i x z = some ({repr world}, tileOwner i z x 1) := by"
    IO.println "  simp only [tileOwner, Nat.div_one]; rfl"
    phase name world base (code.extract (branch-7) (branch+1))

private def tokens (line : String) : IO Row := do
  if line == "{" || line == "}" then return [line]
  if line.startsWith "{ .reg " && line.endsWith "}" then return [line]
  let parts := line.splitOn ";"
  unless parts.length == 1 || (parts.length == 2 && parts[1]!.trimAscii.isEmpty) do
    throw (IO.userError s!"multiple instructions on one line {line}")
  let words := (parts.head!.splitToList fun c => c.isWhitespace || c == ',' || c == '{' || c == '}')
  return words.filter (!·.isEmpty)

private def readFile (path group : String) (expected : Nat) (localKernels : List (String × String)) : IO Unit := do
  let mut name := ""
  let mut entries := #[]
  let mut code := #[]
  let mut count := 0
  let mut body := false
  let mut param := 0
  let mut remaining := localKernels
  let lines ← IO.FS.lines path
  unless lines.contains ".target sm_120" do throw (IO.userError "expected SM 120 PTX")
  for raw in lines do
    let line := raw.trimAscii.toString
    if line.isEmpty || line.startsWith "//" then continue
    if line.startsWith ".visible .entry " || line.startsWith ".entry " then
      let symbol := ((line.splitOn " ").getLast!.dropEnd 1).toString
      unless name.isEmpty && !entries.contains symbol do throw (IO.userError "duplicate or unclosed kernel")
      name := symbol
      entries := entries.push symbol
      param := 0
    else if line.contains ".entry" then
      throw (IO.userError "unrecognized entry declaration")
    if name.isEmpty then continue
    if line.contains '/' then throw (IO.userError "unsupported comment in kernel")
    if line.startsWith ".param " then
      let label := (line.splitOn " ").getLast!
      let ident := (((label.splitOn "[").head!).splitOn ",").head!
      unless ident == name ++ "_param_" ++ toString param do throw (IO.userError "wrong parameter order")
      param := param + 1
    if raw == "{" && !body then
      body := true
      continue
    if !body then continue
    if raw == "}" then
      if name.startsWith "_ZN3sim6detail10apply_pass" then
        unless param == 3 do throw (IO.userError "expected three launch parameters")
        applyPass (group ++ toString count) code (name.contains "7prepareI")
        count := count + 1
      else
        let some (marker, role) := remaining.find? (fun p => name.contains p.1)
          | throw (IO.userError s!"unexpected kernel {name}")
        remaining := remaining.filter (·.1 != marker)
        if ["pressure", "downhill", "support"].contains role then cooperative role code else linear role code
      name := ""
      code := #[]
      body := false
    else
      let row ← tokens (line.replace name "K")
      if row.head? != some ".reg" then code := code.push row
  unless name.isEmpty && count == expected && remaining.isEmpty do
    throw (IO.userError s!"incomplete entry list in {path}")

def main (args : List String) : IO Unit := do
  let [env, sim, movement, worlds] := args | throw (IO.userError "expected all four CUDA translation units")
  IO.println "import LaunchPTX\nopen Sim.Launch"
  readFile env "agent" 10 []
  readFile sim "sim" 46 [("15pressure_kernel", "pressure"), ("17pipe_cycle_kernel", "pipes")]
  readFile movement "move" 0 [("15downhill_kernel", "downhill"), ("14support_kernel", "support"),
    ("20support_apply_kernel", "deferred")]
  readFile worlds "worlds" 0 [("13advance_ticks", "ticks")]

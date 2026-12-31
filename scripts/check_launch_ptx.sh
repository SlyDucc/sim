#!/usr/bin/env bash
# Check release entry guards against the launch model, then break each type of guard.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/build/proofs/cuda"
export PATH="$PWD/vendor/proofs/lean/bin:$PWD/vendor/cuda-12.9.1/bin:$PATH"
export LEAN_PATH="$out"

nvcc -std=c++20 -arch=sm_120 -Isrc --ptx tests/simulation/launch_layout.cu -o "$out/layout.ptx"
extract() {
  lean -DwarningAsError=true --run tests/simulation/launch_ptx.lean \
    "$1/environment.ptx" "$1/simulation.ptx" "$1/movement.ptx" "$1/device_worlds.ptx"
}

extract "$out" >"$out/DeviceLaunch.lean"
test "$(grep -c '^theorem ' "$out/DeviceLaunch.lean")" = 123
lean -DwarningAsError=true "$out/DeviceLaunch.lean"

# Keep the instructions valid so the failure must come from the corresponding Lean equation.
bad="$out/altered-launch"
mkdir -p "$bad"
sed -e '0,/setp.ge.u32/s/setp\.ge\.u32/setp.gt.u32/' -e '0,/setp.ne.s32/s/setp\.ne\.s32/setp.eq.s32/' \
  "$out/environment.ptx" >"$bad/environment.ptx"
sed -e '0,/mul.wide.u32/s/\(mul\.wide\.u32.*\), 68;/\1, 64;/' \
  -e '/^\.entry .*pipe_cycle_kernel/,$s/setp\.ge\.u32/setp.gt.u32/' "$out/simulation.ptx" >"$bad/simulation.ptx"
sed -e 's/\(mul\.wide\.[su]32.*\), 68;/\1, 64;/' -e 's/\(mul\.lo\.s32.*\), %r[0-9]*;/\1, 1;/' \
  "$out/movement.ptx" >"$bad/movement.ptx"
sed -e 's/add\.s32/sub.s32/' -e 's/setp\.ge\.u32/setp.gt.u32/' "$out/device_worlds.ptx" >"$bad/device_worlds.ptx"
for unit in environment simulation movement device_worlds; do
  ptxas -arch=sm_120 -o /dev/null "$bad/$unit.ptx"
done
extract "$bad" >"$bad/WrongLaunch.lean"
if lean "$bad/WrongLaunch.lean" >"$bad/equations.log" 2>&1; then
  echo "Lean accepted changed launch guards" >&2
  exit 1
fi
for expr in 'bounds agent0 ' 'layout agent0_branch ' 'activity pressurePhase ' 'bounds pipes ' \
  'plane downhillTiles ' 'plane supportTiles ' 'column columns ' 'activity downhillPhase ' \
  'activity supportPhase ' 'activity deferredPhase ' 'bounds ticks ' 'clock clockBody '; do
  grep -qF "$expr" "$bad/equations.log" || { echo "No failed equation for $expr" >&2; exit 1; }
done

reject() {
  local edit=$1 message=$2
  sed "$edit" "$out/environment.ptx" >"$bad/environment.ptx"
  if extract "$bad" >/dev/null 2>"$bad/extract.log" || ! grep -qF "$message" "$bad/extract.log"; then
    echo "Expected launch extraction failure at $message" >&2
    cat "$bad/extract.log" >&2
    exit 1
  fi
}
reject '0,/ret;/s/ret;/exit;/' 'branch misses return'
reject '0,/mov.u32.*%ctaid.y/s/%ctaid\.y/%ctaid.x/' 'wrong world row'
reject '0,/div\.u32/s/\(div\.u32\s*\)%r[0-9]*, \(%r[0-9]*\),/\1\2, \2,/' 'rewritten register'
reject '0,/mov.u32.*%ctaid.x/s/;/; mov.u32 %r1, 0;/' 'multiple instructions'
reject '0,/mov.u32.*%ctaid.x/s/^\(.*%ctaid.x;\)/\1\n\tmov.b64 {%r3, %r4}, 0;/' 'unexpected vector write'
reject '0,/add.u64.*%SPL, 0;/s/%SPL, 0;/%SPL, 8;/' 'unexpected prologue'
reject '0,/add.u64.*%SPL, 0;/s/\(add.u64.*%SPL, 0;\)/\1\n\t\1/' 'rewritten register'
echo "Lean checked 62 CUDA entries. All altered launch controls failed."

#!/usr/bin/env bash
# Check the signed update from both CUDA launch layouts in each charge kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/build/proofs/cuda"
export LEAN_PATH="$out"
export PATH="$PWD/vendor/proofs/lean/bin:$PATH"
ptx="$out/simulation.ptx"

extract() {
  lean -DwarningAsError=true --run tests/chemistry/charge_ptx.lean "$1"
}

extract "$ptx" >"$out/DeviceCharge.lean"
test "$(grep -c '^theorem charge' "$out/DeviceCharge.lean")" = 4
lean -DwarningAsError=true "$out/DeviceCharge.lean"

# A different but valid operation must fail the equation for each path.
sed 's/add\.rn\.f32/mul.rn.f32/g' "$ptx" >"$out/wrong-sum.ptx"
extract "$out/wrong-sum.ptx" >"$out/WrongCharge.lean"
if lean "$out/WrongCharge.lean" >"$out/wrong-sum.log" 2>&1; then
  echo "Lean accepted multiplication in place of addition" >&2
  exit 1
fi
for path in 0 1 2 3; do
  grep -qF "evaluate charge$path f dt delta q" "$out/wrong-sum.log"
done

reject() {
  local name=$1 edit=$2 message=$3
  sed "$edit" "$ptx" >"$out/$name.ptx"
  if extract "$out/$name.ptx" > /dev/null 2>"$out/$name.log" || ! grep -qF "$message" "$out/$name.log"; then
    echo "Expected $name to fail at '$message'" >&2
    cat "$out/$name.log" >&2
    exit 1
  fi
}

reject extra-charge '/cvt\.rni\.s32\.f32/s/;/; mov.u32 %r2, 0;/' 'multiple instructions'
reject truncate 's/cvt\.rni\.s32\.f32/cvt.rzi.s32.f32/g' 'expected both charge paths'
reject wrong-delta '/cvt\.rn\.f32\.s32/s/, %r[0-9]*;/, %r1;/' 'charge accumulator'
reject wrong-byte '/cvt\.s16\.s8/s/, %rs[0-9]*;/, %rs10;/' 'charge byte'
reject wrong-tick 's/+528\]/+536]/g' 'unexpected tick operand'
reject wrong-gap 's/sub\.s32/add.s32/g' 'expected face difference'
overwrite='s/\(%f[0-9]*, %f[0-9]*\), 0f40400000;/&\n\tmov.b64 {\1}, 0;/'
reject vector-write "$overwrite" 'unexpected tick operand'
rate='\(%f\)\([0-9]*\), %f[0-9]*, 0f40400000;'
reject register-alias "s|$rate|&\\n\\tmov.b32 \\10\\2, 0;|" 'unsupported register'
reject register-comment "s|$rate|&\\n\\tmov.b32 \\1\\2/*tick*/, 0;|" 'unsupported comment'
echo "All four CUDA charge updates matched Lean. All altered paths failed."

#!/usr/bin/env bash
# Compile the release kernels without a GPU. Check the launch, settlement and charge rules with Lean.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/vendor/proofs/lean/bin:$PWD/vendor/cuda-12.9.1/bin:$PATH"
out="$PWD/build/proofs/cuda"
mkdir -p "$out"
export LEAN_PATH="$out"
cmake -S . -B "$out" --fresh -DCMAKE_BUILD_TYPE=Release -DSIM_BUILD_TESTS=OFF \
  -DSIM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_FLAGS="--keep --keep-dir=$out"
ptx="$out/environment.ptx"
rm -f "$ptx" "$out/simulation.ptx" "$out/movement.ptx" "$out/device_worlds.ptx"
cmake --build "$out" --target sim_cuda --clean-first --parallel 2

c++ -std=c++20 -Wall -Wextra -Wpedantic -Isrc tests/agents/thermal_ptx.cpp -o "$out/thermal_ptx"
(
  cd proofs
  for module in Binary32 Thermal Charge ChargePTX Launch LaunchPTX; do
    lean -DwarningAsError=true -o "$out/$module.olean" "$module.lean"
  done
)
"$out/thermal_ptx" <"$ptx" >"$out/Device.lean"
lean -DwarningAsError=true "$out/Device.lean"

# A second operation on a store line must not disappear during translation.
sed '/st\.global\.f32/s/;/; mov.b32 %f1, 0f00000000;/' "$ptx" >"$out/extra.ptx"
if "$out/thermal_ptx" <"$out/extra.ptx" > /dev/null 2>"$out/extra.log" ||
  ! grep -qF "multiple instructions" "$out/extra.log"; then
  cat "$out/extra.log" >&2
  exit 1
fi

# A valid translation with the wrong arithmetic must fail at the named equality.
for path in 0 1; do
  awk -v path="$path" '
    /0f3F59999A/ { ++block; product = 0 }
    block && /mul\.rn\.f32/ { ++product }
    block == 1 && path == 0 { sub("0f3F59999A", "0f3E19999A") }
    block == 2 && path == 1 && product == 3 { sub("mul.rn.f32", "add.rn.f32") }
    { print }
  ' "$ptx" | "$out/thermal_ptx" >"$out/Wrong$path.lean"
  log="$out/wrong-$path.log"
  if lean "$out/Wrong$path.lean" >"$log" 2>&1 || ! grep -qF "path$path f x = settle f x" "$log"; then
    cat "$log" >&2
    exit 1
  fi
done
echo "Both CUDA settlement paths matched Lean. Both altered paths failed."
scripts/check_charge_ptx.sh
scripts/check_launch_ptx.sh

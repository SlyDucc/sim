#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/vendor/proofs/lean/bin:$PWD/vendor/proofs/esbmc/bin:$PATH"
export LEAN_PATH="$PWD/build/proofs"
mkdir -p "$LEAN_PATH"

(
  cd proofs
  lean --version
  for module in Transport Placement Relaxation BFloat16; do
    lean -DwarningAsError=true -o "$LEAN_PATH/$module.olean" "$module.lean"
  done
  lean -DwarningAsError=true Check.lean
)

esbmc --version
check() {
  local name=$1 input=$2 log="build/proofs/$1.log"
  shift 2
  echo "Checking $name"
  if ! timeout 180s esbmc "$input" -I src --std c++20 --no-abstracted-cpp-includes --bitwuzla \
         --floatbv --overflow-check --unwind 10 --quiet "$@" >"$log" 2>&1 ||
     ! grep -q '^VERIFICATION SUCCESSFUL' "$log" || ! grep -q 'PASSED.*main\.assertion' "$log"; then
    cat "$log" >&2
    return 1
  fi
}

check actions tests/agents/actions_proof.cpp
for agents in 1 3 4 8; do
  check "floor-$agents" tests/agents/floor_proof.cpp --no-library -DAGENTS="$agents"
done
check owner tests/movement/owner_proof.cpp
for shape in 4x4x4 10x8x6 16x10x16; do
  IFS=x read -r x y z <<<"$shape"
  check "owner-$shape" tests/movement/owner_proof.cpp -DSIZE_X="$x" -DSIZE_Y="$y" -DSIZE_Z="$z"
done
check slide tests/movement/slide_proof.cpp
check resolve tests/movement/resolve_proof.cpp
check resolve-powder tests/movement/resolve_proof.cpp -DPOWDER
check exchange tests/movement/exchange_proof.cpp
check cycle tests/fluids/cycle_proof.cpp
check relaxation tests/fluids/relaxation_proof.cpp
check threshold tests/fluids/threshold_proof.cpp
check bfloat16 tests/worlds/bfloat16_proof.cpp
echo "Physics proofs passed."

#!/usr/bin/env bash
# Keep the CUDA compiler and architecture out of the CPU build cache.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
local_nvcc="$root/vendor/cuda-12.9.1/bin/nvcc"
if [[ -z "${CUDACXX:-}" && -x "$local_nvcc" ]]; then
  export CUDACXX="$local_nvcc"
fi
cmake -S "$root" -B "$root/build/cuda" -DSIM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native "$@"
cmake --build "$root/build/cuda" -j
ctest --no-tests=error --test-dir "$root/build/cuda" --output-on-failure

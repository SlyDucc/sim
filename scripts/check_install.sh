#!/usr/bin/env bash
# Verify the installed API from a C++ project that has no source-tree include paths.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
case "${1:-}" in
  cpp|cuda) build="$root/build/$1" ;;
  *) echo "Usage: $0 cpp|cuda" >&2; exit 2 ;;
esac
if [[ ! -d "$build" || ! -f "$build/CMakeCache.txt" ]]; then
  echo "Run the build script first." >&2
  exit 1
fi
if [[ "$1" == cuda && -z "${CUDAToolkit_ROOT:-}" ]]; then
  compiler="$(sed -n 's|^CMAKE_CUDA_COMPILER:FILEPATH=||p' "$build/CMakeCache.txt")"
  if [[ -n "$compiler" ]]; then
    export CUDAToolkit_ROOT="$(dirname "$(dirname "$compiler")")"
  fi
fi
cmake --install "$build" --prefix "$build/install"
cmake -S "$root/tests/worlds" -B "$build/client" --fresh -DCMAKE_PREFIX_PATH="$build/install"
cmake --build "$build/client"
"$build/client/generation_client"
"$build/client/worlds_client"
"$build/client/environment_client"

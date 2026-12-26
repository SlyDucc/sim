#!/usr/bin/env bash
# Configure, build, and test the C++ code in src/. Output goes to build/cpp/.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$root" -B "$root/build/cpp" "$@"
cmake --build "$root/build/cpp" -j
ctest --no-tests=error --test-dir "$root/build/cpp" --output-on-failure

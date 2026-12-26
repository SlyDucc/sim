#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
target="$root/vendor/proofs"
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
  echo "Install Lean and ESBMC on PATH. The packaged tools require Linux x86_64." >&2
  exit 1
fi
if [[ -x "$target/lean/bin/lean" && -x "$target/esbmc/bin/esbmc" ]]; then
  echo "Proof tools already present in $target"
  exit 0
fi
if [[ -e "$target" ]]; then
  echo "Check the incomplete installation at $target." >&2
  exit 1
fi

mkdir -p "$root/vendor"
stage="$(mktemp -d "$root/vendor/.proofs-XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
cd "$stage"
mkdir tools

unpack() {
  local url=$1 digest=$2 file=${1##*/}
  curl --proto '=https' --proto-redir '=https' --retry 3 -fsSL "$url" -o "$file"
  echo "$digest  $file" | sha256sum --check
  cmake -E tar xf "$file"
}

toolchain=$(<"$root/proofs/lean-toolchain")
lean=${toolchain##*:v}
unpack "https://github.com/leanprover/lean4/releases/download/v$lean/lean-$lean-linux.tar.zst" \
  dd354d8f12414de3ca9c53290c70c38f4272bd6d6c9b659da24fd3438873bea1
unpack https://github.com/esbmc/esbmc/releases/download/v8.9/esbmc-linux.zip \
  883c96da91183c53225a1b8d063e9351f8e7049c6add30d2eb6dbfe13add90c3
mv "lean-$lean-linux" tools/lean
mv release tools/esbmc
tools/lean/bin/lean --version
tools/esbmc/bin/esbmc --version
mv -T tools "$target"

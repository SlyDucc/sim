#!/usr/bin/env bash
# Install the CUDA 12.9.1 build and test tools locally without changing the NVIDIA driver.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
target="$root/vendor/cuda-12.9.1"
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
  echo "The local CUDA packages support Linux x86_64. Use an installed toolkit on other platforms." >&2
  exit 1
fi
if [[ -x "$target/bin/nvcc" && -x "$target/bin/compute-sanitizer" ]]; then
  echo "CUDA tools already present in $target"
  exit 0
fi
if [[ -e "$target" ]]; then
  echo "Check the incomplete installation at $target before installing CUDA." >&2
  exit 1
fi

mkdir -p "$root/vendor"
stage="$(mktemp -d "$root/vendor/.cuda-XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/toolkit"
base=https://developer.download.nvidia.com/compute/cuda/redist

# Versions and SHA-256 digests come from NVIDIA's redistrib_12.9.1.json.
while read -r component version digest; do
  file="$component-linux-x86_64-$version-archive.tar.xz"
  curl --proto '=https' --retry 3 -fsSL "$base/$component/linux-x86_64/$file" -o "$stage/$file"
  (cd "$stage" && echo "$digest  $file" | sha256sum --check)
  tar -xJf "$stage/$file" -C "$stage/toolkit" --strip-components=1
done <<'PACKAGES'
cuda_cccl 12.9.27 8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa
cuda_cudart 12.9.79 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
cuda_nvcc 12.9.86 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
cuda_sanitizer_api 12.9.79 e23aad21132ff58b92a22aad372a7048793400b79c625665d325d4ecec6979bf
PACKAGES

ln -s lib "$stage/toolkit/lib64"
"$stage/toolkit/bin/nvcc" --version
"$stage/toolkit/bin/compute-sanitizer" --version
mv -T "$stage/toolkit" "$target"

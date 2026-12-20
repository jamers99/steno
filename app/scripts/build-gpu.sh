#!/usr/bin/env bash
# Build Steno Live with Vulkan GPU support, without installing anything system-wide.
#
# Running the GPU build only needs a Vulkan driver (part of every modern GPU driver).
# Building it also needs the Vulkan C headers; if they aren't installed, this fetches
# them into .vulkan-sdk/ and points the build there.
set -euo pipefail
cd "$(dirname "$0")/.."

sdk="$PWD/.vulkan-sdk"
if [[ -z "${VULKAN_SDK:-}" ]]; then
  if [[ ! -f /usr/include/vulkan/vulkan.h ]]; then
    loader=$(ls /usr/lib/libvulkan.so.1.* /usr/lib/x86_64-linux-gnu/libvulkan.so.1.* 2>/dev/null | head -1 || true)
    version=$(basename "${loader:-libvulkan.so.1.4.300}" | sed -E 's/libvulkan\.so\.1\.([0-9]+)\.([0-9]+).*/1.\1.\2/')
    if [[ ! -f "$sdk/include/vulkan/vulkan.h" ]]; then
      echo "Fetching Vulkan headers v$version into $sdk"
      rm -rf "$sdk/src"
      git clone -q --depth 1 --branch "v$version" https://github.com/KhronosGroup/Vulkan-Headers "$sdk/src"
      mkdir -p "$sdk/include"
      cp -r "$sdk/src/include/." "$sdk/include/"
    fi
    export CPATH="$sdk/include${CPATH:+:$CPATH}"
    export BINDGEN_EXTRA_CLANG_ARGS="-I$sdk/include ${BINDGEN_EXTRA_CLANG_ARGS:-}"
  fi
  # whisper.cpp's build looks for the loader under $VULKAN_SDK/lib.
  mkdir -p "$sdk/lib"
  for dir in /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib64; do
    [[ -e $dir/libvulkan.so ]] && ln -sf "$dir/libvulkan.so" "$sdk/lib/libvulkan.so" && break
  done
  export VULKAN_SDK="$sdk"
fi
command -v glslc >/dev/null || { echo "glslc not found: install shaderc (Arch) or glslc (Debian/Ubuntu)" >&2; exit 1; }

# `build-gpu.sh test` runs the unit tests with the same setup.
cmd=build
[[ ${1:-} == test ]] && { cmd=test; shift; }
cargo "$cmd" --release --features vulkan "$@"

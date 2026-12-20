#!/bin/sh
# Compile compute shaders to SPIR-V: build.sh OUTDIR [engine]
set -e
out=${1:?output directory}
mkdir -p "$out"
here=$(dirname "$0")
for f in "$here"/*.comp; do
  # The optional flash-next target compiles its own shader variants.
  case "${2-}:${f##*/}" in
    engine:flash_*.comp|engine:gguf_q8_0.comp) continue ;;
  esac
  glslc --target-env=vulkan1.3 -O -I"$here" "$f" -o "$out/$(basename "$f" .comp).spv"
done

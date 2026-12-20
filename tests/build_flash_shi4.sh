#!/bin/bash
set -eu
mkdir -p build/shi
cp build/spv/{fit_rotate,fit_stats,quant,gemv_shi4}.spv build/shi/
# Reduced fitting budget for the on-demand experiment, three row scales.
sed 's/uint c = 0; c < 13; ++c/uint c = 3; c < 12; c += 4/' src/shaders/fit_rows.comp > build/shi/fit.comp
glslc --target-env=vulkan1.3 -O -Isrc/shaders build/shi/fit.comp -o build/shi/fit_rows.spv
"${CXX:-c++}" -O3 -std=c++20 -shared -fPIC -Isrc -I"$1" tests/flash_shi4_runtime.cpp src/vk.cpp src/vk_fit.cpp -L"$2" -Wl,-rpath,'$ORIGIN' -lggml-base -lvulkan -o build/shi/native.so

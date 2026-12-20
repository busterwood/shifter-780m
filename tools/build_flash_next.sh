#!/bin/sh
# Usage: build_flash_next.sh BUILD_DIR GGML_INCLUDE_DIR GGML_LIBRARY_DIR
set -eu
build=${1:?build directory}
include=${2:?ggml include directory matching the installed libggml-base}
lib=${3:?ggml library directory}
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
mkdir -p "$build"
for pair in 'flash_verify verify' 'flash_index_mm index_mm' 'flash_router router' 'flash_split split' 'flash_hc_up hc_up' \
            'flash_repack repack' 'flash_select select' 'flash_index index' 'flash_gemv gemv' \
            'flash_moe moe' 'flash_group group' 'flash_gdn gdn' 'flash_tile tile' \
            'flash_attention attention' 'gguf_q8_0 q8' 'gemv_bf16 bf16' 'flash_next_expert expert' \
            'flash_next_swiglu swiglu' 'flash_decode decode' 'flash_pack pack' 'flash_qsa qsa' \
            'flash_dense dense' 'flash_gemm gemm' 'gemm_bf16 bf16mm'; do
    set -- $pair
    glslc --target-env=vulkan1.3 -O -I"$root/src/shaders" "$root/src/shaders/$1.comp" -o "$build/$2.spv"
done
glslc --target-env=vulkan1.3 -DFLASH_VERIFY4 -O -I"$root/src/shaders" "$root/src/shaders/gguf_q8_0.comp" -o "$build/verify4.spv"
glslc --target-env=vulkan1.3 -DROUTED_JOBS -O -I"$root/src/shaders" "$root/src/shaders/flash_down.comp" -o "$build/down.spv"
glslc --target-env=vulkan1.3 -DROUTED_JOBS -DFLASH_SINGLE_JOB -O -I"$root/src/shaders" "$root/src/shaders/flash_down.comp" -o "$build/down-single.spv"
glslc --target-env=vulkan1.3 -DROUTED_JOBS -O -I"$root/src/shaders" "$root/src/shaders/flash_iqfast.comp" -o "$build/iq.spv"
glslc --target-env=vulkan1.3 -DROUTED_JOBS -DFLASH_SINGLE_JOB -O -I"$root/src/shaders" "$root/src/shaders/flash_iqfast.comp" -o "$build/iq-single.spv"
for shader in gguf_q8_0 flash_next_expert; do
    glslc --target-env=vulkan1.3 -DROUTED_JOBS -O -I"$root/src/shaders"         "$root/src/shaders/$shader.comp" -o "$build/jobs-$shader.spv"
done
# FLASH_ARCH_FLAGS is an optional space-separated list of CPU feature flags.
# shellcheck disable=SC2086
"${CXX:-c++}" -O3 ${FLASH_ARCH_FLAGS:-} -ffp-contract=off -shared -fPIC -std=c++20 -I"$include" -I"$root/src" \
    "$root/src/flash_next.cpp" "$root/src/vk.cpp" -L"$lib" -Wl,-rpath,'$ORIGIN' \
    -lggml-base -lvulkan -o "$build/fn.so"

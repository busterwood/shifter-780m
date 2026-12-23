#!/bin/sh
# Build the pre-W8A16 FP16 baseline engine + SPIR-V and the matching
# test_vit_vision driver from a git ref (default: HEAD) in a worktree.
# Used by tests/test_vit_w8a16.py for baseline accuracy, performance, LLM
# regression and VLM end-to-end comparisons.
#   tools/build_vit_baseline.sh [OUT_DIR] [REF]
# Outputs:
#   OUT_DIR/engine, OUT_DIR/spv/, OUT_DIR/test_vit_vision
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${1:-"$root/build-baseline"}
ref=${2:-HEAD}
case "$out" in
  /*) ;;
  *) out="$root/$out" ;;
esac
wt="$out/src"
jobs=${JOBS:-$(nproc 2>/dev/null || echo 4)}

if [ -e "$wt" ]; then
  echo "error: worktree path already exists: $wt (remove $out first)" >&2
  exit 1
fi
mkdir -p "$out"

cleanup() {
  git -c safe.directory="$root" -C "$root" worktree remove --force "$wt" >/dev/null 2>&1 || true
}
trap cleanup EXIT

git -c safe.directory="$root" -C "$root" worktree add --detach "$wt" "$ref"
make -C "$wt" -j"$jobs" build/engine build/spv/.stamp

cp "$wt/build/engine" "$out/engine"
rm -rf "$out/spv"
cp -R "$wt/build/spv" "$out/spv"

# Build the same multi-image driver against the baseline VisionModel.  The
# public VisionModel API is unchanged, so the current driver source compiles
# against the old headers/object (it is copied into the worktree so the
# relative include resolves to the baseline src/vision.hpp).
cp "$root/bench/test_vit_vision.cpp" "$wt/bench/test_vit_vision.cpp"
${CXX:-g++} -O2 -g -std=c++20 -I"$wt/third_party" \
  "$wt/bench/test_vit_vision.cpp" "$wt/build/vision.o" "$wt/build/vk.o" \
  -o "$out/test_vit_vision" -lvulkan

echo "baseline engine:        $out/engine"
echo "baseline spv:           $out/spv"
echo "baseline test_vit_vision: $out/test_vit_vision"

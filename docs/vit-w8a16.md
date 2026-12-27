# ViT W8A16: weight-only INT8 projection weights (FP16 activations)

Status: implemented on branch `mmproj-w8a16` (based on `master`). The final
scheme uses symmetric INT8 weights with **32-column block scales**. Earlier
per-row, 128-column and 64-column trials missed at least one accuracy gate on
GPU (see below). The block-32 build passes the GPU accuracy gates, the
load-report checks, the probe-integration checks, the text-only LLM
regression, the VLM HTTP end-to-end check, the performance gate and the
external-VRAM drop check. All measured results are recorded below.

## Goal

Save ViT weight memory without losing quality and without touching any
shared (LLM-side) code.  W8A16 uses a weight-only quantization approach:
the existing ViT-local FP16 cooperative-matrix kernel family is kept,
and only the middle-block projection weights are stored as INT8 codes
plus FP32 block scales. Activations stay FP16/FP32 exactly as on master,
so no activation quantization, no H128 rotation, no A8 scratch, no
protected-A8/outlier lists, and no `ffPad_` bump (stays 4320) are needed.

## Scheme

- **Quantization** (CPU, deterministic, at `load_mmproj()` time): each
  weight row is split into 32-column blocks along `K` (matching the KS=32
  GEMM tile). All quantized `K` values (`1152`, `4320`) are exact multiples
  of 32, so every block is full. For every block `s = max|block| / 127`
  (FP32), codes `q = clamp(round(w / s), -127, 127)` (INT8). An all-zero
  block gets `scale = 0` and all-zero codes. No Hadamard rotation and no
  padding tricks.
- **Storage layout**: `rows * cols` INT8 codes followed by
  `ceil(cols / 32) * rows` FP32 block scales in **block-major** order
  `[block][row]`, the whole tensor 256-byte aligned. `Weight.scale == 0` is
  the FP16 sentinel: the tensor is plain FP16 and the shader path is
  bit-identical to master.
- **Push block**: the ViT-local `VitGemmPush` grows from 56 to 64 bytes
  (`w, x, y, bias, residual, scale, K, rows, T, geluD`), still inside the
  64-byte push-constant bucket. `geluD` is the fused-GELU cutoff (0 when
  unused), and `scale` is the address of the FP32 block-scale buffer (0 for
  FP16 tensors).
- **Shader decode**: INT8 codes are staged into LDS with `V4` row loads
  (16 bytes per thread per tile, byte stride `K`), sign-extended to exact
  FP32 with `bitfieldExtract` (`i8x4_to_f4`, no hidden 127 factor),
  multiplied by the FP32 block scale for the current tile (one scale per
  KS=32 tile, prefetched alongside the next weight tile), then packed to
  FP16. The existing FP32 `+ bias + residual` (and optional fused-GELU)
  epilogue is unchanged; no extra epilogue scale is applied. At `scale == 0`
  the shader takes the unchanged FP16 path, including the `FUSE_GELU`
  specialization used by the cooperative-matrix encoder.

### Why block scales

The first implementation used one scale per full row, as originally
specified. The kernel probe passed (`cos = 1.000000`), but the end-to-end
accuracy gate failed on real weights (`mmproj-BF16.gguf`, RADV):

| Image | Per-row global / min-tok | Block-128 global / min-tok | Block-64 global / min-tok | Block-32 global / min-tok | Gate |
|---|---:|---:|---:|---:|---|
| `32x32` photo | 0.943774 / 0.943774 | 0.997536 / 0.997536 | 0.988701 / 0.988701 | 0.999789 / 0.999789 | global >= 0.998 |
| `1024x1024` photo | 0.999497 / 0.961067 | 0.999800 / 0.981265 | 0.999864 / 0.988414 | 0.999885 / 0.988833 | min >= 0.98 |
| `1024x1024` text | 0.999681 / 0.840332 | 0.999876 / 0.973874 | 0.999879 / 0.988676 | 0.999914 / 0.993869 | min >= 0.98 |

A single large weight outlier in a row forced a coarse step for much of the
row. Block-128 localized each outlier to its block and fixed the global
`32x32` gate and photo min-token gate, but still narrowly missed two gates
(`32x32` global by 0.00046, text min-token by 0.0061). Block-64 then fixed
both `1024x1024` min-token gates (`0.9884` / `0.9887`), but the single-token
`32x32` embedding moved further from baseline (`0.988701 < 0.998`) through
the nonlinear 25-block stack. Block-32 is the finest granularity that still
matches the KS=32 tile and passes all gates (`32x32` global `0.999789`);
it adds ~24 MB more FP32 scales than block-64 while keeping the scheme
ViT-local and rotation-free.

## FP16 boundaries

Only blocks `blk.1 .. blk.25` (25 blocks) are quantized, each with its
four projections (`attn_qkv` 3456x1152, `attn_out` 1152x1152,
`ffn_up` 4320x1152, `ffn_down` 1152x4320). Everything else stays FP16
(`scale = 0`):

- `blk.0` and the last block `blk.26`,
- `patch_embd`, the merger projections `mm.0` (4608x4608) / `mm.2`
  (2048x4608),
- all biases and layer norms (FP32).

`ffn_up` rows `[4304, 4320)` and `ffn_down` columns `[4304, 4320)` are
zero padding (legacy `ffPad_ = 4320`, FFN hidden 4304): all-zero rows or
blocks get `scale = 0` and decode to exact zeros, so the padding is
preserved. All quantized `K` dimensions are multiples of 32 (`1152 = 36*32`,
`4320 = 135*32`), so no partial scale block exists.

## Memory

Fixed Qwen4 ViT layout (27 blocks, hidden 1152, ffPad 4320):

| | legacy FP16 | W8A16 block-32 |
|---|---|---|
| weight arena | ~888.9 MB | ~555.0 MB |
| scratch (1024x1024) | ~271.1 MB | ~271.1 MB (unchanged, no A8) |
| net VRAM+GTT saved | — | ~333.8 MB |

The INT8 codes take ~382.6 MB (25 quantized blocks) and FP32 block scales
take ~47.7 MB; total arena is ~555.0 MB versus ~888.9 MB legacy FP16
(~333.8 MB saved including arena alignment). The scratch layout is exactly
master's, so `net == weight saving`. With `LOAD_MMPROJ=quant+w8a16` the
engine prints:

```
mmproj [quant+w8a16]: weight arena 888.9 MB (legacy FP16) -> 555.0 MB (INT8 block-32 FP32 scales), saved 333.8 MB
mmproj [quant+w8a16]: scratch 271.1 MB (legacy 271.1 MB, no A8), net VRAM saved 333.8 MB
```

(`SHAPE_MMPROJ=1` additionally logs every tensor's rows/cols/bytes; for
quantized tensors `bytes` includes both codes and block scales.)

## Accuracy and performance

Gates (enforced by `tests/test_vit_w8a16.py`):

- kernel probe: cosine >= 0.9999 for INT8 modes, FP16 sentinel path within
  `2e-3` max abs of the FP32 CPU reference;
- encoder accuracy vs FP16 baseline: global cosine >= 0.998, min per-token
  cosine >= 0.98, rel_l2 < 0.16;
- performance: encode time <= 1.05x FP16 baseline at 512x512 and
  1024x1024 (`VIT_PERF=1`; pooled warm median across ABBA-ordered
  baseline/new processes to cancel clock drift);
- LLM regression: greedy text output must match the baseline exactly.

Local verification (no GPU on this machine; `/dev/dri` absent):

- full build clean (`make -j$(nproc)`), all shaders compile;
- `LOAD_MMPROJ`/`SHAPE_MMPROJ` report parsing unit tests pass;
- kernel probe on lavapipe (`device=llvmpipe ... coop=0 ->
  vit_gemm_f16_rdna2`), T=1 lines: all 20 (shape, dtype, mode)
  combinations PASS, cos = 1.000000 (worst i8 max|d| is FP16 rounding of
  the dequantized block-scaled weight);
- T >= 256 fails under lavapipe **identically on master's shaders**
  (subgroup-emulation bug in llvmpipe), so it is environmental, not a
  W8A16 regression; the GPU-gated Python tests skip without `/dev/dri`.

GPU-box accuracy measurements (`mmproj-BF16.gguf`, RADV, block-32):

| size | tag | tokens | global_cos | min_tok_cos | rel_l2 | max_abs |
|---|---:|---:|---:|---:|---:|---:|
| `32x32` | photo | 1 | 0.999789 | 0.999789 | 0.02470 | 0.006358 |
| `32x64` | photo | 2 | 0.999943 | 0.999933 | 0.01077 | 0.006561 |
| `64x32` | photo | 2 | 0.999949 | 0.999950 | 0.01231 | 0.005462 |
| `64x64` | photo | 4 | 0.999976 | 0.999972 | 0.00715 | 0.003904 |
| `256x256` | photo | 64 | 0.999960 | 0.999644 | 0.00890 | 0.008731 |
| `512x512` | photo | 256 | 0.999937 | 0.998669 | 0.01128 | 0.02185 |
| `1024x1024` | photo | 1024 | 0.999885 | 0.988833 | 0.01516 | 0.04678 |
| `2048x2048` | photo | 4096 | 0.999921 | 0.990396 | 0.01265 | 0.02395 |
| `256x256` | text | 64 | 0.999921 | 0.999103 | 0.01321 | 0.009424 |
| `1024x1024` | text | 1024 | 0.999914 | 0.993869 | 0.01332 | 0.06784 |

Load report on GPU: `arena 888.9 -> 555.0 MB (saved 333.8); scratch
271.1 MB (unchanged); net 333.8 MB`, matching the expected layout.
`TestVitW8A16ProbeIntegration` also passes `layers_per_submit_consistency`
(`ENGINE_VIT_LAYERS_PER_SUBMIT=0/1`) and
`scratch_reuse_sequence_repeat_and_fresh_match` (repeat/history and fresh
process bit-identical, scratch grows only for the first `4096`-patch encode).

Model regressions on GPU (`Qwen4-35B-A3B-SHI4.gguf` with the IQ4_NL PLE
engram):

- `TestVitW8A16LlmRegression`: greedy tokens match baseline exactly, logits
  pass `cosine > 0.999999` / allclose `1e-4`, and the new path emits no
  mmproj reports.
- `TestVitW8A16EndToEnd` (`--mmproj mmproj-BF16.gguf`): OCR returns
  `VISION\n42` on both baseline and W8A16; `photo` and `grid` descriptions
  are semantically equivalent (`0.923` / `0.844` similarity, different
  wording but same objects/colors). The PLE engram lives outside the model
  directory in this setup, so the tests take it via `VIT_ENGRAM`.

### OCRBench small-sample parity

The local 100-image OCRBench sample (`ocrbench_sample/`, 10 images for each
of the 10 question types, scored by `testdata/eval_vision_diff.py` against
the FP16 baseline and both INT8 paths on the same Qwen4 model and engram):

| Engine | Correct | Accuracy | vs FP16 | Regressions vs FP16 |
|---|---:|---:|---:|---:|
| FP16 baseline (both branches) | 82/100 | 82.0% | — | — |
| W8A16 | 83/100 | 83.0% | +1 | 0 |

The two FP16 baseline runs produced bit-identical predictions on all 100
items, so the comparison is deterministic. Per question type, W8A16
matches FP16 on 9 categories and improves Handwriting by 1
(7/10 -> 8/10). Specifically, W8A16 fixes ID 155 (handwriting
grimy -> grimly, GT grimly) and keeps the other 17 FP16 failures,
with no regressions. Overall, OCRBench confirms that W8A16 is at parity
with FP16 (83 vs 82). End-to-end request latency in the sample was
comparable: total 583.0 s for FP16 vs 589.5 s for W8A16 (median per
image 1.22 s vs 1.20 s), consistent with the dedicated performance gate
above.

Performance (`VIT_PERF=1`, warm median of 5 encodes, single loaded model):

| size | baseline_ms | new_ms | ratio | gate |
|---|---:|---:|---:|---|
| `512x512` | 309.79 | 319.68 | 1.032x | <= 1.05x (pass) |
| `1024x1024` | 2216.35 | 2283.30 | 1.030x | <= 1.05x (pass) |

Load overhead (`wall - encode`, 32x32, includes engine startup and CPU
quantization): baseline `1232.8 ms` (wall `1288.2 ms`, encode `55.36 ms`),
new `1014.8 ms` (wall `1076.2 ms`, encode `61.40 ms`). Startup noise
dominates this probe; there is no measurable load-time regression.

External VRAM+GTT (`VIT_MEASURE_VRAM=1`, amdgpu sysfs peak delta at
`1024x1024`): baseline `1227.8 MB`, new `894.0 MB`, measured drop
`333.9 MB`, matching the logged net saving `333.8 MB` within sampler noise
(`332` shapes reported with `SHAPE_MMPROJ=1`).

## Test commands

All results below were measured on the 780M with `Qwen4-35B-A3B-SHI4.gguf`
plus `Qwen4-35B-A3B-engram-IQ4_NL.gguf` and `mmproj-BF16.gguf`.

```sh
# Build and FP16 baseline engine
make -j"$(nproc)"
tools/build_vit_baseline.sh build-baseline master

# Export test inputs once; VIT_MMPROJ accepts mmproj-F16.gguf or mmproj-BF16.gguf
export VIT_MMPROJ=/path/to/mmproj-BF16.gguf
export VIT_MODEL=/path/to/Qwen4-35B-A3B-SHI4.gguf
export VIT_ENGRAM=/path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf
export VIT_E2E=1
export VIT_TEST_2048=1 VIT_PERF=1 VIT_MEASURE_VRAM=1   # optional full runs

# Kernel probe + unit/GPU-gated tests
make test-vit-w8a16
.venv/bin/python -m unittest -v tests/test_vit_w8a16.py

# Optional targeted runs
.venv/bin/python -m unittest -v tests.test_vit_w8a16.TestVitW8A16ProbeIntegration
```

`VIT_E2E=1`, `VIT_PERF=1` and `VIT_MEASURE_VRAM=1` independently enable the optional end-to-end HTTP, performance-comparison and sysfs-VRAM tests; leave a flag unset to skip its test.

When `VIT_MMPROJ` is unset, `mmproj-F16.gguf` and `mmproj-BF16.gguf` are auto-discovered under `models/`. Model tests default to `--capacity 4096` (override with `VIT_CAPACITY=N`); `VIT_MODEL`/`VIT_ENGRAM` configure the optional LLM regression and VLM end-to-end checks (an explicitly set `VIT_ENGRAM` must exist or the test fails immediately; in the 780M setup the table lives under `/mnt/ssd980/EngramTables/`); when `VIT_ENGRAM` is unset the engine auto-discovers the engram table next to the model.

## Files

| File | Change |
|---|---|
| `src/vision.hpp` | `Weight.scale`, `useF16Block()`, load-report fields |
| `src/vision.cpp` | 64-byte `VitGemmPush`, deterministic block-32 quantizer at load, block-major scales, arena/scratch/shape reports, scale wiring in `gemm` |
| `src/shaders/vit_gemm_f16.comp` | `scale` push field alongside `geluD`/`FUSE_GELU`, INT8 LDS decode with prefetched block-scale multiply, FP32 bias/residual/GELU epilogue preserved |
| `src/shaders/vit_gemm_f16_rdna2.comp` | same (rdna2 variant) |
| `bench/test_vit_w8a16.cpp` | kernel probe: 6 ViT shapes x {f16, i8} x {bias, bias+res} x T in {1, 256, arg} |
| `bench/test_vit_vision.cpp` | multi-image encode driver for accuracy/scratch tests |
| `tests/test_vit_w8a16.py` | report parsing, kernel, probe integration, accuracy, VRAM, perf, LLM/E2E tests |
| `tools/build_vit_baseline.sh` | builds a baseline engine from a git ref for comparisons |
| `Makefile` | `build/test_vit_w8a16`, `build/test_vit_vision`, `test-vit-w8a16` |

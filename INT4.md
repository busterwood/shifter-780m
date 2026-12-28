# INT4 (SHI4) on the Radeon 780M: what was built, measured and learned

Date: 2026-12-02. Machine: Ryzen 7 8745HS / Radeon 780M (gfx1103), Linux
7.2.15, Mesa 26.2.5, ROCr 7.2.4 (extracted locally, no system install).

## 1. Native INT4 matrix multiplication works on this GPU

- `probes/wmma`: `v_wmma_i32_16x16x16_iu4` compiled by the system clang
  (HIP, device-only, gfx1103 wave32) and run through ROCr: bit-exact against
  CPU products; register-resident peak **30.8 TOPS INT4 vs 15.4 TOPS INT8**.
- Vulkan/RADV exposes only FP16 and INT8 cooperative matrices: INT4 WMMA is
  reachable only from HIP/HSA code objects.
- `hip/gemm.hip` + `build/bench_gemm` (engine shapes, 1024 tokens, sampled
  outputs checked against exact integer sums, all bit-exact):

| projection | INT8 WMMA (same design) | INT4 three-product | speed-up |
|---|---:|---:|---:|
| GDN in 12288x2048 | 4.1 TOPS | 9.3-9.7 TOPS-equiv | 2.3x |
| GDN out 2048x4096 | 2.1-4.2 | 7.1-9.7 | 2.3-3.4x |
| attention in 9216x2048 | 3.4-4.2 | 8.9-9.7 | 2.3-2.6x |
| one expert 1024x2048, dense 1024 tokens | 1.2-4.1 | 4.9-13.8 | 3.3-4.0x |

(Ranges: repeated runs on a busy desktop.) The INT4 kernel moves half the
operand bytes through shared memory, which is why it gains more than the
instruction-rate ratio once both kernels are load-bound.

## 2. A SHI4 checkpoint made from the original BF16 weights

- `tools/make_shi4` fits every projection (240 weights) with a GPU port of
  Shifter's calibration-free fitter (`shifter_quant.quantize`, preset
  `shi4-g8-v1`: P = clamp(16q + r), q and the per-8 correction r signed
  4-bit, H512 rotation, BF16 channel scales). **Bit-identical** codes,
  corrections and both scales to the CPU reference (Vulkan and HSA ports);
  ~580x faster. Mean fit error 8.5% (max 9.6%), as Shifter's own SHI4.
- The BF16 -> model-map row mapping is validated against the official SQ4
  checkpoint (`shifter_tools/check_mapping.py`, cosine 0.997-0.99996). The official
  checkpoint has many zeroed rows in layer 0 (560 of 1024 gate/up rows of
  expert 0, 106 GDN q/k rows); the BF16 model has none.
- `shifter_tools/assemble_shi4.py` builds GGUFs in the same `qwen35-mapped-sq` profile
  with codec `shi4-g8-planar-v1`:
  - `models/Qwen3.6-35B-A3B-SHI4.gguf` (20.9 GB): all projections SHI4.
  - `models/Qwen3.6-35B-A3B-SHI4-experts.gguf`: SHI4 routed experts, the
    official INT8 attention/GDN/shared expert (Shifter's own split: 4-bit
    MLPs, 8-bit "ancillary" projections).
- Engine support: SHI4 decode GEMV (A8, exact incl. the INT8 clamp), Vulkan
  prefill GEMM (A8), and the A4 three-product profile (`--a4`). All checked:
  teacher-forced layers within 4e-3 of the float64 oracle (FP16 KV in the
  attention layers, ~1e-6 elsewhere); A4 projections within 3e-7 of a numpy
  reference (`shifter_tools/a4ref.py`).

## 3. Quality (WikiText-2 test, ctx 512, first 80 chunks, 20,480 scored tokens)

| checkpoint | activations | perplexity | vs SQ4 |
|---|---|---:|---:|
| llama.cpp unsloth Q4_K_M (`llama-perplexity`, same chunks) | - | 6.4725 +/- 0.111 | |
| official SQ4 | A8 | 6.4812 | - |
| SHI4 experts + official INT8 rest | A8 | 6.4849 | +0.1% |
| SHI4 experts + official INT8 rest | A4 (experts) | 6.5398 | +0.9% |
| SHI4 everything | A8 | 6.6586 | +2.7% |
| SHI4 everything | A4 (everything) | 6.8894 | +6.3% |

A4 activations cost ~10x the projection error of A8 (10.7% vs 1.0% on random
inputs, `build/test_a4`; Shifter's paper Table 3: 12.2% vs 7.8%). Keeping
attention/GDN at 8 bits (Shifter's choice) keeps the loss under 1%.

## 4. Speed

Decode (A8, wall time, after a 1500-token prompt):

| checkpoint | ms/token | tok/s |
|---|---:|---:|
| official SQ4 | 40.5 | 24.7 |
| SHI4 everything | 38.2 | 26.2 |
| SHI4 experts | 41.8 | 23.9 |
| llama.cpp Q4_K_M (tg128, short context) | | 24.6 |

SHI4 dense projections are 4.5 instead of 8 bits per weight, but the SHI4
GEMV still runs at ~55 GB/s against ~75 for INT8/SQ; more tuning is due.

Prefill with A4 on Vulkan (`--a4`) is an exact *emulation* (operands widened
to INT8, Shifter's documented fallback) for quality measurement: 182-255
tok/s, slower than the A8 path. Native INT4 prefill numbers come from the HIP
kernels:

- Dense projections: 2.3-3.4x over INT8 WMMA of the same design (above).
- Routed experts at the real MoE shape (`build/bench_moe`, 1024 tokens x 8
  experts over 256, ~32 tokens per expert): gate/up GEMM 8.3 ms + down 5.4 ms
  per layer (3.2-4.2 TOPS-equiv: half-empty token tiles, weight traffic
  bound) - about 1.6x the Vulkan A8 expert GEMMs - **but Shifter's dynamic A4
  activation fit (5 clip factors x 16 corrections per group, per expert
  assignment) costs 25 ms per layer**, making the native INT4 MoE path
  slower overall (1.55 s vs ~0.9 s for 40 layers). A cheaper activation fit
  (static calibrated clipping, closed-form corrections, rotation shared
  across a token's 8 assignments) is required before INT4 pays off for this
  MoE model; with it the expected MoE prefill gain is ~1.3-1.6x, not 2x.

## 5. Stability: HSA (ROCm user queues) on this machine

Every long-running HSA process eventually hit

    MES failed to respond to msg=REMOVE_QUEUE / SUSPEND ... Failed to evict
    process queues ... GPU reset begin! (Source: 3)

26 GPU resets on 2026-12-01 (`journalctl -k`), all from these experiments,
all recovered by the driver. Triggers seen: concurrent heavy I/O (downloads),
ordinary desktop activity, and - immediately - sharing buffers between Vulkan
and KFD in one process (each Vulkan submission evicts the KFD queues, and the
gfx1103 MES firmware fails the eviction). Short HSA runs (probes, benchmarks,
tests) are reliable. Consequences:

- The converter fits on Vulkan (bit-identical results), not HSA.
- The engine's native path (`--a4-hsa`, dma-buf sharing) resets the GPU on
  the first prefill; it is kept as experimental code, not a usable mode.
- Possible fixes to try (need root and a reboot): a newer linux-firmware MES
  for gfx11, `amdgpu.cwsr_enable=0`, or a HIP-only engine that never shares
  buffers with Vulkan.

## Reproduce

    make all hip
    build/bench_gemm build/hip/gemm.hsaco            # INT4 vs INT8 kernels
    build/test_a4 build/hip/a4.hsaco build/hip/gemm.hsaco
    build/bench_moe build/hip/a4.hsaco build/hip/gemm.hsaco 1024
    scripts/fetch-bf16.sh                            # 67 GB BF16 model
    build/make_shi4 --bf16 models/bf16 --out models/shi4-parts
    .venv/bin/python tools/assemble_shi4.py models/Qwen3.6-35B-A3B-SQ4.gguf models/shi4-parts models/Qwen3.6-35B-A3B-SHI4.gguf [--only 'moe\.experts']
    scripts/eval.sh NAME MODEL.gguf [--a4]           # results/NAME.txt

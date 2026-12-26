# Shared Engine Architecture (RDNA3 Pure Vulkan)

Shared pure-Vulkan execution internals across all supported models on **AMD Radeon 780M (`gfx1103`, Zen 4 / Mesa RADV)**.

- **Getting Started:** [`README.md`](README.md)
- **Server, OpenAI SSE Extension & CLI:** [`SERVING.md`](SERVING.md)
- **Per-model Technical Details:**
  - **Qwen4-35B-A3B (`qwen4exp`):** [`docs/qwen4.md`](docs/qwen4.md) · [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)
  - **Inkling-2-Mini + DSpark (`inkling2_loop`):** [`docs/inkling2.md`](docs/inkling2.md) · [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)
  - **Qwen3.6-35B-A3B (`qwen35`):** [`docs/qwen36.md`](docs/qwen36.md) · [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)
- **Benchmarks & INT4 Ablations:** [`PERFORMANCE.md`](PERFORMANCE.md) · [`INT4.md`](INT4.md)

---

## RDNA3 compute design

- **Cooperative-matrix Vulkan shaders:** 256-thread `128×128` INT8, SQ4/5/6, branchless SWAR SHI4, and on-the-fly EXL3 `mul1` trellis (`exl3_gemm.comp`) WMMA GEMMs with conflict-free 72-byte LDS, branchless global prefetch, compacted 1D MoE tile dispatch, coalesced 16-lane sparse outlier preload + 4-way MLP epilogues, row-local transposed `outlier_gather`, overlapped 2-segment `moe.shared.gate`, coalesced `packHalf2x16` FP16 stores, and biased SWAR SQ4/5/6 decoding.
- **Transposed Flash Attention & Chunkwise WMMA GDN:** Zero-spill FA3/FA4-inspired transposed Flash Attention (`BN=64` for Qwen3.6, `BN=32` + Split-K for Inkling, dense FA + QSA sparse attention + `64×64` WMMA ViT attention for Qwen4, computing `S^T = K @ Q^T` and `O^T = V^T @ P^T` with bank-conflict-free in-register `V` transpose + `ColumnMajor` `Ps` for 100% native `ds_load_b64`, branchless `V`/`next-K` prefetch overlapped with WMMAs, FA4 LPT causal scheduling + causal future-pool skipping, and 100% in-register online softmax), `B=32` parallel GDN recurrence with VGPR-resident FP32 state, native `ds_load_b64` `S_0`/`Delta^T`/`K_d^T` layouts, and warp-specialized `K_d^T` decay/transpose overlapped with FP32 forward substitution, zero-spill decode GDN kernels, fused ShortConv K-clip/V-RMSNorm, single-pass register-cached AttnRes mixing, and end-to-end FP16 prefill intermediates (keeping residual `x`, conv rings, and GDN state in exact FP32).
- **Speculative verification & drafting:** Barrier-free FP16 WMMA decode/verify attention (`attn_dec_b.comp`, `inkling_attn_b.comp`, `dspark_attn.comp`), grouped-union QSA verify for Qwen4, parallel 30-layer GDN rollback and zero-replay `sconv` ring rollback, packed shortlist heads with GPU `argmax + softmax`, and GPU indirect confidence early-exit.
- **Sparse paged KV & four-tier prefix cache:** Vulkan sparse virtual paged KV (`VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`) commits physical slabs on demand (`204,800` default virtual context), paired with a four-tier prefix cache (`live` > `active` GPU snapshots > GPU-pinned system+tools snapshots > disk-persisted caches in `~/.cache/shifter-780m/`).

---

## Optional HSA / SHI4 add-in

Pure Vulkan has **zero performance penalty** on [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF).
The repo also includes experimental SHI4 / native INT4 WMMA (`v_wmma_i32_16x16x16_iu4`) tooling documented in [`INT4.md`](INT4.md):

- `--a4` runs SHI4 three-product activations on Vulkan INT8 WMMA (works in the default build).
- `make WITH_HSA=1` and `make hip` enable the experimental `--a4-hsa` path and HIP microbenchmarks (known to trigger MES resets on gfx1103). The HIP toolchain is discovered via `hipconfig` and every knob (`HIPCONFIG`, `ROCM_PATH`, `HIPCXX`, `GPU_LIST`, `HIP_RPATH`, ...) is overridable; see [`probes/wmma/README.md`](probes/wmma/README.md) for building against a locally extracted ROCm.

---

## Shared checkpoint & quantization rules

- **GGUF container:** Both `SHI4` (`chrisjaustin/*`) and `SQ4` (`hif1000/*`) checkpoints encode Hadamard-rotated (`H512` or `H128`) weights and per-channel `int8-channel` dense tensors; GGUF tensor offsets/sizes are authoritative. See [`docs/qwen36.md`](docs/qwen36.md), [`docs/qwen4.md`](docs/qwen4.md), and [`docs/inkling2.md`](docs/inkling2.md) for per-model weight layouts and packing rules.
- **Native EXL3 safetensors directories (`src/exl3_loader.cpp`):** Direct `mmap` loading of EXL3 (`mul1` trellis, `H128` `suh`/`svh`) checkpoints (including standalone `mtp*.safetensors` shards) with native 3/4/5-bit Vulkan decode/verify/prefill kernels (`src/shaders/exl3_*.comp`), 16-thread CPU dense-layer decode & `embed_exl3`, `SQ4` 65K MTP shortlist packing, and `posix_fadvise` page-cache cleanup.
- **Tools:** `tools/gguf_dump.py` inspects GGUF headers and tensor tables; per-model oracle and conversion scripts are listed in each model's doc under `docs/`.

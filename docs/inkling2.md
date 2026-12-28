# Inkling-2-Mini + DSpark (`inkling2_loop`) Technical Details

Model-specific architecture, prefill & drafter breakdowns, performance measurements, and tooling for **Inkling-2-Mini** on **AMD Radeon 780M (`gfx1103`, Zen 4 / Mesa RADV)**.

- **Shifter GGUF (target + DSpark drafter):** [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) (`Inkling-2-Mini-SHI4.gguf` `14.43 GiB` + `Inkling-2-Mini-DSpark.gguf` `405.5 MiB`)
- **Upstream Models:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark) · [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- **Quick Start & API Docs:** [`../README.md`](../README.md) · [`../SERVING.md`](../SERVING.md) · [`../ARCHITECTURE.md`](../ARCHITECTURE.md)

---

## Architecture summary

- **Target architecture:** Looped MoE (`24` physical / `48` virtual layers) + `situ` + sparse conv (`sconv`) + `DFlare` (`128` experts, `8` active).
- **Format & footprint:** `SHI4-G8` (`4.5 bpw`, `H128`) experts + `int8-channel` dense weights (`16.70 GiB` Vulkan resident). SWA-aware windowed KV: `8` global-attention slots virtual sparse paged @ `204,800` default capacity (`6400 MiB`) + `40` sliding-window slots in a fixed `1280 MiB` ring @ `8192` positions; `32+12 MiB` physical per 1K tokens (the `8` global slots grow at `32 KiB`/token, the SWA ring is committed once).
- **Separate DSpark drafter (`--draft`):** `Inkling-2-Mini-DSpark.gguf` (`405.5 MiB`, `96 MiB` KV), 3-layer block + pre-folded Markov speculative drafter (`markov.fold.*`) running at adaptive `K=7` across the full `200,058`-token vocabulary.
- **Thinking control:** Continuous `reasoning_effort` (`0.0–0.99` or presets `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`/`"max"`) plus a hard no-think prefill when thinking is off without `tools`.

---

## Measured performance (Radeon 780M, Ryzen 7 8745HS, DDR5-5600, RADV)

Measured with `Inkling-2-Mini-SHI4.gguf` (`16.70 GiB` resident) and full-vocab `Inkling-2-Mini-DSpark.gguf` (`405.5 MiB`, adaptive `K=7` confidence gating):

| Workload | Baseline (1-tok decode) | With DSpark (`K=7`, full vocab) | Speedup |
|---|---:|---:|---:|
| **Prefill, 4,000 tokens** | **707 – 715 tok/s** (`5.60 – 5.66 s`) | **702.1 tok/s** (`5.70 s`) | — |
| **Code (`255 tokens`, short ctx)** | 18.9 tok/s (`52.9 ms/tok`) | **41.7 tok/s** (`6.38 tok/rnd`, 78.5% accept) | **2.21×** |
| **Math (`255 tokens`, short ctx)** | — | **34.2 tok/s** (`4.55 tok/rnd`, 58.5% accept) | **1.81×** |
| **Prose (`255 tokens`, short ctx)** | 18.9 tok/s (`53.0 ms/tok`) | **21.2 tok/s** (`2.30 tok/rnd`, 38.2% accept) | **1.12×** |
| **Long context (`pos=4000`, `255 tokens`)** | 17.6 tok/s (`56.8 ms/tok`) | **21.2 tok/s** (`2.71 tok/rnd`, 43.9% accept) | **1.20×** |

---

## Prefill and DSpark drafter breakdown

- **Prefill optimizations (`619.6 → 707–715 tok/s`, `-868 ms` GPU on 4K):** Single-pass register-cached `inkling_mix.comp` (`576`-thread `H/4` fast path with fused RMSNorm), deduplicated parallel `attn.in` projections, K-clip / V-RMSNorm fused directly into `inkling_sconv_b.comp` (`attn.prep`: `146 → 96.7 ms`), end-to-end FP16 prefill handoffs (`mix`, `ctrl`, `rmsnorm`, `attn.in/out`, `moe_sum`, `sconv`, `h128_rot`, keeping residual `x` and conv rings FP32), and Split-K FlashAttention (`inkling_attn_fa.comp` + `inkling_attn_fa_merge.comp`, `-133 ms` `attn.core` on `--chunk 32` incremental prefill).
- **DSpark block drafter breakdown (`--check-mtp --timing`, full 7 steps forced):** **`15.49 ms` GPU** at `pos=4000` (down from `15.96–16.02 ms`):
  - `head.base` (`200,058 × 2,304` `gemv_i8_b_tile`): `5.80–5.81 ms` (`~79.3 GB/s` DRAM peak)
  - `markov.fold` (`7 × 200,058 × 256` `dspark_fold_argmax`, 8-lane / 16-row LDS-cached `X`): **`4.81 ms`** (`markov.argmax`: **`0.15 ms`**) when all `7` steps run; steps `s = 1..6` are skipped on GPU via `vkCmdDispatchIndirect` when `confidence_width` exits early, and `s >= 3` skip `tanh`/Pass-2 softmax when logits are not requested
  - `blk.attn` (two-phase barrier-free FP16 WMMA `dspark_attn.comp`): **`0.035 ms`** (`pos=49`) / **`0.407 ms`** (`pos=4000`, down from `1.089 ms` scalar)
  - `markov.ctx` (batched `gemv_bf16_b`): **`0.108–0.111 ms`** (down from `0.624 ms`)
  - Target verify (`T=2..8` `gemv_shi4_b.comp` + two-phase split-K WMMA `inkling_attn_b.comp` + batched `inkling_ctrl_apply` + `gemv_f32_b` router): `T=4` verify dropped `106.1 → 90.8–94.7 ms` (`attn.core` `16.82 → 5.37–5.54 ms`, `3.1×` faster; 100% `argmax` match across `T=2..8`), with zero-replay `sconv` ring-snapshot rollback in `0.62–2.19 ms`.
- **Cache persistence:** Disk prefix cache persistence (`~/.cache/shifter-780m/`) stores target KV/conv snapshots alongside DSpark KV and taps.

---

## Direct CLI and tools

```sh
build/engine \
  --model models/inkling2/Inkling-2-Mini-SHI4.gguf \
  --draft models/inkling2/Inkling-2-Mini-DSpark.gguf \
  --ids 760,6511,314,9338,369 --spec-k 7 --gen 64
```

Conversion, oracle, and verification tooling: `tools/inkling_ref.py`, `tools/dspark_ref.py`, `tools/convert_inkling_shi4.cpp`, `tools/pack_inkling_shi4.py`, `tools/pack_dspark.py`, `tools/verify_inkling_shi4.py`.

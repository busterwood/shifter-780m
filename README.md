 Most of the work was done by GPT 6 Luna and Qwen itself with final refinements by GPT 6.3 Astra
  
 ### TL;DR
 This fork ntroduces selectable routed experts at inference time (4, 8(default), 16 or dynamic) as suggersted in an SGLang pull request, a Dahsboard and a chat UI, and compatibility with INSTA-DASLAB GGUFs. Benchmarks are inconclusive with too much variability, but longer tasks seem to perform better with dynamic experts.
 ISTA-DASLab GSQ-RCO-Q3_K with 256k quantized token stays below 24 GB RAM and performs great.
 
 Overview

 This PR introduces three main improvements to Shifter-780M:

 - Configurable and dynamic MoE expert routing, with optional token-level normalization calibration.
 - Native support for ISTA-DASLab GSQ-RCO GGUF quantizations, including the Q2_0 format.
 - A lightweight, built-in inference dashboard and chat interface, with no additional runtime dependencies.

 The main motivation behind these changes is to explore different trade-offs between inference speed, model quality, memory bandwidth, and
 usability, particularly on consumer hardware with unified memory architectures, such as AMD Ryzen APUs.

 All routing changes are opt-in. The original checkpoint routing behavior remains the default.

 ───────────────────────────────────────────────────────────────────────────

 1. Configurable MoE expert routing

 ### Motivation

 Mixture-of-Experts models typically activate a fixed number of routed experts per token, as defined by the original checkpoint
 configuration.

 For example, Qwen4-35B-A3B activates 8 routed experts out of 256 available experts.

 However, the number of active experts represents an interesting inference-time trade-off:

 - Fewer experts can reduce memory bandwidth requirements and computational cost, potentially improving decoding throughput.
 - More experts allow additional expert contributions to participate in the computation, potentially improving reasoning, coding, and general
   response quality.
 - Adaptive routing may provide a compromise between the two approaches.

 This is particularly relevant on integrated GPUs, where inference performance is often constrained by memory bandwidth rather than raw
 computational throughput.

 The implementation was inspired by the discussion and experimental results presented in:

 - SGLang issue #57122 — MoE top-k normalization calibration
 - Ebing & Glavaš — Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs

 One particularly interesting observation from the experiments reported in the SGLang issue is that increasing the number of active experts
 may improve reasoning quality while reducing the number of tokens required to solve a problem.

 Consequently, a lower token generation rate does not necessarily translate into a longer end-to-end completion time.

 This PR makes it possible to investigate that behavior directly on Shifter-780M.

 ### Runtime expert selection

 A new command-line parameter allows users to override the number of routed experts without modifying or requantizing the checkpoint.

 ```bash
   --moe-k N
 ```

 Supported values range from 1 to 16 on supported Qwen MoE models.

 ┌───────────────┬───────────────────────────────────────────────┐
 │ Configuration   │ Description                                   │
 ├───────────────┼───────────────────────────────────────────────┤
 │ --moe-k 0     │ Original checkpoint configuration (default)   │
 ├───────────────┼───────────────────────────────────────────────┤
 │ --moe-k 4     │ Reduced expert count                          │
 ├───────────────┼───────────────────────────────────────────────┤
 │ --moe-k 8     │ Standard routing for a model trained with K=8 │
 ├───────────────┼───────────────────────────────────────────────┤
 │ --moe-k 12    │ Intermediate expert expansion                 │
 ├───────────────┼───────────────────────────────────────────────┤
 │ --moe-k 16    │ Extended expert routing                       │
 └───────────────┴───────────────────────────────────────────────┘

 The option is available through both serve.py and the standalone engine.

 ### Token-level normalization calibration

 Simply changing the number of selected experts introduces a subtle problem.

 Standard top-k routing renormalizes the selected expert weights so that their sum equals one, regardless of how many experts have been
 selected.

 Changing the number of experts therefore changes the relative scale of their contributions to the residual stream, potentially degrading
 model quality.

 To address this, the PR introduces an optional token-level calibration mechanism:

 ```bash
   --moe-topk-norm-calibration token_alpha
 ```


 The implementation:

 - Supports both expert reduction and expansion.
 - Computes the correction directly inside the GPU router kernel.
 - Requires no additional training or checkpoint modifications.
 - Leaves shared-expert contributions unchanged.
 - Applies consistently across decode, prefill, speculative verification, and MTP.

 Normalization calibration remains disabled by default for fixed expert configurations.

 ### Example usage

 Reduced expert count:

 ```bash
   python serve.py \
     --model /path/to/model.gguf \
     --moe-k 4 \
     --moe-topk-norm-calibration token_alpha
 ```

 Extended expert count:

 ```bash
   python serve.py \
     --model /path/to/model.gguf \
     --moe-k 16 \
     --moe-topk-norm-calibration token_alpha
 ```

 ────────────────────────────────────────────────────────────────────────────

 2. Experimental dynamic expert routing

 In addition to fixed expert selection, this PR introduces an experimental adaptive routing mode:

 ```bash
   --moe-dynamic
 ```

 ### Rationale

 Not every token produces the same router probability distribution, and different layers may exhibit significantly different routing
 characteristics.

 Some distributions are highly concentrated around the first few experts, while others distribute a substantial portion of their probability
 mass across a larger number of experts.

 Always activating 16 experts may therefore introduce unnecessary memory traffic when most of the relevant probability mass is already
 captured by the first 8.

 Conversely, restricting every token to 8 experts may exclude potentially useful contributions when the router distribution is less
 concentrated.

 The dynamic routing implementation attempts to exploit this difference.

 ### How it works

 For each token and each MoE layer, the GPU computes the following probability mass ratio:

     Mass(Top16)
 R = ───────────
     Mass(Top8)

 The number of active experts is then selected according to the following thresholds:

 ┌────────────────────────┬────────────────┐
 │ Probability mass ratio │ Active experts │
 ├────────────────────────┼────────────────┤
 │ R < 1.50               │ 8              │
 ├────────────────────────┼────────────────┤
 │ 1.50 ≤ R < 1.70        │ 12             │
 ├────────────────────────┼────────────────┤
 │ R ≥ 1.70               │ 16             │
 └────────────────────────┴────────────────┘

 Token-level normalization calibration is automatically enabled, with the original top-8 probability mass used as the normalization
 reference.

 These thresholds are experimental heuristics. They measure router probability distribution characteristics rather than semantic task
 difficulty.

 ### Implementation details

 - Expert selection is performed entirely on the GPU.
 - Routing decisions are made independently for each token and layer.
 - Inactive expert slots skip expert weight reads during decoding.
 - Inactive experts are excluded from grouped GEMMs during prefill and speculative verification.
 - Shared-expert behavior remains unchanged.
 - EXL3 and GGUF expert weights are supported, including mixed overrides.
 - Routing configuration is included in the server cache fingerprint to prevent incompatible KV snapshots from being reused.

 The implementation reserves 16 physical expert slots. Consequently, scratch memory allocation, physical strides, and some dispatch overhead
 remain equivalent to a fixed K=16 configuration.

 Dynamic routing currently requires a supported Qwen4 checkpoint trained with K=8.

 ### Usage

 ```bash
   python serve.py \
     --model /path/to/model.gguf \
     --moe-dynamic
 ```

 When running the standalone engine with --timing, routing histograms are also available for:

 - Decode
 - Prefill
 - Speculative verification
 - MTP

 These statistics make it possible to inspect the actual distribution of expert activation counts across different inference stages.

 ### Performance benchmarks

 ### Long-context throughput: fixed vs. dynamic routing

AMD Ryzen 7 8845HS / Radeon 780M, ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-Q3_K.gguf`, IQ4_NL engram, 262,144-token capacity, MTP `--spec-k 3`.

Each configuration ran once, using the same 65,536-token excerpt from Alessandro Manzoni's *I promessi sposi* through `/v1/completions` (no chat template). All runs processed the full prompt with **zero cached tokens** and generated exactly 1,024 tokens. Sampling: temperature 1.0, top-p 0.95, top-k 20, seed 42. Sampling top-k is independent of the number of routed experts.

| Metric | K=8 (stock) | K=16 + token_alpha | Dynamic (8/12/16) + token_alpha |
|---|---:|---:|---:|
| Prefill (tok/s) | 872.41 | 677.46 | 770.78 |
| Decode (tok/s) | 32.53 | 24.29 | 27.31 |
| Prefill time (s) | 75.12 | 96.74 | 85.03 |
| Decode time (s) | 31.45 | 42.12 | 37.46 |
| Engine TTFT (s) | 75.19 | 96.83 | 85.16 |
| Client wall time (s) | 106.64 | 138.93 | 122.55 |
| MTP acceptance | 45.13% | 48.86% | 49.44% |
| Accepted / drafted | 389 / 862 | 387 / 792 | 395 / 799 |

 Results for TerminalBench Mini (19 tests from Terminal Bench 2.1 - Gufo with Qwen4 on Strix Halo by Donato Capitella as reference https://kyuz0.github.io/terminal-bench-mini/)

 
<img width="1898" height="920" alt="screenshot_20261225_112501" src="https://github.com/user-attachments/assets/dff26b9f-85db-4471-a01c-e37cb9a7e5ab" />

<img width="1911" height="1108" alt="screenshot_20261225_112523" src="https://github.com/user-attachments/assets/92b41f5d-e59f-4a02-8ae7-46a1b6db263e" />

 
 
 ───────────────────────────────────────────────────────────────────────────────

 3. Native ISTA-DASLab GGUF support

 This PR adds support for the Q2_0 quantization format used by mixed-precision GGUF checkpoints such as:

 ISTA-DASLab / Qwen4-35B-A3B-GSQ-RCO-GGUF

 ### Motivation

 Mixed-precision quantization is particularly interesting for memory-constrained and bandwidth-limited hardware.

 Rather than applying the same quantization precision uniformly across the entire model, these checkpoints can use different quantization
 formats for different tensors, allocating precision where it is most beneficial.

 This provides an opportunity to achieve a better balance between:

 - Model size
 - Memory requirements
 - Memory bandwidth consumption
 - Inference performance
 - Model quality

 For example, a checkpoint distributed as Q3_K may internally contain expert tensors quantized using Q2_0.

 Supporting the advertised checkpoint quantization alone is therefore insufficient.

 ### Implementation

 Native Q2_0 support has been added throughout the relevant GGUF loading and execution paths.

 ┌───────────────────────────┬───────┐
 │ Property                  │ Value │
 ├───────────────────────────┼───────┤
 │ GGML type ID              │ 42    │
 ├───────────────────────────┼───────┤
 │ Weights per block         │ 64    │
 ├───────────────────────────┼───────┤
 │ Bytes per block           │ 18    │
 ├───────────────────────────┼───────┤
 │ Effective bits per weight │ 2.25  │
 └───────────────────────────┴───────┘

 The implementation includes:

 - GGUF tensor type recognition.
 - CPU reference dequantization.
 - Vulkan shader support.
 - GPU execution of Q2_0 expert weights.
 - Extended kernel correctness tests.

 Quantization formats are determined from the actual tensor metadata rather than inferred from the checkpoint filename.

 This allows supported ISTA-DASLab mixed-precision checkpoints to be loaded and executed directly, without intermediate conversion or
 requantization.

 The implementation was verified against the GGML reference using a GSQ-RCO Q3_K checkpoint, with bit-exact results for the tested Q2_0 path.

 ───────────────────────────────────────────────────────────────────────────────

 4. Built-in inference dashboard

 This PR introduces a lightweight, real-time inference dashboard integrated directly into serve.py.
 
 
<img width="1881" height="1430" alt="screenshot_20261224_220515" src="https://github.com/user-attachments/assets/b0925ef5-e6bd-4310-a588-1b90cf04f5ce" />


 The dashboard is available at:

 ```text
   http://localhost:8000/
 ```

 The goal is to provide immediate visibility into inference performance without requiring external monitoring tools, additional services, or
 a separate frontend installation.

 ### Features

 #### Real-time monitoring

 - Current model and inference state.
 - Live prefill and decode throughput.
 - Context window utilization.
 - GPU utilization.
 - GPU temperature and power consumption, when available.
 - Estimated energy efficiency in tokens per joule.
 - Server uptime.

 #### Performance analysis

 - Independent prefill and decode throughput charts.
 - Configurable history windows of 25, 50, or 100 requests.
 - P50 and P95 throughput statistics.
 - Time to first token (TTFT).
 - Session-wide throughput averages.
 - Cache utilization and token reuse.
 - Speculative decoding acceptance rate.

 #### Request inspection

 - Recent request history.
 - Expandable per-request details.
 - Input, cached, and generated token counts.
 - Prefill and decode timings.
 - Cache source.
 - Finish reason.
 - Speculative decoding statistics.

 ### Telemetry endpoint

 The underlying statistics are also exposed through:

 ```http
   GET /stats
 ```

 This allows external applications, monitoring tools, and benchmarking scripts to consume the same telemetry as the built-in dashboard.

 Optional persistent request telemetry is available through the --stats-log parameter.

 Only request metadata is recorded. Prompt and response contents are not stored in the telemetry log.

 ### Performance considerations

 Since the inference engine and browser are likely to run on the same machine, minimizing monitoring overhead was an important design
 constraint.

 The dashboard:

 - Uses lightweight, dependency-free JavaScript.
 - Updates existing DOM elements instead of rebuilding the entire interface.
 - Uses native Canvas rendering for charts.
 - Avoids overlapping polling requests.
 - Reduces polling frequency while idle.
 - Suspends polling when the browser tab is hidden.
 - Reads hardware sensors outside the generation loop.

 No additional GPU computation is introduced into the inference pipeline for dashboard rendering.

 ────────────────────────────────────────────────────────────────────────────

 5. Built-in Chat UI

 A standalone chat interface is now available at:

 ```text
   http://localhost:8000/chat
 ```

<img width="1859" height="1886" alt="screenshot_20261224_220418" src="https://github.com/user-attachments/assets/f7469297-4895-47d2-8873-64849db0607d" />


 The objective is to provide a practical, immediately usable interface for interacting with local models without requiring a separate
 application such as Open WebUI or another inference frontend.

 ### Features

 - Streaming responses through the existing OpenAI-compatible API.
 - Markdown rendering.
 - Code blocks with basic syntax highlighting and copy buttons.
 - Collapsible reasoning sections.
 - Live prefill progress.
 - Image and text file attachments.
 - Stop and retry generation.
 - Context utilization indicator.
 - Responsive desktop and mobile layouts.
 - Intelligent scrolling during generation.
 - Optional browser-local conversation history.

 ### Generation settings

 Generation parameters can be configured directly from the interface:

 - Temperature
 - Top P
 - Top K
 - Maximum generated tokens
 - Seed
 - Thinking mode
 - System prompt

 These parameters are applied on a per-request basis and do not modify the server's global configuration.

 Leaving a parameter blank preserves the server's configured default, allowing the Chat UI and external API clients to coexist independently.

 ### Per-response statistics

 Completed responses retain their inference statistics, including:

 - Generation throughput.
 - Generated token count.
 - Time to first token.
 - Total completion time.
 - Reasoning duration and token count, when available.

 Throughput is calculated using the token counts and timings reported by the inference server rather than estimating token counts from SSE
 chunks.

 ### Privacy and local storage

 Conversation history is disabled by default.

 Users can explicitly save conversations in the browser's IndexedDB storage, without introducing a server-side conversation database.

 Both the dashboard and chat interface are fully self-contained and require no external network resources.

 ────────────────────────────────────────────────────────────────────────────

 6. Additional improvements and fixes

 This PR also includes several related improvements:

 - Added --chat-template support for overriding the checkpoint's built-in Jinja chat template.
 - Kept MTP speculative decoding enabled for requests containing stop sequences.
 - Corrected cached-token accounting and visualization.
 - Corrected speculative decoding telemetry.
 - Added engine-level TTFT measurement.
 - Fixed duplicate dashboard polling loops following browser resize events.
 - Added explicit offline detection.
 - Improved mobile virtual keyboard handling.
 - Fixed image attachment preview rendering.
 - Improved streaming behavior and automatic scrolling.

 ──────────────────────────────────────────────────────────────────────────

 7. Dependencies and backward compatibility

 The implementation follows the project's existing lightweight architecture.

 - No additional Python runtime dependencies.
 - No Node.js or frontend build process required.
 - No JavaScript frameworks.
 - No external CDN dependencies.
 - No model conversion required for supported checkpoints.
 - Existing OpenAI-compatible API endpoints remain available.
 - Original checkpoint routing is preserved unless explicitly overridden.

 The frontend assets are assembled into self-contained HTML pages and cached by the server.

 ──────────────────────────────────────────────────────────────────────────

 8. Testing and validation

 The following validation has been performed:

 - [x] Python regression test suite — 169 passed, 4 skipped.
 - [x] Dashboard and Chat UI rendering in Firefox.
 - [x] Responsive layout testing at mobile viewport sizes.
 - [x] Streaming response handling.
 - [x] File attachments and image previews.
 - [x] Generation settings and request parameter overrides.
 - [x] Local conversation persistence.
 - [x] Generation cancellation and retry.
 - [x] Dashboard polling and offline detection.
 - [x] Q2_0 reference correctness verification.
 - [x] Fixed K=8 performance comparison.
 - [x] Calibrated K=16 performance comparison.
 - [x] Dynamic routing performance comparison.

 ──────────────────────────────────────────────────────────────────────────


 Acknowledgements

 Thanks to the original author and contributors of Shifter-780M for demonstrating what is possible with consumer-grade integrated GPUs and  unified memory architectures.

 Special thanks to the contributors involved in the SGLang expert normalization discussion for inspiring the configurable routing  implementation, and to ISTA-DASLab for their work on efficient model quantization.


---

# Original README

# shifter-780m

A fast, self-contained **pure-Vulkan** LLM + vision engine and OpenAI-compatible server built for **Linux on AMD Zen 4 APUs (Radeon 780M / `gfx1103`, Mesa RADV)** — with automatic non-WMMA Wave32 fallback support for **RDNA2 APUs (Radeon 680M / `gfx1033`)** — zero ROCm, HIP, or CUDA dependencies to build or run.

Headlined by **[Qwen4-35B-A3B](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)** (text + vision + SSD n-gram engram + built-in speculative decoding), alongside **[Inkling-2-Mini](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)** and **[Qwen3.6-35B-A3B](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)**. Ready-to-run GGUF weights are on Hugging Face:

- **Qwen4-35B-A3B (`SHI4 + SQ6 head`, text + vision):** [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) *(paired with engram + [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))*
- **Swift-Qwen4-35B-A3B (`SHI4`, community checkpoint by [`@luispabon`](https://github.com/luispabon)):** [`luispabon/Swift-Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/luispabon/Swift-Qwen4-35B-A3B-SHI4-GGUF)
- **Qwen4-35B-A3B (`EXL3`, direct safetensors):** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) *(native pure-Vulkan `mul1` trellis engine for `4.17bpw_h5_ng8` and `3.17bpw_h4_ng8`)*
- **Inkling-2-Mini (`SHI4 + DSpark`):** [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)
- **Qwen3.6-35B-A3B (`SQ4 + MTP`):** [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)

> [!NOTE]
> The [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) and [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) checkpoints use Shifter's RDNA3-native integer packing (`SHI4` / `SQ6` / `int8-channel`) and run with **`shifter-780m`** rather than mainline `llama.cpp`.

---

## Why run this on a Zen 4 / Radeon 780M?

Zen 4 laptops and mini-PCs with a Radeon 780M iGPU and unified DDR5 memory can comfortably hold 35B MoE models, but generic Vulkan backends leave huge prompt-processing speed on the table when reading large codebases or multi-turn chats.

`shifter-780m` combines **Shifter integer quantization** and **native EXL3 trellis quantization** with hand-tuned **RDNA3 cooperative-matrix Vulkan shaders** (including FA3/FA4-style pipelined transposed FlashAttention, LPT causal scheduling, bank-conflict-free in-register `V` transposes, token-major fused H512/H128+MoE quantization, WMMA GDN block inversion, and WMMA ViT FlashAttention), reaching **1,005–1,026 tok/s prefill on Qwen4** and **1,205 tok/s prefill on Qwen3.6** (`2.8–3.4×` faster than `llama.cpp` Vulkan on the exact same machine), plus lossless speculative decoding for **33–55 tok/s generation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/prefill-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/prefill-light.svg">
  <img alt="Prompt prefill throughput on Radeon 780M: Qwen3.6 vs llama.cpp Vulkan and Qwen4 EXL3 vs SHI4" src="docs/charts/prefill-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/decode-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/decode-light.svg">
  <img alt="Decode and speculative generation throughput on Radeon 780M across Qwen4, Qwen3.6, and Inkling-2-Mini" src="docs/charts/decode-light.svg">
</picture>

| Model | Hugging Face Repo | Prefill (`4K–8K`) | Decode (1-tok) | Decode (Speculative) | Memory | Details |
|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`EXL3 4.17bpw`)** *(Text + Vision)* | [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) | **995–1,036 tok/s** *(warm)* | **25.0 tok/s** *(29.5 w/ `DENSE_SQ=4`)* | **43.6–47.1 tok/s** *(MTP `K=3`, 1K–4K)* | `~20.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Qwen4-35B-A3B (`SHI4`)** *(Text + Vision)* | [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) | **1,017–1,026 tok/s** *(warm)* / **807 tok/s** *(cold)* | **22.1–22.5 tok/s** | **39.3–40.4 tok/s** *(MTP `K=3`, 1K–4K)* | `~22.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Inkling-2-Mini** *(Looped MoE + DSpark)* | [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) | **702–715 tok/s** | **18.9 tok/s** | **41.7 tok/s** *(coding, `DSpark K=7`)* | `16.70 GiB` + `406 MiB` | [`docs/inkling2.md`](docs/inkling2.md) |
| **Qwen3.6-35B-A3B** *(Fastest Baseline)* | [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) | **1,168–1,205 tok/s** *(`2.8–3.4× llama.cpp`)* | **27.4 tok/s** | **49.7–54.9 tok/s** *(coding, MTP `K=3`)* | `~21.8 GiB` | [`docs/qwen36.md`](docs/qwen36.md) |

*Measured on an AMD Ryzen 7 8745HS (Zen 4 / Radeon 780M, DDR5-5600, Mesa RADV). See [`PERFORMANCE.md`](PERFORMANCE.md) for full `llama.cpp` Vulkan comparisons. On **RDNA2 / Radeon 680M (`gfx1033`)** (Ryzen 7 7735HS, 32 GB LPDDR5), the automatic Wave32 fallback path reaches **522 tok/s** prefill (`3.67× llama.cpp` Vulkan) and **31–34 tok/s** MTP decode on Qwen4 EXL3 `3.17bpw` with full ViT vision support (contributed by [`@milkboyinchina`](https://github.com/milkboyinchina) in #29).*

---

## Quick Start

### 1. Prerequisites and build

You need a Linux system with Mesa RADV (`libvulkan`), a C++20 compiler (`g++`), `glslc` (from `shaderc`), and Python 3.10+ with [`uv`](https://docs.astral.sh/uv/).

- **Memory:** ~32 GiB+ system RAM / UMA aperture is recommended for Qwen4 or Qwen3.6 (`~22–23 GiB` resident, plus `21.76 GB` fast NVMe SSD space for Qwen4's engram table). Systems with 24 GiB RAM can run [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) (`~17 GiB`).

```sh
git clone https://github.com/busterwood/shifter-780m.git
cd shifter-780m

make -j$(nproc)                                   # builds build/engine + SPIR-V shaders
uv sync
```

### 2. Download a model from Hugging Face

#### Option A: Qwen4-35B-A3B (Headline — Text + Vision + SSD Engram)

Download the main quantized checkpoint from [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF), plus the companion SSD engram table (`Q8_0`, `21.76 GB`) and optional vision projector (`mmproj-F16.gguf`, `899 MB`) from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):

```sh
# 1. Core Qwen4-35B-A3B SHI4 checkpoint (~20.1 GiB)
.venv/bin/hf download chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF \
  Qwen4-35B-A3B-SHI4.gguf --local-dir models/qwen4

# 2. External SSD engram (PLE) n-gram table (~21.8 GB)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --local-dir models/qwen4
mv models/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file models/qwen4/

# 3. Optional: Vision encoder for image inputs (~899 MB, auto-detected if present)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  mmproj-F16.gguf --local-dir models/qwen4
```

Or run **EXL3 safetensors directly** (faster decode, ~1.5 GiB smaller VRAM footprint, zero conversion step — reuses the same companion engram & `mmproj-F16.gguf` in `models/qwen4/`):

```sh
.venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 4.17bpw_h5_ng8 --local-dir models/qwen4-exl3-4.17bpw
.venv/bin/python serve.py --model models/qwen4-exl3-4.17bpw
# or equivalently: ./scripts/serve-qwen4-exl3.sh
```

*(Upstream model card: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Technical details: [`docs/qwen4.md`](docs/qwen4.md).)*

#### Option B: Inkling-2-Mini (Smaller footprint + DSpark drafter)

Download both files from [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF):

```sh
.venv/bin/hf download chrisjaustin/Inkling-2-Mini-SHI4-GGUF \
  Inkling-2-Mini-SHI4.gguf Inkling-2-Mini-DSpark.gguf --local-dir models/inkling2
```

*(Upstream models: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark). Technical details: [`docs/inkling2.md`](docs/inkling2.md).)*

#### Option C: Qwen3.6-35B-A3B (Fastest dense-residual coding baseline)

Download from [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF):

```sh
.venv/bin/hf download hif1000/Qwen3.6-35B-A3B-SQ4-GGUF \
  Qwen3.6-35B-A3B-SQ4.gguf --local-dir models
```

*(Upstream model: [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). Technical details: [`docs/qwen36.md`](docs/qwen36.md).)*

#### Option D: Qwen4-35B-A3B from llama.cpp GGUF quants (Unsloth, 24 GB machines)

Standard llama.cpp GGUF quants run directly, with the experts, head and MTP block kept in their ggml quantization (`Q4_0`…`Q8_0`, `Q2_K`…`Q6_K`, `IQ1_S`…`IQ4_XS`, `IQ4_NL`, `MXFP4`). With [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-IQ2_S` the server holds ~16.6 GiB at 128K context, so it fits a 24 GB machine:

```sh
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ2_S/*" "mmproj-F16.gguf" --local-dir models/qwen4-gguf
```

*(Run command, supported types, kernel tests and known gaps: [`docs/gguf.md`](docs/gguf.md).)*

### 3. Start the OpenAI-compatible server

Use the launcher script for your model (serves on `http://127.0.0.1:8000/v1`, auto-detecting the Qwen4 engram and `mmproj-F16.gguf`):

```sh
./scripts/serve-qwen4.sh     # Qwen4-35B-A3B (text + vision + engram + MTP)
# or:
./scripts/serve-qwen4-exl3.sh  # Qwen4-35B-A3B EXL3 4.17bpw safetensors (text + vision + MTP)
./scripts/serve-inkling.sh   # Inkling-2-Mini (SHI4 + DSpark K=7)
./scripts/serve-qwen36.sh    # Qwen3.6-35B-A3B (SQ4 + MTP)
```

Test text chat with `curl`:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain why unified memory helps local MoE inference in 2 sentences."}],
    "enable_thinking": false,
    "max_tokens": 128,
    "temperature": 0
  }'
```

And if you downloaded `mmproj-F16.gguf` for **Qwen4**, send images via standard OpenAI `image_url` parts (`data:image/...;base64,...`, `http(s)://`, or local `file://` URLs on loopback):

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this screenshot?"},
        {"type": "image_url", "image_url": {"url": "file:///path/to/image.png"}}
      ]
    }],
    "enable_thinking": false,
    "max_tokens": 256
  }'
```

---

## Everyday Server Highlights

- **Zero-config auto-detection:** `serve.py` picks the right architecture, tokenizer, chat template, tool-call parser, speculative drafter defaults (`--spec-k 3` for Qwen4/Qwen3.6, `--spec-k 7` for Inkling + DSpark), and companion `mmproj-F16.gguf` / engram files automatically.
- **Responsive desktop while generating:** Runs on a dedicated low-priority Vulkan async-compute queue (`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`), keeping your compositor smooth even during 4,000-token prefills.
- **Instant multi-turn reuse (4-tier KV prefix cache):** Reuses live GPU state, GPU snapshots, pinned system prompts, and disk caches (`~/.cache/shifter-780m/`), including collision-free `(image_token_id, sha256)` prefix matching across Qwen4 image turns.
- **Prefill progress heartbeats:** Streaming `/v1/chat/completions` emits an OpenAI-compatible `"prefill"` progress chunk roughly every `0.5` seconds during long prefills (`done`, `total`, `tok_s`, `eta_s`), so coding agents know prefill progress and don't time out waiting for the first token.
- **Sparse paged 200K virtual context:** Allocates KV physical memory only as your conversation grows (`--capacity 204800` default), with automatic GTT fallback when the device-local heap is full and opt-in Q8 KV cache (`ENGINE_KV_Q8=1`, `-47%` KV memory) + SQ4/SQ5 dense weights (`ENGINE_DENSE_SQ=4`, `+20%` 1-tok decode, frees `~3 GB`) for tight-RAM 24–32 GB machines.

---

## Documentation

- **Per-model technical details:**
  - **[`docs/qwen4.md`](docs/qwen4.md)** — Qwen4-35B-A3B (`qwen4exp`) architecture, SSD engram, F16 ViT + 3D MRoPE, benchmarks, and tools ([HF](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)).
  - **[`docs/inkling2.md`](docs/inkling2.md)** — Inkling-2-Mini + DSpark (`inkling2_loop`) architecture, drafter breakdowns, benchmarks, and tools ([HF](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)).
  - **[`docs/qwen36.md`](docs/qwen36.md)** — Qwen3.6-35B-A3B (`qwen35`) benchmarks vs. `llama.cpp`, MTP verifier breakdown, and checkpoint spec ([HF](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)).
  - **[`docs/gguf.md`](docs/gguf.md)** — Qwen4-35B-A3B from llama.cpp GGUF quants (Unsloth `UD-*`): supported types, the `gemv_iq` / `gemm_iq` / `gemm_iqh` kernels, bit-exact tests, results on a 24 GB 780M.
- **Serving & internals:**
  - **[`SERVING.md`](SERVING.md)** — Full `serve.py` & `build/engine` CLI flags, thinking/sampling parameters, Qwen4 image API details, OpenAI SSE `"prefill"` extension schema, and OpenCode (`opencode.json`) configuration.
  - **[`PERFORMANCE.md`](PERFORMANCE.md)** — Detailed benchmarks against `llama.cpp` Vulkan, kernel timings, and accuracy gates.
  - **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Shared RDNA3 pure-Vulkan shader design, sparse paged KV, and optional HSA add-in.
  - **[`INT4.md`](INT4.md)** — Experimental native INT4 WMMA (`v_wmma_i32_16x16x16_iu4`) HIP/HSA path and quantization ablations.

---

## Acknowledgments & License

Built on the shoulders of:

- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) / [`hif1000`](https://huggingface.co/hif1000)) for [Shifter](https://github.com/yufenghuang/shifter), the SQ4/SHI native-integer quantization format ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)), and [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF).
- **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) for EXL3 trellis quantization (`mul1` codebook) and [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3).
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B).
- **Thinking Machines Lab** & **Intuit** for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark).
- **Unsloth** for the Qwen4 engram & `mmproj-F16.gguf` companion weights in [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)) for RDNA3 transposed register-softmax FlashAttention and Vulkan sparse virtual paged KV inspiration.

Community performance & reliability contributions:

- **[`@MikManenti`](https://github.com/MikManenti)** for `gemv_i8` 8-load ILP unrolling (#12), 2-token MoE verify & LDS-staged BF16 router GEMVs (#22), opt-in `ENGINE_DENSE_SQ=4/5` dense projection quantization (#13), opt-in `ENGINE_KV_Q8=1` Q8 KV cache (#19), sparse KV/QSA GTT fallback (#10), custom `ENGINE_MTP_VOCAB_FILE` language shortlists (#26), schema-aware tool-call string argument parsing (#20), and parked conversations + stall watchdog (#23).
- **[`@crisco-13`](https://github.com/crisco-13)** for batched `pread()`-sourced staged EXL3 weight uploads cutting cold-start load time nearly in half (#31) and opt-in prefill preemption + abort prefix-cache recovery (#27).
- **[`@luispabon`](https://github.com/luispabon)** for per-layer ViT submissions fixing large-image GPU watchdog timeouts (#25), opt-in Qwen4 reasoning token budgets (#28), and automatic worker recovery after GPU context loss (#17).
- **[`@takoa`](https://github.com/takoa)** for fixing the inter-subgroup `sRem` race and partial-wave streaming histogram overcount in QSA Top-K (#30).
- **[`@milkboyinchina`](https://github.com/milkboyinchina)** for full RDNA2 / Radeon 680M (`gfx1033`) support — runtime WMMA gating, Wave32 `dp4a`/FP32-FMA prefill, dense/QSA FlashAttention, and ViT fallback shaders, MTP verify fallbacks, and `ENGINE_NO_WMMA=1` (#29).

Community packaging & integrations:

- **[`@enricotagliavini`](https://github.com/enricotagliavini)** for [`shifter-780m-rpm`](https://github.com/enricotagliavini/shifter-780m-rpm) — Fedora/RPM packaging and a llama-server compatibility layer for using shifter-780m with tools like Lemonade AI.

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.

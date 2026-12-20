# Qwen3.8-Flash-Next on Vulkan

The experimental text runner reads the original split UD-Q2_K_XL GGUF in place.
Use the four model shards from one revision. Multimodal projection and MTP
files are separate and must be excluded from the index. The test runner
supports one text sequence up to the checkpoint context length. QSA ranks
four-token blocks by summed rectified per-head dot products. The key of
each block is averaged before RMS normalization and rotation at its first
position. Up to 512 complete blocks and the incomplete tail participate.
The first 2048 tokens attend densely. It implements recurrent GDN, hyper-connections, routed and shared
experts, and PLE lookup. Tokenization for text input uses the checkpoint's
tokenizer.json. Passing token IDs bypasses tokenization.

Build with a C++20 compiler, Vulkan headers, glslc, and matching ggml headers
and libggml-base with support for every quantization type in the checkpoint.
Use the Python dependencies from the upstream lock file. The optional target
requires Vulkan 1.3, Wave32, and glslc with GL_KHR_cooperative_matrix
support. The resident selector dispatches 1024 invocations per workgroup
along X. Both the installed libggml-base and its headers must support
GGML_TYPE_Q2_0. For a relocatable build, put libggml-base
beside fn.so or make it available on the loader's search path. To enable
host CPU instruction sets for a local benchmark only, set
`FLASH_ARCH_FLAGS=-march=native` before invoking make.

```sh
make flash-next GGML_INCLUDE=/path/to/ggml/include GGML_LIB=/path/to/ggml/lib
python tools/flash_next_weights.py /models/Qwen3.8-Flash-Next-UD-Q2_K_XL-*.gguf > index.json
python tools/flash_next.py index.json build/flash-next --ids 760,6511 --generate 3
python tools/flash_next.py index.json build/flash-next --tokenizer /models/tokenizer.json --prompt 'The capital of France is' --generate 3
```

The Python executor owns the model graph and recurrent state. Matrix-vector
products dispatch through Shifter's Vulkan runtime. The expert shader reads
IQ2_XXS, IQ2_S, IQ3_XXS and Q5_0 directly. Its IQ codebooks are derived
once from the matching ggml decoder at initialization. Q8_0, Q6_K, IQ4_NL,
Q2_0, BF16 and FP32 projections also use their stored representation. Other
supported codecs expand in bounded tiles. Embedding rows use the CPU decoder.

Dense projections retain up to 12 GiB of weight tiles. Independent projections
of the same activations share a Vulkan command buffer. The resident output
head uses one fence across tiles. Prompt evaluation groups up to 16 tokens
while advancing GDN, attention and PLE state in causal order.

The routed path groups token/expert pairs by expert, using device addresses
for the gate, up and down projections. Each layer has a bounded LRU bank
(up to 192 entries and 320 MiB per layer). A cache miss copies the expert's
original GGUF blocks into a slot; a hit reuses its device addresses.
The gate and up outputs stay on the GPU through SwiGLU and the down
projection. The host reads the outputs after the wave completes, then
combines them in router order. This layout is built on demand in RAM.

The loader accepts the original GGUF. The Qwen4 SHI4 converter would change
the quantized values and requires a different rotation size for the 640-wide
Flash-Next down projection. To probe that conversion on actual tensor slices,
use the Vulkan fitter harness in `tests/flash_next_shi4.cpp` and
`tests/flash_next_shi4.py`. The lossless disk-layout experiment is
`tests/flash_next_layout.py`.

To collect host wall-clock intervals for staging, CPU expansion, and Vulkan
command recording through fence completion, set `SHIFTER_FN_PROFILE=1` and
run `tests/flash_next_profile.py INDEX BUILD ORACLE_LOG`. The first line
of ORACLE_LOG contains whitespace-separated token IDs.

## Local text API

Run `PYTHONPATH=tools OPENBLAS_NUM_THREADS=1 python serve_flash.py --index index.json --build build/flash-next --name flash --port 19389`.
The server binds to loopback. It reads the tokenizer and chat template from
the first shard, checks control token IDs and serializes requests. Chat accepts
text, including streamed replies. Thinking defaults to off. Sampling supports
temperature, top_k, top_p, stop strings and seed. The context limit includes both prompt and completion. Use --capacity
to set a smaller limit. Keep space for new tokens when filling the 262144-token context.
For a retrieval check across the dense boundary run
`PYTHONPATH=tools python tests/flash_next_retrieval.py index.json build/flash-next`.
This profile accepts text only. Use a separate model ID for vision or tools.
For native speculation see the resident graph section below.

The last chat event (or JSON response) carries llama-server timings.
The local /metrics endpoint exposes counters since worker startup and
the last rates. Only uncached prompt tokens count toward prompt speed.

## Reproducing the native comparison

Run from the checkout with engine shaders already built. Compile
tests/flash_perf.cpp against matching llama.cpp headers and shared libraries
(libllama, libggml, libggml-base). In a scratch directory run the binary
with the first model shard and a quoted text prompt of 2 to 128 tokens.
Redirect stdout to oracle.log. The first line holds the prompt IDs.
The binary also writes oracle.bin with the prefill logits. No MTP is used.
An optional third argument from 2 to 16384 caps the number of input IDs,
uses mmap for the large embedding table and writes only the final logits.
Use a separate output directory per input. Pass those directories to
`tests/flash_sweep.py INDEX BUILD CASE_DIR ...` for repeated measurements.

From the checkout run:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SHIFTER_FN_PROFILE=1
python tests/flash_perf.py INDEX build/flash-next ORACLE_LOG
bash tests/build_flash_shi4.sh GGML_INCLUDE GGML_LIB
python tests/flash_perf.py INDEX build/flash-next ORACLE_LOG --shi4
```

Both paths feed the last input token followed by the same 15 cyclic
prompt tokens. No logits are sampled for this throughput comparison.
Run the two engines sequentially. The first pass includes loading or fitting.
In the SHI4 experiment all 48 routed layers use the production A8 and SHI4
projection shaders with H512 for gate/up and H128 for down. The fitter
uses three candidate row scales and no channel refinement to bound conversion
time. Only selected experts are converted and retained in a per-layer cache
of 192 slots. The GGUF remains unchanged. The score for an identical warm
replay is an upper bound when a real conversation selects new experts.

For a separate four-iteration fit on sampled matrices, build
tests/flash_native.cpp with src/vk.cpp, src/vk_fit.cpp, -Isrc, -std=c++20
and -lvulkan as build/native. Run
`python tests/flash_native.py INDEX ORACLE_LOG capture` in the same checkout.
The native microbenchmark times the two projections separately and does
not include host SwiGLU, fitting or uploading weights. The full runtime
benchmark includes the fused SwiGLU path.

## Resident Vulkan graph

Set `SHIFTER_FN_GRAPH=1` for the text-only Flash Next executor.
The process reads the routed weights directly into Vulkan allocations before
reporting ready. Allow about 43 GiB for these experts plus dense weights, state,
KV and workspace. Allow for the shared CPU/GPU memory budget. Do not start a second
benchmark worker while a large model is resident. A full non-mmap reference
run also allocates the CPU embedding table. Unload other models and enforce
a separate cgroup memory limit on standalone benchmarks.

The graph reads the original GGUF and performs inference in Shifter. It
expects the 48-layer qwen4exp layout and 32-lane subgroups. The worker
serializes access to its single sequence. Attention is dense for the first
2048 positions. GPU selection of pooled blocks continues to `SHIFTER_FN_GPU_LIMIT`
(32768 by default, up to 262144),
then the worker flushes KV and the index into the host implementation.
PLE lookup and convolution stay on the host. Unset the graph and remove
`--draft` and `--draft-extend` to use the original executor, including for SHI4 fitting experiments.

The server reuses the most recent prompt or its continuation when the
entire saved token sequence matches the new prefix and both `user` and
`prompt_cache_key` match. It cannot rewind a recurrent state to a shorter
common prefix. Set `cache_prompt` to false for an uncached request.
`SHIFTER_FN_PREFIX_CACHE=0` disables the server cache.

### Native multi-token prediction

Add `--draft PATH` for the self-contained Q8_0 draft with a 64k shortlist
and set `SHIFTER_FN_DRAFT_GRAPH=1` for its resident Vulkan graph. The full
vocabulary variant is supported. Allow about 3 GiB extra for resident
experts and the draft output. The verifier saves a log of keys, decays and
rank-one updates (~9 MiB at width 8) and the convolution rings (~30 MiB).
It commits the accepted prefix on the GPU with the original FP32 recurrence.
The draft sees up to 256 prompt tokens and uses at most 2048 positions.
The target keeps all its context. It samples each verified row, discards
the suffix after a mismatch and restores the corresponding GDN and PLE
states. The next tile overwrites any speculative KV suffix.

The default policy starts at four inputs and can try eight. With
`SHIFTER_FN_MTP_ADAPTIVE=1` the verifier uses two to eight inputs including
one pending token. It compares expected accepted tokens per millisecond and
can switch to a target-only step. At the end of the draft window the worker
seeds a new window from the current target suffix. Requests for fewer than
16 output tokens skip MTP. Set `speculative` to false to bypass it.

Use `--draft` with dv64k and `--draft-extend` with its corresponding full
Q8_0 draft to add Cyrillic rows and up to 8192 distinct prompt IDs.
`SHIFTER_FN_MTP_LOOKUP=1` enables verified literal continuations.
`SHIFTER_FN_VERIFY_HEAD=1` appends the output projection to verification.
Adaptive sampling defaults to probabilistic acceptance at positive
temperatures without a seed. Explicit seeds keep target draws by default.
Set `speculative_sampling` to `probabilistic` to opt in with a seed.

Timings include `draft_n`, `draft_n_accepted` and `draft_rounds`. A round
is a verified tile. A discarded suffix counts toward proposal cost, but
only positions tested before or at the first mismatch enter `mtp_tested_n`.
Run `tests/flash_spec_check.py INDEX BUILD DRAFT
ORACLE_LOG ...` to compare greedy output with sequential decode.

Build with `make flash-next` as above. Run checks sequentially, with one
benchmark worker at a time. Use the same input IDs and no prefix reuse.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SHIFTER_FN_PROFILE=1
python tests/flash_next_codecs.py INDEX build/flash-next
export SHIFTER_FN_GRAPH=1
python tests/flash_graph_check.py INDEX build/flash-next ORACLE_LOG
python tests/flash_perf.py INDEX build/flash-next ORACLE_LOG
```

For the regression test generate ORACLE_LOG from the text
`The capital of France is Paris. The capital of Germany is`.
The test compares graph and tiled logits after zero, one and two copies
of the prompt and exercises the QSA boundary with a synthetic zero prefix.
Use a separate longer prompt for prefill throughput. Report median pp and tg
from the three warm passes. The one-time resident load happens before pp.

The prompt graph accepts up to 4096 tokens per tile. The default is 512.
For the 780M profile set `SHIFTER_FN_TILE=4096` and `SHIFTER_FN_WMMA=1`.
The first tile ends at position 2048 even if a larger one is requested.
Allow roughly one MiB of scratch per configured token. The runtime reads
independent n-gram slices while the first transformer layer runs.

On cooperative-matrix devices, WMMA uses 128×128 dense blocks for Q8_0
and Q6_K. For batches of at least 128, the GPU groups the router's
(token, slot) pairs by expert, then dispatches one 128×32 matrix block per
row block and group. Gate and up weights stay in IQ2_XXS, IQ2_S or
IQ3_XXS, down weights in IQ4_NL, Q2_0 or Q5_0. The shader dequantizes
in registers and scatters results back in the original order. Smaller
batches use groups of 8, 4, 2 and 1. Single-token decode bypasses sorting.

WMMA rounds matrix inputs to FP16 and accumulates in FP32. Routing and
token probabilities may change. Leave `SHIFTER_FN_WMMA` unset for FP32
projections. `SHIFTER_FN_TILED=0` disables tiled dense projections.
`SHIFTER_FN_PROMPT=0` restores the previous prompt path and requires
omitting the draft. `SHIFTER_FN_TRACE=1` prints per-dispatch GPU
timestamps for short command buffers and affects throughput.

Check a warm prompt of at least 4096 tokens with `tests/flash_sweep.py`
and a second prompt of at least 6144 to exercise the full post-QSA tile.
Compare the last top token and KL against the oracle. Also check the
sequential and speculative outputs with the same target settings.


## Comparing draft settings

`--draft-head-tiles N` is an optional bound on the number of complete
projection tiles to retain from a reduced Q8_0 draft with an absolute
I64 `d2t` table. It needs `--draft-extend` and the matching full draft.
The default of zero retains the whole shortlist. Smaller values can save
bandwidth at the cost of fewer accepted proposals. Compare on the intended
languages and code. Neither option truncates the target vocabulary.

For an isolated benchmark use `python tests/flash_mtp_context.py --help`.
Supply 262144 token IDs in little-endian int32 format with `--ids` and
a JSON list of up to 128 IDs with `--suffix`. Prepare both with the
checkpoint tokenizer. Use a fresh path for `--out`. The output contains
generated text and IDs. Use public or synthetic inputs only for shared results.
The prefix is extended at 32K, 64K, 128K, and 256K, reserving 320 tokens
for the suffix and the reply. Each branch restores the same model state.
Count only distinct prefill segments. Compare generation as the total number
of post-prefill steps divided by their combined elapsed time.

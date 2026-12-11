# Serving, API Extensions, and Direct CLI

Reference guide for `serve.py` (OpenAI-compatible HTTP server) and `build/engine` (standalone Vulkan CLI). For installation and quick-start model downloads, see [`README.md`](README.md).

---

## Supported model IDs and defaults

`serve.py` auto-detects the GGUF or EXL3 safetensors architecture, embedded/local tokenizer, Jinja chat template, EOS tokens, and tool-call / reasoning-tag parsers:

| Model checkpoint | Default `--name` | Drafter defaults | Companion files auto-detected next to `--model` |
|---|---|---|---|
| **Qwen4-35B-A3B (`EXL3`)** ([`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)) | directory basename *(e.g. `qwen4-exl3-4.17bpw`)* | `--spec-k 3 --mtp-vocab 65536` | `tokenizer.json` + `chat_template.jinja` inside dir; engram & `mmproj-F16.gguf` in dir or `../qwen4/` |
| **Qwen4-35B-A3B (`SHI4`)** ([`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)) | `qwen4-35b-a3b-shi4` | `--spec-k 3 --mtp-vocab 65536` | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`--engram`), `mmproj-F16.gguf` (`--mmproj`, disable with `--mmproj none`) |
| **Inkling-2-Mini** ([`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)) | `inkling-2-mini` | `--spec-k 7 --mtp-vocab 0` (when `--draft` is passed) | Pass `--draft models/inkling2/Inkling-2-Mini-DSpark.gguf` |
| **Qwen3.6-35B-A3B** ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)) | `qwen3.6-35b-a3b-sq4` | `--spec-k 3 --mtp-vocab 65536` | — |

Key `serve.py` flags:

- `--model PATH`, `--engram PATH`, `--mmproj PATH|none`, `--draft PATH`
- `--host 127.0.0.1`, `--port 8000`, `--name MODEL_ID`
- `--capacity 204800` (sparse virtual KV context limit reported as `max_model_len` in `/v1/models`)
- `--image-max-tokens 4096` (max visual tokens per image before `smart_resize` downscaling)
- `--cache-dir ~/.cache/shifter-780m` (set empty `""` to disable disk prefix cache persistence)
- `--spec-k N`, `--mtp-vocab V` (`--spec-k 0` disables speculative decoding)
- `--no-thinking` (default thinking off when requests omit `enable_thinking` / `reasoning_effort`)
- `--no-preserve-thinking` (strip `<think>` blocks from earlier assistant turns instead of keeping them for KV prefix cache reuse)

Only one request runs at a time; ephemeral background utility prompts (such as title generation) run without clobbering the live KV cache.

---

## Thinking and sampling parameters

- **Qwen4-35B-A3B** ([`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)) supports both binary `enable_thinking` (`true`/`false`) and OpenAI `reasoning_effort` (`"none"`/`"off"`/`"disabled"` → `"off"`, `"minimal"`/`"low"` → `"low"`, `"medium"`/`"high"` → `"high"`, `"xhigh"`/`"max"` → `"xhigh"`), top-level or inside `chat_template_kwargs` / `reasoning.effort`.
- **Inkling-2-Mini** ([`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)) supports continuous `reasoning_effort` (`0.0–0.99`, or presets `"none"`=`0`, `"minimal"`=`0.1`, `"low"`=`0.2`, `"medium"`=`0.7`, `"high"`=`0.9` default, `"xhigh"`/`"max"`=`0.99`) and a hard no-think prefill when thinking is turned off without `tools`.
- **Qwen3.6-35B-A3B** ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)) uses a binary thinking toggle (on by default): `chat_template_kwargs.enable_thinking`, top-level `enable_thinking`, or `reasoning_effort` (`"none"`/`"off"`/`"disabled"` off; `"minimal"`..`"max"` on).
- **Multi-turn thinking preservation:** `preserve_thinking` (top-level or in `chat_template_kwargs`, defaults to `true`; disable globally with `--no-preserve-thinking`).
- **Sampling parameters** (supported on `/v1/chat/completions` and `/v1/completions`, lossless with speculative decoding):
  - `temperature` (default `0.6`, `<= 0` for greedy), `top_p` (default `0.95`), `top_k` (default `20`), `min_p` (default `0.0`), `presence_penalty` (default `0.0`), `repetition_penalty` (default `1.0`, applied over generated tokens), and `seed`.

Recommended Qwen3.6-35B-A3B presets from Hugging Face:

| Preset | Thinking | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Precise coding** (default) | on | `0.6` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **General reasoning** | on | `1.0` | `0.95` | `20` | `0.0` | `1.5` | `1.0` |
| **Non-thinking / instruct** | off (`enable_thinking: false`) | `0.7` | `0.8` | `20` | `0.0` | `1.5` | `1.0` |

---

## Image input (Qwen4-35B-A3B)

With `mmproj-F16.gguf` (from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) placed next to the Qwen4 checkpoint (or passed explicitly via `--mmproj PATH`), `serve.py` loads the 27-layer F16 ViT + 2×2 `qwen3vl_merger` on Vulkan (`~889 MB` VRAM) and accepts OpenAI multimodal `messages[].content` parts (`{"type": "image_url", "image_url": {"url": ...}}` or `{"type": "image", "image_url": ...}`):

- Supported image sources: `data:image/...;base64,...` data URIs, `http(s)://` URLs, and (when `--host` is loopback: `127.0.0.1`, `localhost`, `::1`) `file://` URLs or local file paths.
- Images are resized with `smart_resize` (`32×32` patch-merge grid alignment, capped at `--image-max-tokens`, default `4096`), encoded on Vulkan via `vit_*.comp`, spliced directly into layer-0 embeddings across `<|image_pad|>` tokens with 3D interleaved MRoPE (`sections=[11, 11, 10]`, `freq_base=1e7`), and keyed in the in-memory/live KV prefix cache by `(image_token_id, sha256)` so distinct same-size images never collide. Disk prefix checkpointing is automatically skipped when image tokens are in the prefix. Pass `--mmproj none` to disable vision loading.

---

## Prefill progress streaming (OpenAI SSE extension)

When calling `POST /v1/chat/completions` with `"stream": true`, `serve.py` sends the initial `{"role": "assistant"}` chunk immediately and then emits periodic **prefill progress chunks** roughly every **`0.5` seconds** while prompt tokens are being prefilled (before the first generated token arrives).

Each progress event is a valid OpenAI `chat.completion.chunk` SSE packet (`data: {...}\n\n`) with an empty `delta: {}`, `finish_reason: null`, and a top-level `"prefill"` object:

```json
{
  "id": "chatcmpl-0123456789abcdef0123456789abcdef",
  "object": "chat.completion.chunk",
  "created": 1733338000,
  "model": "qwen4-35b-a3b-shi4",
  "choices": [
    {
      "index": 0,
      "delta": {},
      "finish_reason": null
    }
  ],
  "prefill": {
    "done": 4096,
    "total": 12288,
    "prompt_tokens": 24576,
    "cached_tokens": 12288,
    "cache": "live@12288",
    "percent": 33.3,
    "tok_s": 910.2,
    "elapsed_s": 4.5,
    "eta_s": 9.0
  }
}
```

Field reference:

| Field | Type | Description |
|---|---|---|
| `done` | int | Uncached prompt tokens prefilled so far (`0..total`, monotonically non-decreasing) |
| `total` | int | Uncached prompt tokens requiring prefill (`prompt_tokens - cached_tokens`) |
| `prompt_tokens` | int | Total tokenized prompt length |
| `cached_tokens` | int | Prefix tokens reused from KV/state cache before prefilling started |
| `cache` | string | Prefix cache source (`"miss"`, `"live@N"`, `"snap@N"`, `"pinned@N"`, `"disk@N"`, or `"ephemeral"`) |
| `percent` | float | Completion percentage (`0.0`–`100.0`) |
| `tok_s` | float | Average prefill throughput so far (`done / elapsed_s`) |
| `elapsed_s` | float | Wall seconds elapsed since prefill started |
| `eta_s` | float | Estimated seconds remaining (`(total - done) / tok_s`, or `0.0` when complete / unknown) |

Client notes:

- **Backwards-compatible:** Standard OpenAI clients ignore `prefill` and treat `delta: {}` + `finish_reason: null` as a no-op heartbeat (which also prevents client TTFT timeouts on large prompts).
- **Completion signal:** If a request's prefill lasts long enough (`>= 0.5 s`) to emit progress chunks, one final chunk with `done == total`, `percent == 100.0`, and `eta_s == 0.0` is emitted before token generation begins. Short/fully-cached prompts under `0.5 s` emit no extra chunks.
- **Opt-out:** Set `"prefill_progress": false` or `"stream_options": {"include_prefill": false}` in the request JSON to suppress `prefill` chunks.

---

## Streaming errors and worker recovery

- `POST /v1/chat/completions` with `"stream": true` commits the `200` chunked SSE response before prompt prefill. If the request fails after that point, the stream carries a single error event and a terminating zero-length chunk instead of a second HTTP status line:

  ```
  data: {"error": {"message": "engine exited", "type": "server_error"}}

  0
  ```

  The error event replaces the `data: [DONE]` sentinel, so treat the error event or the closed chunked body as the end of the stream. Failures before streaming starts keep the normal JSON error response (`400` for request validation, `500` for engine failures). A successful stream still ends with `data: [DONE]` followed by the terminating chunk.
- If the engine worker exits, its pipes break, it writes output that is not a JSON reply, or it reports an error the server does not recognize as input validation, the server retires it, starts a replacement with the same argv, and fails the in-flight request without replaying it, since output may already have been streamed. Each retirement advances an internal worker generation and drops live KV bookkeeping and GPU pin slots. Disk prefix snapshots and the background-compaction idle gate survive, and later requests reload the disk snapshots. Background compaction candidates created by a retired worker are discarded without sending cleanup requests to the failed worker.
- Worker error replies that reject a request before changing worker state (the capacity check, a generation op before any feed, an unknown op, or an unparseable request line) return `400` and keep the worker running. Any such rejection also drops the server's live KV bookkeeping, so the next request resets and refeeds instead of reusing a prefix the worker may no longer hold. Other worker errors retire the worker, because their state effects cannot be verified.
- If a replacement worker fails to start, including when it replies with an error or an incomplete startup hello, that request fails with the original error and a later retirement retries the spawn. Worker startup has no timeout, and there is no inference timeout: a worker that hangs while loading or running a kernel blocks the request. Worker termination is bounded: the server sends SIGTERM, waits 5 s, then sends SIGKILL and waits 5 s more. A worker that survives the kill is logged to stderr and abandoned so recovery still proceeds.

---

## OpenCode configuration

For **OpenCode** (v2.4+), put sampling parameters and `enable_thinking` / `reasoning_effort` under `"body"` (not `"settings"`, which `@ai-sdk/openai-compatible` drops from the HTTP payload) and set `"compatibility": {"reasoningField": "reasoning_content"}` so prior thinking blocks are sent back on follow-up turns and hit the live KV cache. Example `~/.config/opencode/opencode.json` covering all three served models:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "shifter": {
      "package": "@ai-sdk/openai-compatible",
      "name": "shifter-780m",
      "settings": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4-35b-a3b-shi4": {
          "name": "Qwen4-35B-A3B SHI4 (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0
          },
          "variants": [
            {
              "id": "no-thinking",
              "body": {
                "enable_thinking": false,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            }
          ]
        },
        "qwen3.6-35b-a3b-sq4": {
          "name": "Qwen3.6-35B-A3B SQ4 (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0
          },
          "variants": [
            {
              "id": "coding",
              "body": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0
              }
            },
            {
              "id": "general",
              "body": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            },
            {
              "id": "no-thinking",
              "body": {
                "enable_thinking": false,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            }
          ]
        },
        "inkling-2-mini": {
          "name": "Inkling-2-Mini SHI4 + DSpark (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "reasoning_effort": "high"
          },
          "variants": [
            {
              "id": "no-thinking",
              "body": {
                "reasoning_effort": "none"
              }
            },
            {
              "id": "minimal",
              "body": {
                "reasoning_effort": "minimal"
              }
            },
            {
              "id": "low",
              "body": {
                "reasoning_effort": "low"
              }
            },
            {
              "id": "medium",
              "body": {
                "reasoning_effort": "medium"
              }
            },
            {
              "id": "high",
              "body": {
                "reasoning_effort": "high"
              }
            },
            {
              "id": "max",
              "body": {
                "reasoning_effort": "max"
              }
            }
          ]
        }
      }
    }
  }
}
```

---

## Direct CLI and verification gates

```sh
build/engine --model models/qwen4/Qwen4-35B-A3B-SHI4.gguf --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ids 760,6511,314,9338,369 --spec-k 3 --mtp-vocab 65536 --gen 64
build/engine --model models/inkling2/Inkling-2-Mini-SHI4.gguf --draft models/inkling2/Inkling-2-Mini-DSpark.gguf --ids 760,6511,314,9338,369 --spec-k 7 --gen 64
build/engine --model models/Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
```

- Flags: `[--engram PATH] [--mmproj PATH] [--draft PATH] [--prefill] [--gen N] [--spec-k K] [--mtp-vocab V] [--capacity N] [--chunk 4096] [--layers-per-submit 2] [--timing]`.
- Verification gates: `--check-decode`, `--check-mtp`, `--check-verify`, `--probe-vision`, `--trace`, `--layers`, `--probe`.
- Queue priority: By default `build/engine` runs on a dedicated **async-compute** Vulkan queue at **`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`** (off the compositor's GFX ring, so the desktop stays responsive during prefill and decode; override with `ENGINE_GPU_QUEUE=gfx` or `ENGINE_GPU_PRIORITY=medium`). Prefill defaults to `--chunk 4096` (clamped to `--capacity`) and `--layers-per-submit 2`.

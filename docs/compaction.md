# Shifter-780M: Transparent Background Context Compaction — Design & Evaluation Plan

Status: **Phase 1B measured · Phase 2 & Phase 3 implemented & verified**

This document translates the Shifter-780M transparent context compaction architecture into a concrete implementation and evaluation plan grounded in the current codebase (`shifter_serve/`, `src/serve.cpp`, `src/model.hpp`, `src/model.cpp`, `src/qwen4.cpp`) and LXA integration (`lexell/lib/openai.lxl`, `lexell/cmd/lxa_compact.lxl`, `lexell/cmd/lxa_store.lxl`).

---

## 1. Phase 1 Codebase & LXA Verification Summary

### 1.1 LXA Usage & Compaction Trigger Interaction
- `lexell/lib/openai.lxl` (`usageOf`) reads `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, and `completion_tokens_details.reasoning_tokens`.
- `lexell/cmd/lxa_store.lxl` (`recordReply`) updates `agent.prompt_tokens = u.input + u.output` and `agent.prompt_seq = seq`.
- `lexell/cmd/lxa_compact.lxl` (`estimate`, `due`) estimates the next request as `a.promptTokens + sum(chars/4 for items with seq > a.promptSeq)` and triggers LXA-side compaction when `context - est < reserve(context, s)` (default reserve: `15%` of `context`, clamped to `[MIN_RESERVE, context / 2]`).
- **Implication for Shifter:**
  1. Reporting `effective_prompt_tokens` as `usage.prompt_tokens` must be an **explicit opt-in** (`--report-effective-usage`). When enabled alongside `--compaction mask`, LXA tracks effective context (`16K -> 24K -> 32K -> 16K`) and avoids triggering its own redundant foreground compaction as long as Shifter keeps effective context well below `context - reserve`.
  2. Shifter should also emit `prompt_tokens_details.cached_tokens` and `completion_tokens_details.reasoning_tokens` in `usage`.

### 1.2 Shifter State, Prefix Caching, and Preemption Surfaces
- **HTTP/control layer (`shifter_serve/`):**
  - `Engine` drives a single `build/engine --serve` stdio JSON-lines worker under `Engine.lock`.
  - Four prefix tiers already exist (`live`, `active` state-only slots `2..4`, `pinned` GPU KV+state slots `0..1` capped at `PIN_MAX_TOKENS = 32768`, and `disk_pins`).
  - `Engine.run_ephemeral` currently only saves/restores `live` state when `0 < len(self.tokens) <= 32768`; longer conversations are reset on ephemeral requests. (Phase 3 candidate/active state work must not break active-state preservation.)
- **C++ engine (`src/model.hpp`, `src/model.cpp`, `src/qwen4.cpp`, `src/serve.cpp`):**
  - Full Qwen4 state consists of:
    1. `state_` (30 GDN recurrent layer states + 9-token PLE conv ring).
    2. `kv_` (sparse virtual paged KV across `qsaLayers_`, default `capacity = 204800`).
    3. `qsaRawK_` and `qsaPooledK_` (sparse virtual paged QSA indexer keys).
    4. `pleTokenRing_[2]`, `mtp_last_h`, `lastLogits_`, and `mrope` coordinates (`mropeActive_`, `ropeDelta_`, `ropeCoords_`).
  - `Model::snapshot(slot, saveKv=true)` and `Model::restore(slot)` already capture and restore all of these components, though snapshots currently allocate dense contiguous GPU buffers rather than sharing prefix pages.
  - `qwen4_prefill` splits work into `--chunk 4096` batches and calls `gpu_.submit_wait()` every `--layers-per-submit 2` layers while reporting progress on stdout. This gives a clean natural preemption boundary for Phase 3 resumable background prefill.

### 1.3 Qwen4 Chat Template Constraints (`chat_template.jinja`)
- Reorders contiguous text-only `role == "tool"` messages to match the preceding `assistant` message's `tool_calls[].id` order.
- Preserves `reasoning_content` across turns by default (`preserve_thinking=true` in `shifter_serve/generation.py`) so historical KV prefixes stay valid.
- Renders `tool` messages as `<|im_start|>tool\n{content}\n<|im_end|>\n` without rendering `tool_call_id` into text; `tool_call_id` is still required by the template's ordering pass and by OpenAI semantics.

---

## 2. Phased Implementation Architecture

### Phase 2: Synchronous Deterministic Turn Compaction (`shifter_serve/compaction.py` + `shifter_serve/generation.py`)
Opt-in via CLI flags (default `--compaction off`):
- `--compaction {off,mask,bg_mask}` (default `off`)
- `--compact-start-tokens 24576` — start compacting once effective context reaches this threshold (hard ceiling in `bg_mask` mode).
- `--compact-target-tokens 16384` — target effective context size after compaction.
- `--compact-protect-tokens 12288` — minimum recent context (in tokens, rounded up to a complete turn boundary) kept verbatim.
- `--compact-min-savings 2048` — minimum token reduction required to justify rebuilding the KV prefix.
- `--compact-bg-chunk 512` — tokens per preemptible background prefill slice in `bg_mask` mode.
- `--compact-bg-start-tokens 0` — effective tokens to begin background candidate prefill (`0` = auto `max(min(start, target + 2048), start - 4096)`).
- `--compact-min-free-mib 4096` — pause/abandon background candidate buffers if Linux `MemAvailable` falls below this threshold.
- `--report-effective-usage` — opt-in flag to report effective prompt tokens in `usage.prompt_tokens` instead of original prompt tokens.
- `--compact-mask-reasoning` — optional flag (default `false` in Phase 2) to also mask historical `reasoning_content` inside compacted turns.

#### Logical Turn & Tool-Cycle Segmentation
1. **Leading system prefix:** contiguous leading `system` / `developer` messages (plus `tools` schema) are immutable and never compacted. Mid-conversation `system`/`developer` messages are also preserved verbatim.
2. **Logical turns (`Turn`):**
   - Starts at a user-initiated `user` message (excluding synthetic `<tool_response>` user-wrapped messages if present).
   - Consumes all subsequent `assistant`, `tool`, and tool-response messages until the next user-initiated message.
   - **Tool-cycle grouping:** within a turn, each `assistant` message with `tool_calls` plus its associated `tool` responses (matched by `tool_call_id` or contiguous following `tool` messages) forms an atomic `ToolCycle`. A `tool_calls` message is never split from its tool responses.
   - **Completed vs active turn:**
     - Any turn followed by a subsequent user-initiated turn is **completed** (unless it has unresolved/pending tool calls with no following assistant completion, in which case its incomplete tail is flagged).
     - The final turn in `messages` is treated as **active** whenever it ends with a `user` message, a `tool` message, or an `assistant` message with `tool_calls` (or if it is the last turn in a live multi-step request). Only prior turns before the active turn are eligible for Phase 2 historical compaction.

#### Sticky Semantic Prefix Mapping & Hysteresis (Sawtooth KV Reuse)
Recomputing the compaction boundary dynamically on every request would shift the boundary by one turn each step and invalidate the live KV cache every turn. Instead, `CompactionManager` maintains per-conversation sticky state keyed by `(system_and_tools_hash, first_turn_identity)` (with bounded LRU):
- Each turn receives a deterministic `turn_id` hash computed from its normalized ordered messages and preceding prefix hash.
- The manager tracks `compacted_turn_hashes` (or the contiguous prefix `compacted_turn_count` whose original turn hashes still match).
- **Prefix stability:** if an incoming request matches the previously compacted turn identities for `[0 .. k)` and the new effective context is still `< compact_start_tokens`, Shifter applies the **exact same** masking decisions to `[0 .. k)` and leaves `[k .. end)` verbatim. The resulting token stream shares 100% of its prefix with `Engine.tokens`, yielding a **`live@N` KV cache hit**.
- **Triggered advancement:** only when `effective_tokens >= compact_start_tokens` (and the candidate boundary up to `protect_tokens` saves `>= compact_min_savings` tokens and has `>= 1` newly eligible completed turns) does the manager advance `k` to include older completed turns until `effective_tokens <= compact_target_tokens` (or no further eligible completed turns remain), producing the `16K -> 24K -> 32K -> 16K` sawtooth.
- **Edit / branch safety:** if earlier turns were edited or regenerated (turn hash mismatch at index `< k`), the sticky watermark automatically truncates to the longest matching prefix before re-evaluating.

#### Deterministic Observation Masking Format
For tool responses inside compacted turns (`index < k`) whose original size exceeds a small floor (default `min_tool_tokens = 128`, so tiny responses like `"ok"` or short errors are left intact):
- Replace text content with a deterministic, template-safe placeholder:
  ```text
  [Historical tool output omitted.
   Tool: <tool_name>
   Target: <compact_arg_summary>
   Status: <ok|error>
   Original size: <orig_tokens> tokens (<orig_lines> lines)]
  ```
- Preserve `role: "tool"`, `tool_call_id`, `name`, and any image parts (or skip masking multimodal tool messages in Phase 2).
- Never mask tool outputs shorter than the placeholder itself (`net_savings <= 0`).

#### Usage & Diagnostics Reporting
- Internal accounting per request:
  - `original_prompt_tokens`
  - `effective_prompt_tokens`
  - `cached_tokens` (from `Engine.prepare` prefix reuse)
  - `newly_prefilled_tokens` (`fed`)
  - `compacted_turns`, `masked_tool_outputs`, `saved_tokens`, `compaction_rebuilt`
  - `background_compaction_tokens` (`0` in Phase 2)
- Emitted in OpenAI response `usage`:
  - `prompt_tokens`: `effective_prompt_tokens` if `--report-effective-usage` else `original_prompt_tokens`
  - `prompt_tokens_details`: `{"cached_tokens": cached_tokens}`
  - `completion_tokens_details`: `{"reasoning_tokens": reasoning_tokens}`
  - `shifter_compaction`: diagnostics dict (when compaction is enabled)

---

### Phase 1B & Phase 3 Measured Results (`qwen4-exl3-4.17bpw`, Radeon 780M)
- **Phase 1B Context Curves (`shifter_tools/bench_ctx_curve.py`):**
  - Full prefill: `1,014.8 tok/s` @ `4K`, `988.4 tok/s` @ `8K`, `952.3 tok/s` @ `16K`, `930.8 tok/s` @ `24K`, `915.9 tok/s` @ `32K`.
  - Incremental `2K` prefill: `975.0 tok/s` @ `2K->4K` down to `838.1 tok/s` @ `30K->32K` (`-14%`).
  - Decode: `23.95 -> 23.52 tok/s` (1-tok) and `41.49 -> 43.50 tok/s` (MTP `K=3`) across `4K..32K`.
  - GPU `snapshot(kv=True)` / `restore`: `39.40 ms` / `14.68 ms` @ `16K`, `79.44 ms` / `25.27 ms` @ `32K`.
- **Phase 3 (`bg_mask`, implemented in `src/model.cpp`, `src/serve.cpp`, `shifter_serve/compaction.py`, `shifter_serve/generation.py`):**
  - Added `free_snapshot` and `mem_info` stdio ops in C++ plus `CAND_SLOT`/`FG_SAVE_SLOT` preemptible background prefill, conversation-growth catch-up, and atomic promotion in `shifter_serve/generation.py`.
  - Background candidates are tracked **per conversation session key**: an interleaved conversation (title request, another client, LXA compaction probe) updates only its own recorded state and revision, so it cannot abandon an in-flight candidate for the main session.
  - Verified on `qwen4-exl3-4.17bpw`: background candidate prefill preempted cleanly (`3s` gap, foreground restored `23,125` cached tokens with `6.605s` TTFT), resumed from `pos=3662` with catch-up to `19,810`, atomically promoted (`background_compaction_tokens=19,220`), and served `turn_7` (`30,623` original -> `23,553` effective) with `19,810` cached tokens (`8.767s` TTFT, `constraint_ok=true`).

### Phase 4–6 Roadmap
- **Phase 4 (Adaptive Scheduling):** Piecewise-linear prefill throughput cost model + historical tool-call idle distribution (`tool_name -> duration quantiles`) + hysteresis.
- **Phase 5 (Long Active Turns):** Completed tool-cycle observation masking inside an active turn exceeding threshold while protecting active user request, recent tool cycles, and outstanding tool calls.
- **Phase 6 (Intelligent Compaction):** Selective LLM turn summarization from authoritative source turns + optional `retrieve_tool_output` / recovery.

---

## 3. Evaluation & Measurement Plan

To measure whether compaction helps or hurts — both speed and agent quality — evaluation is split into **three tiers**:

### Tier A: Deterministic Offline Replay & Unit Verification (`tests/test_compaction.py` + `shifter_tools/eval_compaction.py`)
Runs without GPU contention on synthetic and captured multi-turn OpenAI/LXA coding transcripts:
1. **Structural correctness:**
   - System prompt, tools, all user messages, active turn, and final assistant responses preserved verbatim.
   - Parallel tool-call groups never split; `ChatTemplate` renders without error and tokenizes cleanly.
   - Branching / edited history invalidates only the diverged suffix.
2. **Compression & KV cache hit simulation:**
   - Measures `original_tokens`, `effective_tokens`, `compression_ratio`, `sawtooth_rebuilds`, `simulated_prefix_reuse_rate` (`cached_tokens / effective_tokens`), and `estimated_prefill_ms` using a parameterized throughput curve (`1000 tok/s @ 4K` -> `625 tok/s @ 28K`).
   - Compares: (a) No compaction, (b) Naive un-sticky sliding masking (shows KV cache thrashing!), (c) Sticky sawtooth turn masking (`--compaction mask`).

### Tier B: Server-Level Replay Benchmark (`shifter_tools/eval_compaction.py --live-url ...`)
Replays realistic 20–40 turn coding-agent traces (e.g. LXA-style sessions with `read_file`, `rg`, `build`, `test` outputs reaching 32K–64K tokens) against `shifter-serve` with `--compaction off` vs `--compaction mask --report-effective-usage`:
- Measures actual **TTFT (ms)**, **prefill tokens/sec**, **decode tokens/sec**, **total wall-clock inference time**, **cache hit distribution (`live@N` vs `miss`)**, **peak RSS/VRAM**, and **number of LXA-equivalent foreground compactions avoided**.
- Also verifies **next-token / constrained answer retention**: injects factual constraints early in Turn 1 (e.g., *"Do not introduce external dependencies; return exit code 2 on bad input"*), fills Turns 2–15 with 30K tokens of noisy tool output, and checks whether the model still obeys Turn 1 constraints and answers recall probes accurately.

### Tier C: End-to-End Coding Agent Benchmark (`lexell-agent-eval` + real multi-turn LXA tasks)
Runs LXA against `shifter-serve` (`--compaction off` vs `--compaction mask --report-effective-usage`) on multi-step coding tasks (extending `lexell-agent-eval` with multi-turn debugging/refactoring tasks that naturally exceed 32K tokens):
- **Task success rate & test pass rate** (correctness).
- **Re-read / extra tool-call overhead** (how often the agent re-reads a previously masked file vs total steps).
- **Constraint retention rate** (explicit early user constraints respected at final edit).
- **End-to-end wall-clock completion time**, **median & p95 TTFT**, and **whether LXA's foreground summarizer was ever triggered**.

---

## 4. Assessment of Incremental Turn Backbriefs (Phase 6 Guidance)

Evaluating the *Incremental Turn Backbriefs* architectural notes against measured Radeon 780M performance (`~916–1,015 tok/s` prefill vs `~24 tok/s` 1-tok / `~41 tok/s` MTP decode):

1. **Adopted immediately (zero LLM decode cost):**
   - **Deterministic evidence preservation:** `extract_tool_evidence` in `shifter_serve/compaction.py` retains exit codes, test pass/fail/skip counts, compiler/runtime errors, and benchmark metrics verbatim inside masked placeholders instead of discarding them.
   - **Separation of preparation from activation:** `bg_mask` already prepares `CAND_SLOT` before activating it at sawtooth boundaries rather than mutating the prefix on every turn.
2. **Where Radeon 780M hardware constrains LLM backbriefing:**
   - One token of decode (`~24–42 ms`) costs **~25–42 tokens of prefill** (`~1 ms/tok`). Generating a `250`-token LLM backbrief (`~6–10s` decode + `~2–4s` prefill) only breaks even if it saves `>= ~10,000` cumulative prefill tokens across subsequent KV rebuilds, and on `50–64 GiB` shared memory an extra ephemeral decode + KV snapshot must respect SSD Engram page-cache pressure.
   - Therefore, **deterministic masking + evidence preservation** remains the default first layer; immutable per-turn LLM backbriefs (cached by `turn_hash` and activated in batches) should be reserved for oversized/reasoning-heavy turns (`>= 4K–6K` tokens remaining after masking) when idle GPU time and memory are ample.
3. **Server vs. Agent Harness (LXA) Boundary:**
   - Process/turn interruption metadata, on-disk transcript archival, and explicit `history_search` / `history_read` retrieval tools belong primarily in the agent harness (LXA already implements these in `lxa_store.lxl` and `lxa_tools.lxl`), keeping Shifter's HTTP proxy transparent to OpenAI clients.

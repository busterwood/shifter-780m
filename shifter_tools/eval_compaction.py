#!/usr/bin/env python3
"""Evaluation harness for Shifter-780M transparent context compaction.

Supports two modes:
  1. Offline simulation & structural evaluation (default, zero GPU load):
     Compares `none`, `naive_sliding` (un-sticky), and `shifter_mask` (sticky
     sawtooth turn compaction) across realistic coding-agent workloads.
  2. Live OpenAI server replay (`--live-url http://127.0.0.1:8000/v1`):
     Replays a multi-turn coding session with an early user constraint and
     noisy tool outputs, reporting TTFT, throughput, cache hits, sawtooth
     `usage`, and constraint-retention accuracy.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from shifter_serve import compaction


# Piecewise-linear prefill throughput model based on observed Radeon 780M Qwen4 curve:
# ~1000 tok/s at <=4K, degrading linearly to ~625 tok/s at 28K and ~500 tok/s at 48K+.
def estimate_prefill_seconds(start_pos: int, end_pos: int) -> float:
    if end_pos <= start_pos:
        return 0.0
    points = [(0, 1000.0), (4096, 1000.0), (28672, 625.0), (49152, 500.0), (204800, 350.0)]

    def rate_at(pos: float) -> float:
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if pos <= x1:
                t = (pos - x0) / max(1, x1 - x0)
                return y0 + t * (y1 - y0)
        return points[-1][1]

    steps = 16
    dtok = (end_pos - start_pos) / steps
    sec = 0.0
    for s in range(steps):
        mid = start_pos + (s + 0.5) * dtok
        sec += dtok / rate_at(mid)
    return sec


def make_code_blob(tag: str, approx_tokens: int) -> str:
    line = f"// {tag}: int compute_tile_step_{tag}(uint32_t row, uint32_t col) {{ return row * 64 + col; }}\n"
    line_toks = max(1, len(line) // 4)
    reps = max(1, approx_tokens // line_toks)
    return "".join(f"{i:04d}: {line}" for i in range(reps))


def build_coding_trace(kind: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Return (tools, full_messages_trace, early_constraint_marker)."""
    tools = [
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
    ]
    constraint = "CONSTRAINT: Never introduce external dependencies and always exit with status 2 on invalid CLI arguments."
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a systems programming assistant. " + ("System guidance. " * 120)}
    ]

    if kind == "large_file_reads":
        for t in range(18):
            prompt = (
                f"Turn 0: {constraint} Please inspect module_{t}.cpp and fix edge cases."
                if t == 0 else f"Turn {t}: Investigate module_{t}.cpp and verify tests."
            )
            msgs.append({"role": "user", "content": prompt})
            # Two tool cycles per turn
            for c in range(2):
                cid = f"call_{t}_{c}"
                fn = "read_file" if c == 0 else "run_command"
                arg = {"path": f"src/module_{t}.cpp"} if c == 0 else {"command": f"ctest -R mod_{t}"}
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": f"Need to inspect src/module_{t}.cpp step {c}.",
                    "tool_calls": [{"id": cid, "type": "function", "function": {"name": fn, "arguments": json.dumps(arg)}}],
                })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": make_code_blob(f"t{t}_c{c}", 1500 if c == 0 else 450),
                })
            msgs.append({"role": "assistant", "content": f"Updated module_{t}.cpp and verified."})
    elif kind == "many_small_turns":
        for t in range(34):
            prompt = f"Turn 0: {constraint} Start audit." if t == 0 else f"Turn {t}: Check symbol_{t}."
            msgs.append({"role": "user", "content": prompt})
            cid = f"call_sm_{t}"
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": f"rg sym_{t}"})}}],
            })
            msgs.append({"role": "tool", "tool_call_id": cid, "content": make_code_blob(f"sm_{t}", 900)})
            msgs.append({"role": "assistant", "content": f"Checked symbol_{t}."})
    elif kind == "parallel_tools_and_spec":
        spec = "Specification:\n" + make_code_blob("user_spec", 3000)
        msgs.append({"role": "user", "content": f"{constraint}\n\n{spec}"})
        msgs.append({"role": "assistant", "content": "Understood the specification and constraints."})
        for t in range(1, 14):
            msgs.append({"role": "user", "content": f"Implement section {t} of the spec."})
            tcs = []
            resps = []
            for p in range(3):
                cid = f"call_p_{t}_{p}"
                tcs.append({"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/part_{t}_{p}.cpp"})}})
                resps.append({"role": "tool", "tool_call_id": cid, "content": make_code_blob(f"p{t}_{p}", 1100)})
            msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
            msgs.extend(resps)
            msgs.append({"role": "assistant", "content": f"Implemented section {t}."})
    elif kind == "single_giant_active_turn":
        msgs.append({"role": "user", "content": f"{constraint} Refactor all 20 modules in one pass."})
        for c in range(20):
            cid = f"call_giant_{c}"
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/m{c}.cpp"})}}],
            })
            msgs.append({"role": "tool", "tool_call_id": cid, "content": make_code_blob(f"giant_{c}", 1500)})
        msgs.append({"role": "assistant", "content": "Finished all 20 modules."})
    else:
        raise ValueError(f"unknown workload: {kind}")

    return tools, msgs, constraint


def step_slices(msgs: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Extract every API request point (right before each assistant generation)."""
    steps = []
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            steps.append(msgs[:i])
    return steps


def evaluate_strategy(
    strategy: str,
    tools: List[Dict[str, Any]],
    steps: List[List[Dict[str, Any]]],
    constraint: str,
    cfg: compaction.CompactionConfig,
) -> Dict[str, Any]:
    mgr = compaction.CompactionManager(cfg)
    prev_eff_msgs: Optional[List[Dict[str, Any]]] = None
    orig_sizes: List[int] = []
    eff_sizes: List[int] = []
    prefilled_list: List[int] = []
    cached_list: List[int] = []
    rebuilds = 0
    prefill_sec = 0.0
    constraint_kept = True

    for req_msgs in steps:
        _, orig_turns = compaction.segment_turns(req_msgs)
        orig_tok = sum(compaction.estimate_message_tokens(m, compaction.default_text_token_estimator) for m in req_msgs)

        if strategy == "none":
            eff_msgs = req_msgs
            eff_tok = orig_tok
            rebuilt = False
        elif strategy == "naive_sliding":
            # Fresh CompactionManager every step with start=target -> simulates thrashing without hysteresis
            fresh_cfg = compaction.CompactionConfig(
                mode="mask",
                start_tokens=cfg.target_tokens,
                target_tokens=cfg.target_tokens,
                protect_tokens=cfg.protect_tokens,
                min_savings=1,
                min_tool_tokens=cfg.min_tool_tokens,
            )
            res = compaction.CompactionManager(fresh_cfg).apply(req_msgs, tools=tools)
            eff_msgs = res.messages
            eff_tok = res.effective_est_tokens if res.applied else orig_tok
            rebuilt = res.rebuilt
        elif strategy == "shifter_mask":
            res = mgr.apply(req_msgs, tools=tools)
            eff_msgs = res.messages
            eff_tok = res.effective_est_tokens if res.applied else orig_tok
            rebuilt = res.rebuilt
        else:
            raise ValueError(strategy)

        if rebuilt:
            rebuilds += 1

        # Compute simulated KV prefix cache hit against previous step's effective messages
        cached_tok = 0
        if prev_eff_msgs is not None:
            for pm, em in zip(prev_eff_msgs, eff_msgs):
                if pm == em:
                    cached_tok += compaction.estimate_message_tokens(em, compaction.default_text_token_estimator)
                else:
                    break
        cached_tok = min(cached_tok, eff_tok)
        new_tok = max(0, eff_tok - cached_tok)
        prefill_sec += estimate_prefill_seconds(cached_tok, eff_tok)

        user_blob = "\n".join(str(m.get("content") or "") for m in eff_msgs if m.get("role") == "user")
        if constraint not in user_blob:
            constraint_kept = False

        orig_sizes.append(orig_tok)
        eff_sizes.append(eff_tok)
        cached_list.append(cached_tok)
        prefilled_list.append(new_tok)
        prev_eff_msgs = eff_msgs

    total_eff = sum(eff_sizes)
    total_cached = sum(cached_list)
    return {
        "strategy": strategy,
        "steps": len(steps),
        "peak_orig_tokens": max(orig_sizes) if orig_sizes else 0,
        "peak_eff_tokens": max(eff_sizes) if eff_sizes else 0,
        "mean_eff_tokens": int(total_eff / max(1, len(eff_sizes))),
        "compression_ratio": round(sum(orig_sizes) / max(1, total_eff), 2),
        "rebuilds": rebuilds,
        "prefix_reuse_pct": round(100.0 * total_cached / max(1, total_eff), 1),
        "total_prefilled_tokens": sum(prefilled_list),
        "est_total_prefill_s": round(prefill_sec, 2),
        "constraint_retained": constraint_kept,
    }


def run_offline_eval(args: argparse.Namespace) -> None:
    cfg = compaction.CompactionConfig(
        mode="mask",
        start_tokens=args.start_tokens,
        target_tokens=args.target_tokens,
        protect_tokens=args.protect_tokens,
        min_savings=args.min_savings,
    )
    workloads = ["large_file_reads", "many_small_turns", "parallel_tools_and_spec", "single_giant_active_turn"]
    for kind in workloads:
        tools, msgs, constraint = build_coding_trace(kind)
        steps = step_slices(msgs)
        print(f"\n=== Workload: {kind} ({len(steps)} API steps) ===")
        header = (
            f"{'strategy':<15} {'peak_orig':>9} {'peak_eff':>9} {'mean_eff':>9} "
            f"{'ratio':>6} {'rebuilds':>8} {'reuse%':>7} {'prefilled':>10} {'est_pf_s':>9} {'kept':>5}"
        )
        print(header)
        print("-" * len(header))
        for strat in ("none", "naive_sliding", "shifter_mask"):
            row = evaluate_strategy(strat, tools, steps, constraint, cfg)
            print(
                f"{row['strategy']:<15} {row['peak_orig_tokens']:>9,} {row['peak_eff_tokens']:>9,} "
                f"{row['mean_eff_tokens']:>9,} {row['compression_ratio']:>6.2f} {row['rebuilds']:>8d} "
                f"{row['prefix_reuse_pct']:>6.1f}% {row['total_prefilled_tokens']:>10,} "
                f"{row['est_total_prefill_s']:>8.2f}s {str(row['constraint_retained']):>5}"
            )


def _stream_chat_request(url: str, payload: Dict[str, Any]) -> Tuple[float, float, Dict[str, Any], str]:
    """Return (ttft_s, total_s, usage_dict, reply_text) from streaming /v1/chat/completions."""
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    usage: Dict[str, Any] = {}
    chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            pkt = json.loads(data_str)
            if pkt.get("usage"):
                usage = pkt["usage"]
            for ch in pkt.get("choices") or []:
                delta = ch.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if delta.get("content"):
                        chunks.append(delta["content"])
    total = time.perf_counter() - t0
    return (ttft if ttft is not None else total), total, usage, "".join(chunks)


def run_live_eval(args: argparse.Namespace) -> None:
    url = args.live_url.rstrip("/") + "/chat/completions"
    tools, base_msgs, _ = build_coding_trace("large_file_reads")
    marker = f"Turn {args.turns}:"
    cut = len(base_msgs)
    for idx, m in enumerate(base_msgs):
        if m.get("role") == "user" and str(m.get("content", "")).startswith(marker):
            cut = idx
            break
    convo = base_msgs[:cut]
    turns_to_replay: List[Tuple[str, List[Dict[str, Any]]]] = []
    for idx, m in enumerate(convo):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            turns_to_replay.append((f"turn_{len(turns_to_replay)}", convo[:idx]))
    turns_to_replay.append((
        "constraint_probe",
        convo + [{
            "role": "user",
            "content": "Without calling any tools, state the two constraints I gave in Turn 0 in one concise sentence.",
        }],
    ))

    results = []
    for i, (label, req_msgs) in enumerate(turns_to_replay):
        if i > 0 and args.idle_gap > 0.0:
            time.sleep(args.idle_gap)
        ttft_s, total_s, usage, reply = _stream_chat_request(url, {
            "model": args.model,
            "messages": req_msgs,
            "tools": tools,
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        rec = {
            "label": label,
            "ttft_s": round(ttft_s, 3),
            "wall_s": round(total_s, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "compaction": usage.get("shifter_compaction"),
            "reply_preview": reply[:160] if label == "constraint_probe" else "",
        }
        results.append(rec)
        print(json.dumps(rec), flush=True)

    ttfts = sorted(r["ttft_s"] for r in results)
    p95_idx = min(len(ttfts) - 1, int(0.95 * (len(ttfts) - 1)))
    probe_reply = results[-1]["reply_preview"].lower()
    constraint_ok = ("external" in probe_reply) and ("2" in probe_reply or "two" in probe_reply)
    summary = {
        "steps": len(results),
        "total_wall_s": round(sum(r["wall_s"] for r in results), 2),
        "mean_ttft_s": round(sum(ttfts) / max(1, len(ttfts)), 3),
        "p95_ttft_s": ttfts[p95_idx] if ttfts else 0.0,
        "max_ttft_s": ttfts[-1] if ttfts else 0.0,
        "peak_prompt_tokens": max((r["prompt_tokens"] or 0) for r in results),
        "total_cached_tokens": sum((r["cached_tokens"] or 0) for r in results),
        "constraint_ok": constraint_ok,
    }
    print("SUMMARY:", json.dumps(summary), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Shifter-780M turn compaction")
    ap.add_argument("--live-url", default="", help="Optional OpenAI base URL (e.g. http://127.0.0.1:8000/v1)")
    ap.add_argument("--model", default="qwen4-exl3-4.17bpw")
    ap.add_argument("--turns", type=int, default=16, help="Number of turns to replay in live mode")
    ap.add_argument("--idle-gap", type=float, default=0.0, help="Seconds to pause between live turns (simulates tool exec)")
    ap.add_argument("--start-tokens", type=int, default=compaction.DEFAULT_START_TOKENS)
    ap.add_argument("--target-tokens", type=int, default=compaction.DEFAULT_TARGET_TOKENS)
    ap.add_argument("--protect-tokens", type=int, default=compaction.DEFAULT_PROTECT_TOKENS)
    ap.add_argument("--min-savings", type=int, default=compaction.DEFAULT_MIN_SAVINGS)
    args = ap.parse_args()
    if args.live_url:
        run_live_eval(args)
    else:
        run_offline_eval(args)


if __name__ == "__main__":
    main()

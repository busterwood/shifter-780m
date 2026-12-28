"""Deterministic turn-based context compaction for shifter-780m.

Implements Phase 2 (synchronous deterministic observation masking) of the
Shifter-780M transparent background context compaction design:

- Identifies immutable leading system/developer prompt + mid-conversation system
  messages.
- Segments conversations into logical user-initiated turns and atomic
  assistant-tool-call / tool-response cycles without ever splitting a tool-call
  group from its responses.
- Preserves all system prompts, tool definitions, user messages, assistant
  messages/tool calls, recent turns within a configurable protection budget, and
  the active turn.
- Masks historical tool outputs in contiguous oldest completed turns using a
  sticky per-conversation compaction watermark with hysteresis so KV prefix
  caches (`live@N`) stay valid between compaction rebuilds.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


DEFAULT_START_TOKENS = 24576
DEFAULT_TARGET_TOKENS = 16384
DEFAULT_PROTECT_TOKENS = 12288
DEFAULT_MIN_SAVINGS = 2048
DEFAULT_MIN_TOOL_TOKENS = 128
DEFAULT_BG_CHUNK = 512
DEFAULT_MIN_FREE_MIB = 4096


@dataclass
class CompactionConfig:
    """Configuration for server-side deterministic turn compaction."""

    mode: str = "off"  # "off" | "mask" | "bg_mask"
    start_tokens: int = DEFAULT_START_TOKENS
    target_tokens: int = DEFAULT_TARGET_TOKENS
    protect_tokens: int = DEFAULT_PROTECT_TOKENS
    min_savings: int = DEFAULT_MIN_SAVINGS
    min_tool_tokens: int = DEFAULT_MIN_TOOL_TOKENS
    mask_reasoning: bool = False
    report_effective_usage: bool = False
    max_sessions: int = 32
    bg_chunk: int = DEFAULT_BG_CHUNK
    bg_start_tokens: int = 0  # 0 => auto (max(target + 2048, start - 4096))
    min_free_mib: int = DEFAULT_MIN_FREE_MIB

    def enabled(self) -> bool:
        return self.mode != "off"

    def background_enabled(self) -> bool:
        return self.mode == "bg_mask"

    def effective_bg_start_tokens(self) -> int:
        if self.bg_start_tokens > 0:
            return self.bg_start_tokens
        return max(min(self.start_tokens, self.target_tokens + 2048), self.start_tokens - 4096)


@dataclass
class CandidatePlan:
    """Background compaction candidate plan (not yet promoted)."""

    session_key: str
    target_k: int
    target_turn_hashes: Tuple[str, ...]
    compacted_messages: List[Dict[str, Any]]
    original_est_tokens: int
    effective_est_tokens: int
    saved_est_tokens: int


@dataclass
class ToolCallMeta:
    """Metadata extracted from an assistant tool_call for placeholder formatting."""

    call_id: str
    name: str
    target: str = ""


@dataclass
class LogicalTurn:
    """One logical conversation turn starting at a user request (or leading non-user)."""

    index: int
    start_msg_idx: int
    end_msg_idx: int  # exclusive
    has_user_start: bool
    is_completed: bool
    has_incomplete_tools: bool
    turn_hash: str
    est_tokens: int
    # Map of message index -> ToolCallMeta for tool messages eligible for masking.
    maskable_tools: Dict[int, ToolCallMeta] = field(default_factory=dict)
    # Message indices of assistant messages with reasoning_content (optional masking).
    reasoning_msgs: List[int] = field(default_factory=list)


@dataclass
class CompactionResult:
    """Result of evaluating and optionally compacting a chat request."""

    messages: List[Dict[str, Any]]
    applied: bool = False
    rebuilt: bool = False
    mode: str = "off"
    total_turns: int = 0
    completed_turns: int = 0
    compacted_turns: int = 0
    masked_tool_outputs: int = 0
    masked_reasoning_blocks: int = 0
    original_est_tokens: int = 0
    effective_est_tokens: int = 0
    saved_est_tokens: int = 0
    exact_saved_tokens: int = 0
    session_key: str = ""
    compacted_turn_hashes: Tuple[str, ...] = ()

    def to_metadata(self, original_prompt_tokens: int, effective_prompt_tokens: int,
                    cached_tokens: int, newly_prefilled_tokens: int,
                    background_compaction_tokens: int = 0) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "applied": self.applied,
            "rebuilt": self.rebuilt,
            "total_turns": self.total_turns,
            "completed_turns": self.completed_turns,
            "compacted_turns": self.compacted_turns,
            "masked_tool_outputs": self.masked_tool_outputs,
            "masked_reasoning_blocks": self.masked_reasoning_blocks,
            "original_prompt_tokens": original_prompt_tokens,
            "effective_prompt_tokens": effective_prompt_tokens,
            "cached_tokens": cached_tokens,
            "newly_prefilled_tokens": newly_prefilled_tokens,
            "saved_tokens": max(0, original_prompt_tokens - effective_prompt_tokens),
            "background_compaction_tokens": background_compaction_tokens,
        }


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha256_short(data: str, n: int = 24) -> str:
    return hashlib.sha256(data.encode("utf-8", errors="replace")).hexdigest()[:n]


def _content_to_text(content: Any) -> Tuple[str, bool]:
    """Return (concatenated_text, has_non_text_media_parts)."""
    if content is None:
        return "", False
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        parts: List[str] = []
        has_media = False
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ptype = item.get("type")
                if ptype == "text":
                    parts.append(str(item.get("text") or ""))
                elif ptype in ("image", "image_url", "video", "video_url", "audio", "audio_url"):
                    has_media = True
                else:
                    parts.append(_canonical_json(item))
            else:
                parts.append(str(item))
        return "\n".join(parts), has_media
    return _canonical_json(content), False


def _is_tool_response_user_msg(msg: Dict[str, Any]) -> bool:
    """True when a client wraps a tool response inside role=='user' <tool_response> tags."""
    if msg.get("role") != "user":
        return False
    c = msg.get("content")
    if not isinstance(c, str):
        return False
    s = c.strip()
    return s.startswith("<tool_response>") and s.endswith("</tool_response>")


def _is_user_turn_start(msg: Dict[str, Any]) -> bool:
    return msg.get("role") == "user" and not _is_tool_response_user_msg(msg)


def _extract_target_arg(raw_args: Any) -> str:
    """Extract a concise human-readable target from tool call arguments."""
    args: Optional[Dict[str, Any]] = None
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except ValueError:
            pass
    if not args:
        return ""
    preferred_keys = (
        "path", "Path", "file", "file_path", "filepath", "filename",
        "CommandLine", "command", "cmd",
        "query", "Query", "pattern", "Pattern",
        "url", "URL", "Url",
        "DirectoryPath", "SearchPath", "TargetFile", "AbsolutePath",
        "target", "name",
    )
    for k in preferred_keys:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            val = " ".join(v.strip().split())
            if len(val) > 96:
                val = val[:93] + "..."
            return f"{k}={val}"
    for k, v in args.items():
        if isinstance(v, str) and v.strip():
            val = " ".join(v.strip().split())
            if len(val) > 80:
                val = val[:77] + "..."
            return f"{k}={val}"
    return ""


def _extract_tool_calls(msg: Dict[str, Any]) -> List[ToolCallMeta]:
    tcs = msg.get("tool_calls") or []
    out: List[ToolCallMeta] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        cid = str(tc.get("id") or "")
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name") or "")
            args = fn.get("arguments")
        else:
            name = str(tc.get("name") or "")
            args = tc.get("arguments")
        out.append(ToolCallMeta(call_id=cid, name=name or "tool", target=_extract_target_arg(args)))
    return out


def default_text_token_estimator(text: str) -> int:
    """Conservative fallback token count when no tokenizer is supplied."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_message_tokens(msg: Dict[str, Any], text_tok_fn: Callable[[str], int]) -> int:
    """Estimate tokens contributed by a single chat message."""
    overhead = 6
    text, has_media = _content_to_text(msg.get("content"))
    total = overhead + text_tok_fn(text)
    if has_media:
        total += 1024
    for rkey in ("reasoning_content", "reasoning"):
        rv = msg.get(rkey)
        if isinstance(rv, str) and rv:
            total += text_tok_fn(rv) + 2
        elif isinstance(rv, list) and rv:
            rtext, _ = _content_to_text(rv)
            total += text_tok_fn(rtext) + 2
    if msg.get("tool_calls"):
        total += text_tok_fn(_canonical_json(msg["tool_calls"])) + 4
    return total


_EXIT_CODE_RE = re.compile(r"command exited with code\s+(-?\d+)", re.I)
_TEST_SUMMARY_RE = re.compile(
    r"(?:\b\d+\s+(?:tests?\s+)?(?:passed|failed|skipped|errors?|xfailed|xpassed)\b"
    r"|\bRan\s+\d+\s+tests?\b"
    r"|^\s*(?:OK|FAILED|SUMMARY:)\b)",
    re.I,
)
_DIAG_ERROR_RE = re.compile(
    r"(?:^(?:error|fatal|panic|traceback|exception)\b[:\s]"
    r"|:\d+:\d+:\s*(?:fatal\s+)?error:"
    r"|\bassertion(?:error| failed)\b"
    r"|^\s*FAIL(?:\s+|:|\b))",
    re.I,
)
_BENCH_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:tok/s|tokens/s|ms|GiB|MiB|GB/s)\b")


def _looks_like_error(text: str) -> bool:
    head = text.lstrip()[:300].lower()
    m = _EXIT_CODE_RE.search(head)
    if m and m.group(1) != "0":
        return True
    return (
        head.startswith("error:")
        or head.startswith("traceback")
        or head.startswith("fatal:")
        or "\nfailed" in text[-600:].lower()
    )


def extract_tool_evidence(tool_name: str, orig_text: str, max_lines: int = 5, max_chars: int = 440) -> List[str]:
    """Deterministically extract material evidence (exit codes, test counts, errors, metrics).

    Skips pure source-code file reads (`read_file` / `view_file`) unless an explicit
    command/tool failure banner is present, so source comments are not misclassified
    as diagnostic evidence.
    """
    if not orig_text:
        return []
    tlow = tool_name.lower()
    is_file_read = any(k in tlow for k in ("read_file", "view_file", "cat", "open_file"))
    lines = orig_text.splitlines()
    picked: List[str] = []
    seen = set()

    def add_line(raw: str) -> bool:
        clean = " ".join(raw.strip().split())
        if not clean or clean in seen:
            return False
        if len(clean) > 140:
            clean = clean[:137] + "..."
        if sum(len(x) + 3 for x in picked) + len(clean) > max_chars:
            return False
        seen.add(clean)
        picked.append(clean)
        return len(picked) >= max_lines

    # Pass 1: exit codes and test/benchmark summaries (high signal, compact)
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if _EXIT_CODE_RE.search(s):
            if add_line(s):
                return picked
        elif not is_file_read and _TEST_SUMMARY_RE.search(s):
            if add_line(s):
                return picked

    # Pass 2: explicit error / failure / metric lines (from tail first for command logs, head for tracebacks)
    if not is_file_read:
        for ln in lines:
            s = ln.strip()
            if s and _DIAG_ERROR_RE.search(s):
                if add_line(s):
                    return picked
        for ln in reversed(lines[-40:]):
            s = ln.strip()
            if s and _BENCH_METRIC_RE.search(s):
                if add_line(s):
                    return picked
    elif _looks_like_error(orig_text):
        for ln in lines[:10]:
            if add_line(ln):
                return picked

    return picked


def format_masked_tool_output(meta: ToolCallMeta, orig_text: str, orig_tokens: int) -> str:
    """Construct the deterministic placeholder for a masked historical tool output."""
    lines = orig_text.count("\n") + (1 if orig_text else 0)
    parts = [
        "[Historical tool output omitted.",
        f" Tool: {meta.name}",
    ]
    if meta.target:
        parts.append(f" Target: {meta.target}")
    if _looks_like_error(orig_text):
        parts.append(" Status: error")
    parts.append(f" Original size: {orig_tokens:,} tokens ({lines:,} lines)")
    evidence = extract_tool_evidence(meta.name, orig_text)
    if evidence:
        parts.append(" Key evidence:")
        for ev in evidence:
            parts.append(f"  {ev}")
    parts[-1] = parts[-1] + "]"
    return "\n".join(parts)


def segment_turns(
    messages: Sequence[Dict[str, Any]],
    text_tok_fn: Callable[[str], int] = default_text_token_estimator,
) -> Tuple[int, List[LogicalTurn]]:
    """Split `messages` into leading system prefix end index and `LogicalTurn` list.

    The leading contiguous `system` / `developer` messages are never part of any
    compactable turn (`prefix_end`). Any remaining messages are partitioned into
    logical turns starting at user-initiated messages.
    """
    n = len(messages)
    prefix_end = 0
    while prefix_end < n and messages[prefix_end].get("role") in ("system", "developer"):
        prefix_end += 1

    if prefix_end >= n:
        return prefix_end, []

    starts: List[int] = []
    for idx in range(prefix_end, n):
        if _is_user_turn_start(messages[idx]):
            starts.append(idx)
    if not starts or starts[0] > prefix_end:
        starts.insert(0, prefix_end)

    turns: List[LogicalTurn] = []
    prev_hash = _sha256_short(_canonical_json(list(messages[:prefix_end])))

    for t_idx, s_idx in enumerate(starts):
        e_idx = starts[t_idx + 1] if t_idx + 1 < len(starts) else n
        is_last = (t_idx == len(starts) - 1)
        has_user_start = _is_user_turn_start(messages[s_idx])

        # Validate tool-call groups inside this turn so we never split or mask
        # an incomplete group.
        maskable_tools: Dict[int, ToolCallMeta] = {}
        reasoning_msgs: List[int] = []
        has_incomplete_tools = False
        est_tokens = 0
        i = s_idx
        while i < e_idx:
            msg = messages[i]
            est_tokens += estimate_message_tokens(msg, text_tok_fn)
            role = msg.get("role")
            if role == "assistant":
                if msg.get("reasoning_content") or msg.get("reasoning"):
                    reasoning_msgs.append(i)
                tcs = _extract_tool_calls(msg)
                if tcs:
                    # Gather contiguous tool responses immediately following.
                    j = i + 1
                    tool_indices: List[int] = []
                    while j < e_idx and messages[j].get("role") == "tool":
                        est_tokens += estimate_message_tokens(messages[j], text_tok_fn)
                        tool_indices.append(j)
                        j += 1
                    by_id = {tc.call_id: tc for tc in tcs if tc.call_id}
                    matched_ids = set()
                    group_valid = len(tool_indices) > 0
                    matched_pairs: List[Tuple[int, ToolCallMeta]] = []
                    for pos_k, tidx in enumerate(tool_indices):
                        tmsg = messages[tidx]
                        _, has_media = _content_to_text(tmsg.get("content"))
                        if has_media:
                            continue  # keep multimodal tool responses intact in Phase 2
                        cid = str(tmsg.get("tool_call_id") or "")
                        if cid and cid in by_id and cid not in matched_ids:
                            matched_ids.add(cid)
                            matched_pairs.append((tidx, by_id[cid]))
                        elif not cid and pos_k < len(tcs):
                            matched_pairs.append((tidx, tcs[pos_k]))
                        else:
                            group_valid = False
                    if by_id and len(matched_ids) != len(by_id):
                        group_valid = False
                    if not group_valid:
                        has_incomplete_tools = True
                    else:
                        for tidx, meta in matched_pairs:
                            maskable_tools[tidx] = meta
                    i = j
                    continue
            i += 1

        # A turn is completed only if a subsequent user turn follows it, AND
        # (conservatively) it isn't the final turn of the current API request.
        is_completed = not is_last

        turn_payload = _canonical_json(list(messages[s_idx:e_idx]))
        turn_hash = _sha256_short(f"{prev_hash}:{turn_payload}")
        prev_hash = turn_hash

        turns.append(
            LogicalTurn(
                index=t_idx,
                start_msg_idx=s_idx,
                end_msg_idx=e_idx,
                has_user_start=has_user_start,
                is_completed=is_completed,
                has_incomplete_tools=has_incomplete_tools,
                turn_hash=turn_hash,
                est_tokens=est_tokens,
                maskable_tools=maskable_tools,
                reasoning_msgs=reasoning_msgs,
            )
        )

    return prefix_end, turns


@dataclass
class _SessionState:
    compacted_turn_hashes: Tuple[str, ...] = ()


class CompactionManager:
    """Maintains sticky turn-level compaction mappings across requests."""

    def __init__(self, config: Optional[CompactionConfig] = None,
                 text_tok_fn: Optional[Callable[[str], int]] = None):
        self.config = config or CompactionConfig()
        self.text_tok_fn = text_tok_fn or default_text_token_estimator
        self._sessions: "OrderedDict[str, _SessionState]" = OrderedDict()

    def _session_key(self, sys_msgs: Sequence[Dict[str, Any]], tools: Any,
                     turns: Sequence[LogicalTurn]) -> str:
        sys_h = _sha256_short(_canonical_json({"sys": list(sys_msgs), "tools": tools or []}), 16)
        t0_h = turns[0].turn_hash[:16] if turns else "empty"
        return f"{sys_h}:{t0_h}"

    def session_key_for(self, messages: List[Dict[str, Any]], tools: Any = None) -> Optional[str]:
        """Session key for `messages`, computed without the real token counts.

        Turn hashes are estimator-independent (pure content hashes), so this
        matches the key `apply()` / `plan_candidate()` would derive."""
        prefix_end, turns = segment_turns(messages, default_text_token_estimator)
        if not turns:
            return None
        return self._session_key(messages[:prefix_end], tools, turns)

    def _get_session(self, key: str) -> _SessionState:
        st = self._sessions.get(key)
        if st is not None:
            self._sessions.move_to_end(key)
            return st
        st = _SessionState()
        self._sessions[key] = st
        while len(self._sessions) > self.config.max_sessions:
            self._sessions.popitem(last=False)
        return st

    def _mask_turn_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        turn: LogicalTurn,
        cfg: CompactionConfig,
    ) -> Tuple[List[Dict[str, Any]], int, int, int]:
        """Return (new_msgs_for_turn, saved_tokens, masked_tool_count, masked_reasoning_count)."""
        out: List[Dict[str, Any]] = []
        saved = 0
        masked_tools = 0
        masked_reason = 0
        reason_set = set(turn.reasoning_msgs) if cfg.mask_reasoning else set()

        for idx in range(turn.start_msg_idx, turn.end_msg_idx):
            msg = messages[idx]
            role = msg.get("role")
            if role in ("system", "developer", "user"):
                out.append(msg)
                continue

            new_msg = None
            if idx in turn.maskable_tools:
                meta = turn.maskable_tools[idx]
                orig_text, has_media = _content_to_text(msg.get("content"))
                if not has_media and orig_text:
                    orig_toks = self.text_tok_fn(orig_text)
                    if orig_toks >= cfg.min_tool_tokens:
                        placeholder = format_masked_tool_output(meta, orig_text, orig_toks)
                        new_toks = self.text_tok_fn(placeholder)
                        delta = orig_toks - new_toks
                        if delta > 0:
                            new_msg = copy.copy(msg)
                            new_msg["content"] = placeholder
                            saved += delta
                            masked_tools += 1

            if idx in reason_set:
                rkey = "reasoning_content" if "reasoning_content" in msg else (
                    "reasoning" if "reasoning" in msg else None
                )
                if rkey and isinstance(msg.get(rkey), str) and msg[rkey]:
                    r_orig = self.text_tok_fn(msg[rkey])
                    if r_orig >= 64:
                        new_msg = copy.copy(new_msg or msg)
                        new_msg[rkey] = ""
                        saved += r_orig
                        masked_reason += 1

            out.append(new_msg if new_msg is not None else msg)

        return out, saved, masked_tools, masked_reason

    def apply(
        self,
        messages: List[Dict[str, Any]],
        tools: Any = None,
        config_override: Optional[CompactionConfig] = None,
    ) -> CompactionResult:
        """Apply deterministic turn-level compaction if enabled and warranted."""
        cfg = config_override or self.config
        if not cfg.enabled() or not messages:
            return CompactionResult(messages=messages, mode=cfg.mode)

        if cfg.mode not in ("mask", "bg_mask"):
            raise ValueError(f"unsupported compaction mode: {cfg.mode!r}")

        prefix_end, turns = segment_turns(messages, self.text_tok_fn)
        sys_msgs = messages[:prefix_end]
        sys_tokens = sum(estimate_message_tokens(m, self.text_tok_fn) for m in sys_msgs)
        if tools:
            sys_tokens += self.text_tok_fn(_canonical_json(tools))

        orig_tokens = sys_tokens + sum(t.est_tokens for t in turns)
        completed_turns = sum(1 for t in turns if t.is_completed)

        if completed_turns == 0:
            return CompactionResult(
                messages=messages,
                mode=cfg.mode,
                total_turns=len(turns),
                completed_turns=0,
                original_est_tokens=orig_tokens,
                effective_est_tokens=orig_tokens,
            )

        sess_key = self._session_key(sys_msgs, tools, turns)
        sess = self._get_session(sess_key)

        # Longest prefix of previously compacted turns whose hashes still match.
        sticky_k = 0
        for h_prev, t in zip(sess.compacted_turn_hashes, turns):
            if not t.is_completed or t.turn_hash != h_prev:
                break
            sticky_k += 1

        # Evaluate currently masked turns [0 .. sticky_k).
        per_turn_masked: Dict[int, Tuple[List[Dict[str, Any]], int, int, int]] = {}
        sticky_saved = 0
        for idx in range(sticky_k):
            masked_slice, s_toks, m_tools, m_reason = self._mask_turn_messages(messages, turns[idx], cfg)
            per_turn_masked[idx] = (masked_slice, s_toks, m_tools, m_reason)
            sticky_saved += s_toks

        cur_effective = orig_tokens - sticky_saved

        # Determine protected tail boundary (keep at least `protect_tokens` at end,
        # always protecting at least the final active turn).
        protect_start = len(turns) - 1
        acc_tail = turns[-1].est_tokens
        for idx in range(len(turns) - 2, -1, -1):
            if acc_tail >= cfg.protect_tokens:
                break
            acc_tail += turns[idx].est_tokens
            protect_start = idx

        # Only consider advancing compaction beyond `sticky_k` when effective
        # context reaches `start_tokens` (hysteresis prevents thrashing KV prefix).
        new_k = sticky_k
        rebuilt = False
        if cur_effective >= cfg.start_tokens and protect_start > sticky_k:
            cand_k = sticky_k
            cand_saved = sticky_saved
            cand_extra_saved = 0
            cand_masks = dict(per_turn_masked)
            for idx in range(sticky_k, protect_start):
                t = turns[idx]
                if not t.is_completed:
                    break
                masked_slice, s_toks, m_tools, m_reason = self._mask_turn_messages(messages, t, cfg)
                cand_masks[idx] = (masked_slice, s_toks, m_tools, m_reason)
                cand_k = idx + 1
                cand_saved += s_toks
                cand_extra_saved += s_toks
                if orig_tokens - cand_saved <= cfg.target_tokens:
                    break

            if cand_k > sticky_k and cand_extra_saved >= cfg.min_savings:
                new_k = cand_k
                per_turn_masked = cand_masks
                rebuilt = True

        # Persist sticky watermark (including truncation if history branched/edited).
        new_hashes = tuple(turns[i].turn_hash for i in range(new_k))
        if new_hashes != sess.compacted_turn_hashes:
            sess.compacted_turn_hashes = new_hashes

        if new_k == 0:
            return CompactionResult(
                messages=messages,
                applied=False,
                rebuilt=False,
                mode=cfg.mode,
                total_turns=len(turns),
                completed_turns=completed_turns,
                compacted_turns=0,
                original_est_tokens=orig_tokens,
                effective_est_tokens=orig_tokens,
                session_key=sess_key,
            )

        out_msgs: List[Dict[str, Any]] = list(sys_msgs)
        total_saved = 0
        total_masked_tools = 0
        total_masked_reason = 0
        for idx, t in enumerate(turns):
            if idx < new_k and idx in per_turn_masked:
                masked_slice, s_toks, m_tools, m_reason = per_turn_masked[idx]
                out_msgs.extend(masked_slice)
                total_saved += s_toks
                total_masked_tools += m_tools
                total_masked_reason += m_reason
            else:
                out_msgs.extend(messages[t.start_msg_idx:t.end_msg_idx])

        effective_tokens = max(0, orig_tokens - total_saved)
        return CompactionResult(
            messages=out_msgs,
            applied=(total_masked_tools > 0 or total_masked_reason > 0),
            rebuilt=rebuilt,
            mode=cfg.mode,
            total_turns=len(turns),
            completed_turns=completed_turns,
            compacted_turns=new_k,
            masked_tool_outputs=total_masked_tools,
            masked_reasoning_blocks=total_masked_reason,
            original_est_tokens=orig_tokens,
            effective_est_tokens=effective_tokens,
            saved_est_tokens=total_saved,
            session_key=sess_key,
            compacted_turn_hashes=new_hashes,
        )

    def plan_candidate(
        self,
        messages: List[Dict[str, Any]],
        tools: Any = None,
        allow_last_turn: bool = False,
    ) -> Optional[CandidatePlan]:
        """Plan a background compaction candidate without mutating sticky state."""
        cfg = self.config
        if not cfg.enabled() or not messages:
            return None

        prefix_end, turns = segment_turns(messages, self.text_tok_fn)
        if allow_last_turn and turns and not turns[-1].is_completed:
            last_msg = messages[turns[-1].end_msg_idx - 1]
            if last_msg.get("role") == "assistant" and not last_msg.get("tool_calls"):
                turns[-1].is_completed = True

        completed_turns = sum(1 for t in turns if t.is_completed)
        if completed_turns == 0:
            return None

        sys_msgs = messages[:prefix_end]
        sys_tokens = sum(estimate_message_tokens(m, self.text_tok_fn) for m in sys_msgs)
        if tools:
            sys_tokens += self.text_tok_fn(_canonical_json(tools))
        orig_tokens = sys_tokens + sum(t.est_tokens for t in turns)

        sess_key = self._session_key(sys_msgs, tools, turns)
        sess = self._sessions.get(sess_key)
        prev_hashes = sess.compacted_turn_hashes if sess is not None else ()

        sticky_k = 0
        for h_prev, t in zip(prev_hashes, turns):
            if not t.is_completed or t.turn_hash != h_prev:
                break
            sticky_k += 1

        per_turn_masked: Dict[int, Tuple[List[Dict[str, Any]], int, int, int]] = {}
        sticky_saved = 0
        for idx in range(sticky_k):
            masked_slice, s_toks, m_tools, m_reason = self._mask_turn_messages(messages, turns[idx], cfg)
            per_turn_masked[idx] = (masked_slice, s_toks, m_tools, m_reason)
            sticky_saved += s_toks

        cur_effective = orig_tokens - sticky_saved
        if cur_effective < cfg.effective_bg_start_tokens():
            return None

        protect_start = len(turns) - 1
        acc_tail = turns[-1].est_tokens
        for idx in range(len(turns) - 2, -1, -1):
            if acc_tail >= cfg.protect_tokens:
                break
            acc_tail += turns[idx].est_tokens
            protect_start = idx
        if protect_start <= sticky_k:
            return None

        cand_k = sticky_k
        cand_saved = sticky_saved
        cand_extra_saved = 0
        cand_masks = dict(per_turn_masked)
        for idx in range(sticky_k, protect_start):
            t = turns[idx]
            if not t.is_completed:
                break
            masked_slice, s_toks, m_tools, m_reason = self._mask_turn_messages(messages, t, cfg)
            cand_masks[idx] = (masked_slice, s_toks, m_tools, m_reason)
            cand_k = idx + 1
            cand_saved += s_toks
            cand_extra_saved += s_toks
            if orig_tokens - cand_saved <= cfg.target_tokens:
                break

        if cand_k <= sticky_k or cand_extra_saved < cfg.min_savings:
            return None

        out_msgs: List[Dict[str, Any]] = list(sys_msgs)
        total_saved = 0
        for idx, t in enumerate(turns):
            if idx < cand_k and idx in cand_masks:
                masked_slice, s_toks, _, _ = cand_masks[idx]
                out_msgs.extend(masked_slice)
                total_saved += s_toks
            else:
                out_msgs.extend(messages[t.start_msg_idx:t.end_msg_idx])

        return CandidatePlan(
            session_key=sess_key,
            target_k=cand_k,
            target_turn_hashes=tuple(turns[i].turn_hash for i in range(cand_k)),
            compacted_messages=out_msgs,
            original_est_tokens=orig_tokens,
            effective_est_tokens=max(0, orig_tokens - total_saved),
            saved_est_tokens=total_saved,
        )

    def render_for_candidate(
        self,
        messages: List[Dict[str, Any]],
        target_turn_hashes: Tuple[str, ...],
        tools: Any = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Build effective messages for an in-flight candidate if its source turns still match."""
        prefix_end, turns = segment_turns(messages, self.text_tok_fn)
        k = len(target_turn_hashes)
        if len(turns) < k:
            return None
        for idx in range(k):
            if turns[idx].turn_hash != target_turn_hashes[idx]:
                return None

        out_msgs: List[Dict[str, Any]] = list(messages[:prefix_end])
        for idx, t in enumerate(turns):
            if idx < k:
                masked_slice, _, _, _ = self._mask_turn_messages(messages, t, self.config)
                out_msgs.extend(masked_slice)
            else:
                out_msgs.extend(messages[t.start_msg_idx:t.end_msg_idx])
        return out_msgs

    def promote_candidate(self, session_key: str, target_turn_hashes: Tuple[str, ...]) -> None:
        """Atomically install the background candidate's compacted turn watermark."""
        sess = self._get_session(session_key)
        sess.compacted_turn_hashes = target_turn_hashes

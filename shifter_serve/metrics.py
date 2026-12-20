"""One worker per model. Never log prompts or generated text."""
from collections import Counter
import sys
import threading

_lock = threading.Lock()
_totals = Counter(requests=0, errors=0, disconnects=0)
_last = {"in_flight": 0}


def in_flight(delta):
    with _lock:
        _last["in_flight"] += delta


def failed(disconnected=False):
    with _lock:
        _totals["disconnects" if disconnected else "errors"] += 1


def record(stats):
    t = {"cache_n": stats.get("cached_tokens", 0)}
    for phase, count, seconds in (
        ("prompt", stats.get("prefilled", 0), stats.get("prefill_s", 0)),
        ("predicted", stats["completion_tokens"], stats.get("decode_s", 0)),
    ):
        # Match llama.cpp server_slot_stats::n_gen_steps(). The first
        # token comes from prefill logits, but still counts toward usage.
        steps = max(0, count - 1) if phase == "predicted" else count
        seconds = seconds or 0.0
        t[phase + "_n"] = count
        t[phase + "_ms"] = seconds * 1000
        t[phase + "_per_token_ms"] = seconds * 1000 / steps if steps else 0
        t[phase + "_per_second"] = steps / seconds if seconds > 0 else 0
    # A hybrid worker reports its own measured rates.
    for key in ("predicted_per_second","predicted_per_token_ms","prompt_per_second","prompt_per_token_ms"):
        if key in stats.get("worker_rates", {}):
            t[key] = stats["worker_rates"][key]
    drafted = stats.get("draft_n", stats.get("spec_drafted", 0))
    if drafted:
        accepted = stats.get("draft_n_accepted", stats.get("spec_accepted", 0))
        t.update(draft_n=drafted, draft_n_accepted=accepted)
        if stats.get("draft_rounds", 0) > 0:
            t["draft_rounds"] = stats["draft_rounds"]
    if "mtp_verify_ms" in stats:
        # Wall times cover whole tiles. Unverified suffixes contribute to
        # draft_n but never count as observed mismatches in mtp_tested_n.
        for key in ("mtp_seed_ms","mtp_draft_ms","mtp_verify_ms","mtp_commit_ms",
                    "mtp_tested_n","mtp_skipped_n","mtp_copied_n","mtp_rebases",
                    "mtp_attempts_n","mtp_pruned_n",
                    *(f"mtp_batch_{k}_n" for k in range(2,9))):
            if key in stats:
                t[key] = stats[key]
        # One verifier tile is one speculative round. A skipped proposal
        # takes a normal target step and contributes no draft tokens.
        rounds = sum(t.get(f"mtp_batch_{k}_n", 0) for k in range(2, 9))
        if rounds:
            t["draft_rounds"] = rounds
        print("MTP: seed %.1f ms, draft %.1f ms, verify %.1f ms, commit %.1f ms, "
              "tested %d, accepted %d, proposed %d" %
              (t["mtp_seed_ms"],t["mtp_draft_ms"],t["mtp_verify_ms"],t["mtp_commit_ms"],
               t["mtp_tested_n"],t.get("draft_n_accepted",0),drafted), file=sys.stderr)
    with _lock:
        _totals["requests"] += 1
        for key, value in t.items():
            if "_per_" not in key:
                _totals[key] += value
        _last.update(prompt_per_second=t["prompt_per_second"],
                     predicted_per_second=t["predicted_per_second"])
    print("prompt eval time = %(prompt_ms).2f ms / %(prompt_n)d tokens "
          "(%(prompt_per_second).2f tokens per second), cached = %(cache_n)d\n"
          "       eval time = %(predicted_ms).2f ms / %(predicted_n)d tokens "
          "(%(predicted_per_second).2f tokens per second)" % t, file=sys.stderr, flush=True)
    return t


def exposition():
    with _lock:
        return ("".join(f"# TYPE shifter_{k}_total counter\nshifter_{k}_total {v}\n"
                        for k, v in _totals.items()) +
                "".join(f"# TYPE shifter_{k} gauge\nshifter_{k} {v}\n"
                        for k, v in _last.items())).encode()

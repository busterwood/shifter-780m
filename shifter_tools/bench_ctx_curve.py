#!/usr/bin/env python3
"""Phase 1B benchmark: measure Qwen4 prefill, incremental prefill, decode, and snapshot curves."""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def call(proc, req):
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine exited")
        msg = json.loads(line)
        if msg.get("progress"):
            continue
        if "error" in msg:
            raise RuntimeError(msg["error"])
        return msg


def measure_decode(proc, n_toks=32, spec=True):
    call(proc, {"op": "begin", "temperature": 0.0})
    t0 = time.perf_counter()
    done = 0
    if spec:
        while done < n_toks:
            r = call(proc, {"op": "next_spec", "max": n_toks - done})
            done += len(r["toks"])
    else:
        for _ in range(n_toks):
            call(proc, {"op": "next"})
            done += 1
    dt = time.perf_counter() - t0
    return done / dt, dt


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "qwen4-exl3-4.17bpw")
    engine = os.path.join(ROOT, "build", "engine")
    cmd = [engine, "--model", model, "--serve", "--capacity", "204800", "--spec-k", "3", "--mtp-vocab", "65536"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        hello = json.loads(proc.stdout.readline())
        print("Engine ready:", hello, f"RSS={read_rss_mib(proc.pid):.1f} MiB")

        # Synthetic repeating non-trivial token pattern (avoid degenerate all-zero)
        base_pattern = [760, 6511, 314, 9338, 369, 279, 264, 11, 323, 198, 220, 1495, 2900, 13, 358, 1079]
        def make_ids(n, offset=0):
            return [base_pattern[(offset + i) % len(base_pattern)] for i in range(n)]

        # Warmup
        call(proc, {"op": "feed", "ids": make_ids(256)})
        call(proc, {"op": "reset"})

        print("\n--- Full Prefill + Decode Curve (Cold Reset Each Point) ---")
        print(f"{'ctx':>7} {'prefill_s':>10} {'pf_tok_s':>9} {'dec1_tok_s':>11} {'mtp_tok_s':>10} {'rss_mib':>9}")
        for ctx in (4096, 8192, 16384, 24576, 32768):
            call(proc, {"op": "reset"})
            t0 = time.perf_counter()
            call(proc, {"op": "feed", "ids": make_ids(ctx)})
            pf_s = time.perf_counter() - t0
            pf_tok_s = ctx / pf_s
            dec1, _ = measure_decode(proc, n_toks=24, spec=False)
            mtp, _ = measure_decode(proc, n_toks=24, spec=True)
            rss = read_rss_mib(proc.pid)
            print(f"{ctx:>7} {pf_s:>9.3f}s {pf_tok_s:>9.1f} {dec1:>11.2f} {mtp:>10.2f} {rss:>9.1f}")

        print("\n--- Incremental 2048-token Prefill + Snapshot Latency ---")
        call(proc, {"op": "reset"})
        print(f"{'pos_before':>10} {'inc_2k_s':>9} {'inc_tok_s':>10} {'snap_kv_ms':>11} {'restore_ms':>11}")
        pos = 0
        for target in (4096, 8192, 16384, 24576, 32768):
            gap = target - 2048 - pos
            if gap > 0:
                call(proc, {"op": "feed", "ids": make_ids(gap, pos)})
                pos += gap
            t0 = time.perf_counter()
            call(proc, {"op": "feed", "ids": make_ids(2048, pos)})
            inc_s = time.perf_counter() - t0
            pos += 2048
            ts0 = time.perf_counter()
            call(proc, {"op": "snapshot", "slot": 0, "kv": True})
            snap_ms = (time.perf_counter() - ts0) * 1000.0
            tr0 = time.perf_counter()
            call(proc, {"op": "restore", "slot": 0})
            rest_ms = (time.perf_counter() - tr0) * 1000.0
            print(f"{target-2048:>10} {inc_s:>8.3f}s {2048/inc_s:>10.1f} {snap_ms:>10.2f}ms {rest_ms:>10.2f}ms")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()

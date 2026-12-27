"""Replay deterministic token sequences, including a forced cold reference."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shifter_serve.engine import Engine, _mem_available_mib
from shifter_serve.ram import RamCheckpoints


def replay(engine, length, repeats, decode, aligned=False):
    a = [100 + i % 997 for i in range(length)]
    b = [2000 + i % 991 for i in range(512)]
    sampling = {"temperature": 0.0, "seed": 42}
    rows = []
    for iteration in range(repeats):
        # Feed the exact same prefix and suffix boundaries for the cold
        # reference. A different GEMM batch shape can change greedy output.
        suffix = [120, 121, 122, 123, 124]
        engine.call(op="reset")
        engine.call(op="feed", ids=a)
        engine.call(op="feed", ids=suffix)
        engine.tokens = a + suffix
        expected = list(engine.generate(decode, sampling))
        engine.call(op="reset")
        for ids in (a, suffix, [125]):
            engine.call(op="feed", ids=ids)
        engine.tokens = a + suffix + [125]
        expected_edit = list(engine.generate(decode, sampling))
        engine.call(op="reset")
        engine.tokens = []
        engine.active.clear()
        engine.prompt_snapshot = None
        if engine.ram:
            engine.ram.full = None
            engine.call(op="ram_drop")
        for label, prompt in (("cold", a), ("interrupt", b), ("resume", a + suffix),
                              ("edit", a + suffix + [125]), ("retry", a + suffix + [125])):
            start = time.perf_counter()
            split = length if aligned and label == "resume" else None
            fed = engine.prepare(prompt, query_split=split)
            # Keep A at the prompt boundary so resume can use its entire prefix.
            tokens = []
            first = None
            if label != "cold":
                for token in engine.generate(decode, sampling):
                    if first is None:
                        first = time.perf_counter() - start
                    tokens.append(token)
            row = dict(iteration=iteration, case=label, fed=fed, cache=engine.last_cache,
                       elapsed=time.perf_counter() - start, ttft=first,
                       available_mib=_mem_available_mib(), tokens=tokens)
            print(json.dumps(row), flush=True)
            rows.append(row)
            if label == "resume" and engine.ram:
                if fed != len(suffix) or not engine.last_cache.startswith("ram-full@"):
                    raise RuntimeError("full checkpoint was not restored")
                if tokens != expected:
                    raise RuntimeError(f"greedy tokens differ from cold reference: {expected}")
            if label == "edit" and engine.ram:
                if fed != 1:
                    raise RuntimeError("edited reply did not reuse the prompt")
                if tokens != expected_edit:
                    raise RuntimeError(f"edited reply differs from cold reference: {expected_edit}")
            if label == "retry" and engine.ram:
                if fed != 0 or not engine.last_cache.startswith("ram-state@"):
                    raise RuntimeError("exact retry did not reuse the prompt logits")
                if tokens != expected_edit:
                    raise RuntimeError("exact retry differs from the aligned cold reference")
    for label in ("cold", "interrupt", "resume", "edit", "retry"):
        cases = [r for r in rows if r["case"] == label]
        times = sorted(r["elapsed"] for r in cases)
        first = [r["ttft"] for r in cases if r["ttft"] is not None]
        print(json.dumps(dict(case=label, median=statistics.median(times),
                              p95=times[math.ceil(0.95 * len(times)) - 1],
                              median_ttft=statistics.median(first) if first else None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engram", default="")
    parser.add_argument("--engine", default="build/engine")
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--length", type=int, default=4097)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ram", action="store_true")
    parser.add_argument("--aligned", action="store_true",
                        help="Split the baseline resume at the same prefix boundary as RAM restore")
    parser.add_argument("--budget-mib", type=int, default=1024)
    args = parser.parse_args()
    if (args.length < 512 or args.length + args.decode + 6 >= args.capacity
            or min(args.repeats, args.decode, args.chunk, args.budget_mib) < 1):
        parser.error("check length, capacity, decode, repeats, chunk and budget")

    class BenchEngine(Engine):
        def _spawn(self):
            if "--chunk" not in self.cmd:
                self.cmd.extend(["--chunk", str(args.chunk)])
            super()._spawn()

    ram = RamCheckpoints(args.budget_mib, 2048, 512) if args.ram else None
    engine = BenchEngine(args.model, args.capacity, args.engine, engram=args.engram, ram=ram)
    try:
        replay(engine, args.length, args.repeats, args.decode, args.aligned)
    finally:
        engine._retire_worker()


if __name__ == "__main__":
    main()

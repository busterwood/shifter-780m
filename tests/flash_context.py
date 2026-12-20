#!/usr/bin/env python3
"""Replay flash_context.cpp's contiguous sequence and compare checkpoint logits.

Run from the reference directory with INDEX and BUILD as arguments. The
time for each pp line includes earlier prefill segments but excludes all tg
steps. Use the same graph environment as the server. No MTP model is loaded.
"""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_next import FlashNext, Weights


LIMIT, CHUNK, STEPS, REPS = 262144, 4096, 32, 3


def logsoftmax(logits):
    x = logits.astype(np.float64) - logits.max()
    return x - np.log(np.exp(x).sum())


def compare(pos, index, logits):
    # A previous llama.cpp run may have stopped mid-row. Read complete
    # checkpoints by absolute index, without requiring the final reference.
    path = Path("reference.bin")
    offset = index * logits.nbytes
    if not path.exists() or path.stat().st_size < offset + logits.nbytes:
        print("check", pos, "reference unavailable", flush=True)
        return
    ref = np.fromfile(path, dtype="<f4", count=len(logits), offset=offset)
    if ref.size != logits.size or not np.isfinite(ref).all():
        print("check", pos, "reference invalid", flush=True)
        return
    a, b = logsoftmax(ref), logsoftmax(logits)
    kl = np.sum(np.exp(a) * (a-b))
    top = int(ref.argmax())
    overlap = len(set(np.argsort(-ref, kind="stable")[:5]) &
                  set(np.argsort(-logits, kind="stable")[:5]))
    print("check", pos, "kl", float(kl), "top1", int(top == logits.argmax()),
          "top5", overlap, "ref", top, flush=True)


def run(model, ids, output):
    vocab = model.w.desc["output.weight"]["shape"][1]
    pos = pp = index = 0
    elapsed = 0.0

    def capture(label, logits, *rates):
        nonlocal index
        row = np.asarray(logits, dtype="<f4")
        if row.shape != (vocab,) or not np.isfinite(row).all():
            raise ValueError(f"Invalid Shifter logits at position {pos}")
        row.tofile(output)
        output.flush()
        print(label, pos, *rates, "top", int(row.argmax()), flush=True)
        compare(pos, index, row)
        index += 1

    for end in (32768, 65536, 131072, LIMIT):
        base = pos
        target = end - STEPS*REPS
        segment = 0.0
        while pos < target:
            batch = ids[pos:min(pos+CHUNK, target)]
            start = perf_counter()
            logits = model.prefill(batch)
            dt = perf_counter() - start
            pos += len(batch)
            pp += len(batch)
            elapsed += dt
            segment += dt
            print("chunk", pos, len(batch)/dt, flush=True)
        capture("pp", logits, pp/elapsed, (pos-base)/segment)
        # Feed the exact next IDs even on a top-1 disagreement. Sampling a
        # prediction would diverge from llama.cpp at all later checkpoints.
        for _ in range(REPS):
            dt = 0.0
            for token in ids[pos:pos+STEPS]:
                start = perf_counter()
                logits = model.step(token)
                dt += perf_counter() - start
                pos += 1
            capture("tg", logits, STEPS/dt)
        if len(model.history) != end:
            raise RuntimeError(f"Sequence length mismatch at {end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index")
    parser.add_argument("build")
    args = parser.parse_args()
    if Path("ids.bin").stat().st_size != LIMIT*4:
        parser.error(f"ids.bin must contain exactly {LIMIT} int32 token IDs")
    ids = np.fromfile("ids.bin", dtype="<i4").tolist()
    os.environ.setdefault("SHIFTER_FN_GRAPH", "1")
    os.environ.setdefault("SHIFTER_FN_PROMPT", "1")
    os.environ.setdefault("SHIFTER_FN_GPU_LIMIT", str(LIMIT))
    os.environ.setdefault("SHIFTER_FN_TILE", "4096")
    weights = Weights(args.index, args.build)
    model = FlashNext(weights)
    g = weights.graph
    if g is None or g.prompt is None or min(model.context_limit, g.gpu_limit) < LIMIT:
        parser.error(f"Enable the Vulkan prompt graph with SHIFTER_FN_GPU_LIMIT={LIMIT}")
    if min(ids) < 0 or max(ids) >= weights.desc["token_embd.weight"]["shape"][1]:
        parser.error("Token ID outside the model vocabulary")
    with open("shifter.bin", "wb") as output:
        run(model, ids, output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Per-layer residual comparison: GPU trace (engine --trace) vs the reference.

  python -m shifter_tools.trace_compare MODEL TRACE.f32 --ids 760,6511 [--mode a8] [--cache REF.npy]
The reference traces are cached in REF.npy (tokens x layers x hidden).
"""
import argparse
import os

import numpy as np

from shifter_serve import sqref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("trace")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mode", default="a8")
    ap.add_argument("--cache")
    a = ap.parse_args()
    ids = [int(t) for t in a.ids.split(",")]
    if a.cache and os.path.exists(a.cache):
        ref = np.load(a.cache)
    else:
        m = sqref.Model(a.model, a.mode)
        rows = []
        for t in ids:
            m.trace = []
            m.step(t)
            rows.append(np.stack(m.trace))
        ref = np.stack(rows)
        if a.cache:
            np.save(a.cache, ref)
    gpu = np.fromfile(a.trace, np.float32).reshape(ref.shape)
    for t in range(ref.shape[0]):
        for layer in range(ref.shape[1]):
            r, g = ref[t, layer], gpu[t, layer]
            rel = np.linalg.norm(g - r) / np.linalg.norm(r)
            print(f"token {t} layer {layer:2d}  rel {rel:.3e}  |ref| {np.linalg.norm(r):9.3f}  nan {np.isnan(g).sum()}")


if __name__ == "__main__":
    main()
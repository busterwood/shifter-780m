#!/usr/bin/env python3
"""numpy reference of Shifter's A4 three-product profile for one SHI4 weight
(as implemented in act_a4 / gemm_a4): checks the engine's --probe-a4 output.
  a4ref.py MODEL.gguf WEIGHT X.f32 Y.f32"""
import sys

import numpy as np

from shifter_serve import sqref


def nibbles(raw, n):
    b = raw.astype(np.int32)
    v = np.stack([b & 15, b >> 4], axis=-1).reshape(*raw.shape[:-1], n)
    return np.where(v >= 8, v - 16, v)


def div_round_even(n, d):
    """round-half-even(n / d) elementwise, exact for integers, d > 0."""
    n = np.asarray(n, np.int64)
    d = np.asarray(d, np.int64)
    q = np.floor_divide(n, d)
    r = n - q * d
    up = (2 * r > d) | ((2 * r == d) & (q % 2 != 0))
    return q + up


def act_a4(z):
    """z [K] float32 -> a [K], u [G], zs [G], s, gs (float32 arithmetic)."""
    z = z.astype(np.float32)
    peak = np.abs(z).max()
    best = None
    for c in (0.5, 0.625, 0.75, 0.875, 1.0):
        s = np.float32(max(np.float32(c) * peak / np.float32(119), 1e-30))
        t = (z / s).reshape(-1, 8)[:, None, :]                      # [G,1,8]
        u = np.arange(-8, 8, dtype=np.float32)[None, :, None]       # [1,16,1]
        a = np.clip(np.rint((t - u) * np.float32(0.0625)), -7, 7)
        err = ((t - (16 * a + u)) ** 2).sum(-1)                     # [G,16]
        ui = err.argmin(1)                                          # ties -> lowest u
        e = float((err[np.arange(len(ui)), ui] * s * s).sum())
        if best is None or e < best[0]:
            best = (e, s, a[np.arange(len(ui)), ui], ui - 8)
    _, s, a, u = best
    sums = (16 * a + u[:, None]).sum(1).astype(np.int64)
    gp = int(np.abs(sums).max())
    gsu = np.float32(np.float32(gp) / np.float32(7)) if gp > 0 else np.float32(1)
    zs = np.clip(div_round_even(7 * sums, gp), -7, 7) if gp > 0 else np.zeros_like(sums)
    return a.reshape(-1), u, zs, s, gsu * s


def main():
    g = sqref.Gguf(sys.argv[1])
    w = sqref.Weights(g)
    p = w.projection(sys.argv[2])
    rec = p.rec
    n, k = p.n, p.k
    x = np.fromfile(sys.argv[3], np.float32).reshape(-1, k)
    y = np.fromfile(sys.argv[4], np.float32).reshape(len(x), n)
    q = nibbles(g.raw(rec["core"]).reshape(n, k // 2), k)
    r = nibbles(g.raw(rec["corrections"]).reshape(n, k // 16), k // 8)
    qsum = q.reshape(n, -1, 8).sum(-1).astype(np.int64)
    peak = np.abs(qsum).max(1)
    wsc = np.where(peak > 0, peak.astype(np.float32) / np.float32(7), 1).astype(np.float32)
    qs = np.clip(div_round_even(7 * qsum, np.maximum(peak, 1)[:, None]), -7, 7)
    worst = 0
    rels = []
    for t in range(len(x)):
        for b, e, si in p.segments:
            v = sqref.hadamard512(x[t].astype(np.float64) * p.signs) if p.signs is not None else x[t]
            z = (v * p.scale_in[si]).astype(np.float32)
            a, u, zs, s, gs = act_a4(z)
            d1 = q[b:e] @ a
            d2 = qs[b:e] @ u
            d3 = r[b:e] @ zs
            ref = p.scale_out[b:e] * (256 * s * d1 + 16 * s * wsc[b:e] * d2 + gs * d3)
            rel = np.linalg.norm(y[t, b:e] - ref) / np.linalg.norm(ref)
            worst = max(worst, rel)
            rels.append(rel)
    print(f"engine A4 vs numpy A4 reference: worst relative error {worst:.2e}, median {np.median(rels):.2e}, {sum(r > 1e-4 for r in rels)}/{len(rels)} rows above 1e-4 ({len(x)} tokens)")


if __name__ == "__main__":
    main()

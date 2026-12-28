#!/usr/bin/env python3
"""Check make_shi4's BF16 -> model-map row mapping against the SQ4 checkpoint:
per logical part, cosine similarity between the BF16 rows (as make_shi4 lays
them out) and the checkpoint's dequantized rows. Correct mapping: ~0.99+.
  check_mapping.py SQ4.gguf BF16_DIR LAYER..."""
import json
import os
import sys

import numpy as np

from shifter_serve import sqref


class ST:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.hdr:
            with open(os.path.join(self.d, f), "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                self.hdr[f] = (json.loads(fh.read(n)), 8 + n)
        h, base = self.hdr[f]
        e = h[name]
        a, b = e["data_offsets"]
        raw = np.memmap(os.path.join(self.d, f), np.uint16, "r", base + a, (b - a) // 2)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(e["shape"])


def dequant(p, r0, r1):
    """Rows [r0, r1) of a checkpoint weight in the original (unrotated) basis."""
    P = p.rows(r0, r1).astype(np.float64)
    segs = [s for s in p.segments if s[0] <= r0 and r1 <= s[1]]
    assert segs, "rows straddle segments"
    W = P * p.scale_out[r0:r1, None] * p.scale_in[segs[0][2]][None]
    if p.signs is not None:  # W_rot = W U, U = D H: W = W_rot H^T D = H(W_rot) * signs
        W = sqref.hadamard512(W) * p.signs[None]
    return W


def rows(p, a, b):
    """Rows [a, b) of a checkpoint weight, across segment boundaries."""
    return np.concatenate([dequant(p, max(s[0], a), min(s[1], b)) for s in p.segments
                           if s[0] < b and s[1] > a])


def cos(a, b):
    a = a.reshape(len(a), -1).astype(np.float64)
    b = b.reshape(len(b), -1).astype(np.float64)
    return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)))


def main():
    g = sqref.Gguf(sys.argv[1])
    w = sqref.Weights(g)
    st = ST(sys.argv[2])
    cfg = g.map["model_components"]["text"]["config"]
    P = "model.language_model.layers."
    for L in map(int, sys.argv[3:]):
        hp, tp = f"{P}{L}.", f"text.layers.{L}."
        checks = []
        gu = st.get(hp + "mlp.experts.gate_up_proj")
        dn = st.get(hp + "mlp.experts.down_proj")
        pg, pd = w.projection(tp + "moe.experts.0.gate"), w.projection(tp + "moe.experts.0.down")
        for e in (0, 77, 255):
            checks.append((f"expert {e} gate_up", gu[e], dequant(pg, e * 1024, (e + 1) * 1024)))
            checks.append((f"expert {e} down", dn[e], dequant(pd, e * 2048, (e + 1) * 2048)))
        sg = w.projection(tp + "moe.shared.gate")
        checks.append(("shared gate", st.get(hp + "mlp.shared_expert.gate_proj.weight"), dequant(sg, 0, 512)))
        checks.append(("shared up", st.get(hp + "mlp.shared_expert.up_proj.weight"), dequant(sg, 512, 1024)))
        checks.append(("shared down", st.get(hp + "mlp.shared_expert.down_proj.weight"),
                       dequant(w.projection(tp + "moe.shared.down"), 0, 2048)))
        if cfg["layer_types"][L] == "linear_attention":
            qkv = st.get(hp + "linear_attn.in_proj_qkv.weight")
            z = st.get(hp + "linear_attn.in_proj_z.weight")
            pq = w.projection(tp + "gdn.query")
            for name, src, a, b in (("gdn q", qkv[:2048], 0, 2048), ("gdn k", qkv[2048:4096], 2048, 4096),
                                    ("gdn v", qkv[4096:], 4096, 8192), ("gdn z", z, 8192, 12288)):
                checks.append((name, src, rows(pq, a, b)))
            checks.append(("gdn out", st.get(hp + "linear_attn.out_proj.weight"),
                           dequant(w.projection(tp + "gdn.output"), 0, 2048)))
        else:
            q = st.get(hp + "self_attn.q_proj.weight").reshape(16, 2, 256, -1)
            pq = w.projection(tp + "attention.query")
            checks.append(("attn query", q[:, 0].reshape(4096, -1), rows(pq, 0, 4096)))
            checks.append(("attn key", st.get(hp + "self_attn.k_proj.weight"), rows(pq, 4096, 4608)))
            checks.append(("attn gate", q[:, 1].reshape(4096, -1), rows(pq, 4608, 8704)))
            checks.append(("attn value", st.get(hp + "self_attn.v_proj.weight"), rows(pq, 8704, 9216)))
            checks.append(("attn out", st.get(hp + "self_attn.o_proj.weight"),
                           dequant(w.projection(tp + "attention.output"), 0, 2048)))
        for name, a, b in checks:
            print(f"layer {L:2d} {name:18s} cosine {cos(np.asarray(a), b):.5f}")


if __name__ == "__main__":
    main()

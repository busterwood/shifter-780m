#!/usr/bin/env python3
"""Verify an Inkling-2-Mini SHI4+I8 checkpoint against its source GGUF:
  1) Verifies all tensor SHA-256 digests in shifter.model_map.
  2) Dequantizes sampled SHI4 (H128) and I8 projections and checks cosine
     similarity & relative L2 error against the source GGUF weights (including
     NVFP4 + per-expert `.scale` folding).
  3) Checks protected-A8 matvec output cosine & relative error on random inputs.

  verify_inkling_shi4.py SRC.gguf SHI4.gguf [LAYER ...]
"""
import mmap
import struct
import sys

import numpy as np

from shifter_serve import sqref

KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def ue4m3_table():
    lut = np.zeros(256, dtype=np.float32)
    for x in range(1, 256):
        if x == 0x7F:
            continue
        exp = (x >> 3) & 0xF
        man = x & 0x7
        raw = np.ldexp(float(man), -9) if exp == 0 else np.ldexp(1.0 + float(man) / 8.0, exp - 7)
        lut[x] = raw * 0.5
    return lut


UE4M3_LUT = ue4m3_table()


class SrcGguf:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        p = [24]
        magic, ver, nt, nf = struct.unpack_from("<4sIQQ", self.mm, 0)
        assert magic == b"GGUF" and ver == 3

        def u(fmt):
            v = struct.unpack_from("<" + fmt, self.mm, p[0])
            p[0] += struct.calcsize("<" + fmt)
            return v

        def s():
            n, = u("Q")
            v = bytes(self.mm[p[0]:p[0] + n])
            p[0] += n
            return v

        scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def skip(kind):
            if kind == 8:
                s()
            elif kind == 9:
                sub, n = u("IQ")
                for _ in range(n):
                    skip(sub)
            else:
                p[0] += struct.calcsize("<" + scal[kind])

        for _ in range(nf):
            s()
            kind, = u("I")
            skip(kind)
        self.tensors = {}
        for _ in range(nt):
            name = s().decode()
            rank, = u("I")
            ne = list(u(f"{rank}Q"))
            gt, off = u("IQ")
            self.tensors[name] = (ne, gt, off)
        self.data = (p[0] + 31) // 32 * 32

    def read_rows(self, name, r0, r1):
        ne, gt, off = self.tensors[name]
        k = ne[0]
        if gt == 0:
            row_bytes = k * 4
            raw = np.frombuffer(self.mm, np.float32, (r1 - r0) * k, self.data + off + r0 * row_bytes)
            return raw.reshape(r1 - r0, k).astype(np.float64)
        if gt == 30:
            row_bytes = k * 2
            raw = np.frombuffer(self.mm, np.uint16, (r1 - r0) * k, self.data + off + r0 * row_bytes)
            return ((raw.astype(np.uint32) << 16).view(np.float32)).reshape(r1 - r0, k).astype(np.float64)
        if gt == 8:
            row_bytes = (k // 32) * 34
            raw = np.frombuffer(self.mm, np.uint8, (r1 - r0) * row_bytes, self.data + off + r0 * row_bytes)
            blk = raw.reshape(r1 - r0, k // 32, 34)
            d = blk[:, :, :2].copy().view(np.float16).astype(np.float64)
            qs = blk[:, :, 2:].copy().view(np.int8).astype(np.float64)
            return (d * qs).reshape(r1 - r0, k)
        if gt == 40:
            row_bytes = (k // 64) * 36
            raw = np.frombuffer(self.mm, np.uint8, (r1 - r0) * row_bytes, self.data + off + r0 * row_bytes)
            blk = raw.reshape(r1 - r0, k // 64, 36)
            d = UE4M3_LUT[blk[:, :, :4]].astype(np.float64)  # [rows, nb, 4]
            qs = blk[:, :, 4:].reshape(r1 - r0, k // 64, 4, 8)
            lo = KVALUES_FP4[qs & 0x0F].astype(np.float64) * d[:, :, :, None]
            hi = KVALUES_FP4[qs >> 4].astype(np.float64) * d[:, :, :, None]
            return np.concatenate([lo, hi], axis=3).reshape(r1 - r0, k)
        if gt == 13:
            row_bytes = (k // 256) * 176
            raw = np.frombuffer(self.mm, np.uint8, (r1 - r0) * row_bytes, self.data + off + r0 * row_bytes)
            blk = raw.reshape(r1 - r0, k // 256, 176)
            d = blk[:, :, :2].copy().view(np.float16).astype(np.float64)[:, :, 0]
            m = blk[:, :, 2:4].copy().view(np.float16).astype(np.float64)[:, :, 0]
            sc_b = blk[:, :, 4:16]
            qh = blk[:, :, 16:48]
            ql = blk[:, :, 48:176]
            out = np.empty((r1 - r0, k // 256, 256), dtype=np.float64)
            for is_idx in range(0, 8, 2):
                j = (is_idx // 2) * 64
                for sub, shift, ubit in ((0, 0, 1 << (2 * (is_idx // 2))), (1, 4, 1 << (2 * (is_idx // 2) + 1))):
                    idx = is_idx + sub
                    if idx < 4:
                        sc = sc_b[:, :, idx] & 63
                        mn = sc_b[:, :, idx + 4] & 63
                    else:
                        sc = (sc_b[:, :, idx + 4] & 0xF) | ((sc_b[:, :, idx - 4] >> 6) << 4)
                        mn = (sc_b[:, :, idx + 4] >> 4) | ((sc_b[:, :, idx] >> 6) << 4)
                    qslice = ql[:, :, (is_idx // 2) * 32:(is_idx // 2) * 32 + 32]
                    vals = ((qslice >> shift) & 0xF) + np.where((qh & ubit) != 0, 16, 0)
                    out[:, :, j + sub * 32:j + (sub + 1) * 32] = (d * sc)[:, :, None] * vals - (m * mn)[:, :, None]
            return out.reshape(r1 - r0, k)
        raise ValueError(f"unsupported src ggml_type {gt} for {name}")


def dequant_proj(p, r0, r1):
    P = p.rows(r0, r1).astype(np.float64)
    segs = [s for s in p.segments if s[0] <= r0 and r1 <= s[1]]
    assert segs, "rows straddle segments"
    W = P * p.scale_out[r0:r1, None] * p.scale_in[segs[0][2]][None]
    if p.signs is not None:
        W = sqref.hadamard(W, p.hadamard_block) * p.signs[None]
    return W


def metrics(a, b):
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))
    rel = float(np.linalg.norm(af - bf) / (np.linalg.norm(af) + 1e-30))
    return cos, rel


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: verify_inkling_shi4.py SRC.gguf SHI4.gguf [LAYER ...]")
    src = SrcGguf(sys.argv[1])
    g = sqref.Gguf(sys.argv[2])
    bad = g.verify()
    assert not bad, f"SHA-256 mismatch on {bad[:5]}"
    print(f"SHA-256 OK across all {len(g.storage)} tensors")

    projs = {w["name"]: sqref.Projection(g, w) for w in g.map["weights"] if len(w["shape"]) == 2 and w["codec"] in ("shi4-g8-planar-v1", "int8-channel-v1")}
    cfg = g.map["model_components"]["text"]["config"]
    layers = list(map(int, sys.argv[3:])) if len(sys.argv) > 3 else [0, 6, 17, 23]
    rng = np.random.default_rng(42)

    for L in layers:
        tp = f"text.layers.{L}."
        gp = f"blk.{L}."
        for kind, sname, pname, n_rows in (
            ("gate_up", "ffn_gate_up_exps", "moe.experts.0.gate", 2 * cfg["moe_intermediate_size"]),
            ("down", "ffn_down_exps", "moe.experts.0.down", cfg["hidden_size"]),
        ):
            p = projs[tp + pname]
            sc = src.read_rows(gp + sname + ".scale", 0, 1)[0] if (gp + sname + ".scale") in src.tensors else None
            for e in (0, 63, cfg["num_experts"] - 1):
                r0, r1 = e * n_rows, (e + 1) * n_rows
                ref = src.read_rows(gp + sname + ".weight", r0, r1)
                if sc is not None:
                    ref = ref * sc[e]
                rec = dequant_proj(p, r0, r1)
                cos, rel = metrics(ref, rec)
                x = rng.standard_normal(p.k) / np.sqrt(p.k)
                y_ref = ref @ x
                y_a8 = p.apply(x, r0, r1, "a8")
                y_cos, y_rel = metrics(y_ref, y_a8)
                print(f"L{L:02d} {kind:7s} e={e:3d}  W cos={cos:.5f} rel={rel:.4f} | A8 y cos={y_cos:.5f} rel={y_rel:.4f}")
                assert cos > 0.99 and y_cos > 0.99

        for sname, pname in (
            ("attn_q.weight", "attention.q"),
            ("attn_k.weight", "attention.k"),
            ("attn_v.weight", "attention.v"),
            ("attn_gate.weight", "attention.gate"),
            ("attn_rel.weight", "attention.rel"),
            ("attn_output.weight", "attention.output"),
        ):
            p = projs[tp + pname]
            ref = src.read_rows(gp + sname, 0, p.n)
            rec = dequant_proj(p, 0, p.n)
            cos, rel = metrics(ref, rec)
            x = rng.standard_normal(p.k) / np.sqrt(p.k)
            y_cos, y_rel = metrics(ref @ x, p.apply(x, 0, p.n, "a8"))
            print(f"L{L:02d} {pname:16s} W cos={cos:.6f} rel={rel:.4f} | A8 y cos={y_cos:.6f} rel={y_rel:.4f}")
            assert cos > 0.999 and y_cos > 0.999


if __name__ == "__main__":
    main()

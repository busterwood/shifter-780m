#!/usr/bin/env python3
"""Exact NumPy float64 reference oracle for Shifter Qwen4-35B-A3B (SHI4 + I8 + SSD PLE engram).

Computes exact float64 decode outputs for comparison against build/engine:
  .venv/bin/python -m shifter_tools.qwen4_ref --model MODEL.gguf --engram ENGRAM.gguf_file --ids 5,22,39 [--mtp]
"""
import argparse
import json
import struct
import numpy as np

from shifter_serve import sqref


def hadamard_blocks(x, blk):
    """Normalized FWHT along last axis in blocks of `blk`."""
    orig = x.shape
    v = x.reshape(-1, blk).astype(np.float64)
    h = 1
    while h < blk:
        v = v.reshape(-1, blk // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        v = np.stack([a + b, a - b], axis=2).reshape(-1, blk)
        h *= 2
    return (v / np.sqrt(float(blk))).reshape(orig)


def dequant_shi4p_rows(codes_u8, corr_u8, so_bf16, si_bf16, signs_bf16, rows_slice, seg_idx, K, hblk):
    """Decompress SHI4P rows (effective float64 weight matrix [R, K] in original unrotated space)."""
    c = codes_u8[rows_slice]  # [R, K/2]
    r = corr_u8[rows_slice]   # [R, K/16]
    lo = (c & 0x0F).astype(np.int32)
    hi = (c >> 4).astype(np.int32)
    q = np.empty((c.shape[0], K), dtype=np.int32)
    q[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
    q[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
    rlo = (r & 0x0F).astype(np.int32)
    rhi = (r >> 4).astype(np.int32)
    corr = np.empty((r.shape[0], K // 8), dtype=np.int32)
    corr[:, 0::2] = np.where(rlo >= 8, rlo - 16, rlo)
    corr[:, 1::2] = np.where(rhi >= 8, rhi - 16, rhi)
    p = np.clip(16 * q + np.repeat(corr, 8, axis=1), -128, 127).astype(np.float64)
    w = p * so_bf16[rows_slice, None] * si_bf16[seg_idx][None, :]
    # Undo H_blk rotation & signs: y = (x * signs @ H) * si @ P^T * so
    w = hadamard_blocks(w, hblk) * signs_bf16[None, :]
    return w


def rms_norm(x, w, eps):
    """x: [..., D], w: [..., D] already folded gamma."""
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -80.0, 20.0))))


def neox_rope(x, pos, rot, theta):
    """x: [..., D], rotates first `rot` dims with NEOX pairing (i, i + rot/2)."""
    out = x.copy()
    half = rot // 2
    idx = np.arange(half, dtype=np.float64)
    freqs = theta ** (-2.0 * idx / float(rot))
    ang = float(pos) * freqs
    c = np.cos(ang)
    s = np.sin(ang)
    x0 = x[..., :half]
    x1 = x[..., half:rot]
    out[..., :half] = x0 * c - x1 * s
    out[..., half:rot] = x1 * c + x0 * s
    return out


class EngramRef:
    def __init__(self, path, cfg):
        self.cfg = cfg
        self.f = open(path, "rb")
        hdr = self.f.read(65536)
        p = [24]
        magic, ver, nt, nf = struct.unpack_from("<4sIQQ", hdr, 0)
        assert magic == b"GGUF" and ver == 3
        scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        def u(fmt):
            v = struct.unpack_from("<" + fmt, hdr, p[0]); p[0] += struct.calcsize("<" + fmt); return v
        def s():
            n, = u("Q"); v = hdr[p[0]:p[0]+n]; p[0] += n; return v.decode("utf-8", "replace")
        def skip(k):
            if k == 8: s()
            elif k == 9:
                sub, n = u("IQ")
                for _ in range(n): skip(sub)
            else: p[0] += struct.calcsize("<" + scal[k])
        for _ in range(nf):
            s(); skip(u("I")[0])
        for _ in range(nt):
            name = s(); nd, = u("I"); ne = list(u(f"{nd}Q")); gt, off = u("IQ")
            if name == "per_layer_token_embd.weight":
                self.head_dim = ne[0]; self.rows = ne[1]; self.gt = gt; self.toff = off
        self.data_off = ((p[0] + 31) // 32 * 32) + self.toff
        assert self.gt == 8, f"EngramRef expects Q8_0 (type 8), got {self.gt}"
        self.row_bytes = (self.head_dim // 32) * 34

    def gather(self, tok, prev2):
        mult = self.cfg["ple_layer_multipliers"]
        offs = self.cfg["ple_head_offsets"]
        vocs = self.cfg["ple_head_vocab_sizes"]
        eos = self.cfg["ple_eos_token_id"]
        win = [int(tok), 0, 0]
        cut = False
        for s in (1, 2):
            t = -1 if cut else int(prev2[2 - s])
            if t < 0 or t == eos:
                cut = True
                win[s] = eos
            else:
                win[s] = t
        mask64 = (1 << 64) - 1
        out = np.zeros(16 * self.head_dim, dtype=np.float64)
        for gram in (2, 3):
            mixed = (win[0] * mult[0]) & mask64
            for k in range(1, gram):
                mixed ^= (win[k] * mult[k]) & mask64
            base = (gram - 2) * 8
            for slot in range(8):
                h = base + slot
                row = (mixed % vocs[h]) + offs[h]
                self.f.seek(self.data_off + row * self.row_bytes)
                raw = self.f.read(self.row_bytes)
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.head_dim // 32, 34)
                d = arr[:, :2].copy().view(np.float16).astype(np.float64)
                qs = arr[:, 2:].view(np.int8).astype(np.float64)
                out[h * self.head_dim:(h + 1) * self.head_dim] = (d * qs).reshape(-1)
        return out


class Qwen4Ref:
    def __init__(self, gguf_path, engram_path=None):
        self.g = sqref.Gguf(gguf_path)
        self.m = json.loads(self.g.meta["shifter.model_map"])
        self.cfg = self.m["model_components"]["text"]["config"]
        self.wmap = {w["name"]: w for w in self.m["weights"]}
        self.engram = EngramRef(engram_path, self.cfg) if engram_path else None

    def f32(self, name):
        w = self.wmap[name]
        return np.frombuffer(self.g.raw(w["core"]), dtype=np.float32).astype(np.float64).reshape(w["shape"])

    def bf16(self, name):
        w = self.wmap[name]
        raw = np.frombuffer(self.g.raw(w["core"]), dtype=np.uint16)
        u32 = raw.astype(np.uint32) << 16
        return u32.view(np.float32).astype(np.float64).reshape(w["shape"])

    def bf16_t(self, tname):
        raw = np.frombuffer(self.g.raw(tname), dtype=np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    def linear_i8(self, name, x):
        """Exact float64 matvec for int8-channel-v1 or sq6-g8-a1s1-v1 weight against x [..., K]."""
        w = self.wmap[name]
        N, K = w["shape"]
        so = self.bf16_t(w["output_scale"])
        si = self.bf16_t(w["input_scale"]).reshape(-1, K)[0]
        if w["codec"] == "sq6-g8-a1s1-v1":
            xr = x
            if "rotation" in w:
                sg = self.bf16_t(w["signs"])
                xr = hadamard_blocks(xr * sg, int(w["rotation"]["block"]))
            xr = xr * si
            raw = self.g.raw(w["core"]).reshape(N, K // 32, 25)
            out = np.empty(N, dtype=np.float64)
            chunk = 16384
            for r0 in range(0, N, chunk):
                r1 = min(N, r0 + chunk)
                q = sqref.sq_decode(raw[r0:r1].reshape(-1, 25), 6).reshape(r1 - r0, K).astype(np.float64)
                out[r0:r1] = (q @ xr) * so[r0:r1]
            return out
        q = np.frombuffer(self.g.raw(w["core"]), dtype=np.int8).reshape(N, K).astype(np.float64)
        return ((x * si) @ q.T) * so

    def embed(self, tok):
        w = self.wmap["text.token_embedding"]
        N, K = w["shape"]
        q = np.frombuffer(self.g.raw(w["core"]), dtype=np.int8).reshape(N, K)[tok].astype(np.float64)
        so = self.bf16_t(w["output_scale"])[tok]
        si = self.bf16_t(w["input_scale"]).reshape(-1, K)[0]
        return q * so * si

    def hc_mix(self, prefix, has_inject, res_hc):
        H, HC = self.cfg["hidden_size"], self.cfg["hc_count"]
        wn = self.f32(prefix + ".norm").reshape(HC, H)
        xn = rms_norm(res_hc, wn, self.cfg["rms_norm_eps"])  # [HC, H]
        xn_flat = xn.reshape(-1)
        di = self.linear_i8(prefix + (".down_inject" if has_inject else ".down"), xn_flat) / float(HC)
        lr = self.cfg["hc_lowrank"]
        lo = silu(di[:lr])
        inj = di[lr:] if has_inject else None
        gate = self.linear_i8(prefix + ".up", lo).reshape(HC, H)
        cur = np.mean(xn * sigmoid(gate), axis=0)
        return cur, inj

    def run(self, ids, run_mtp=False):
        c = self.cfg
        H, HC, L = c["hidden_size"], c["hc_count"], c["num_hidden_layers"]
        eps = c["rms_norm_eps"]
        nh, nkv, hd, rot, theta = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"]), c["rope_parameters"]["rope_theta"]
        nkh, nvh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        E, topK, F = c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]

        # States
        gdn_S = {}
        gdn_ring = {}
        kv_K = {}
        kv_V = {}
        qsa_rawK = {}
        qsa_poolK = {}
        for i in range(L):
            if c["layer_types"][i] == "full_attention":
                kv_K[i], kv_V[i], qsa_rawK[i], qsa_poolK[i] = [], [], [], []
            else:
                gdn_S[i] = np.zeros((nvh, 128, 128), dtype=np.float64)
                gdn_ring[i] = np.zeros((3, 8192), dtype=np.float64)
        ple_ring = np.zeros((9, HC * H), dtype=np.float64)
        prev2 = [-1, -1]
        last_res_hc = None
        logits = None

        for pos, tok in enumerate(ids):
            emb = self.embed(tok)
            res = np.tile(emb[None, :], (HC, 1))
            ple_emb = self.engram.gather(tok, prev2) if self.engram else None

            for i in range(L):
                p = f"text.layers.{i}."
                if self.engram and i in c.get("ple_layers", []):
                    pk = self.linear_i8(p + "ple.key", ple_emb).reshape(HC, H)
                    pv = self.linear_i8(p + "ple.value", ple_emb)
                    kn = rms_norm(pk, self.f32(p + "ple.norm_key").reshape(HC, H), eps)
                    qn = rms_norm(res, self.f32(p + "ple.norm_query").reshape(HC, H), eps)
                    dp = np.sum(kn * qn, axis=-1) / np.sqrt(float(H))
                    g = sigmoid(np.sign(dp) * np.sqrt(np.abs(dp)))
                    gated = pv[None, :] * g[:, None]
                    pnorm = rms_norm(gated, self.f32(p + "ple.norm_conv").reshape(HC, H), eps).reshape(-1)
                    wconv = self.f32(p + "ple.conv1d")  # [4, HCD]
                    u = wconv[0] * ple_ring[0] + wconv[1] * ple_ring[3] + wconv[2] * ple_ring[6] + wconv[3] * pnorm
                    ple_ring = np.vstack([ple_ring[1:], pnorm[None, :]])
                    res = res + gated + silu(u).reshape(HC, H)

                cur, inj = self.hc_mix(p + "hc_attn", True, res)
                if c["layer_types"][i] != "full_attention":
                    qkvz = self.linear_i8(p + "gdn.query", cur)
                    qkv, z = qkvz[:8192], qkvz[8192:]
                    ab = self.bf16(p + "gdn.a_projection") @ cur
                    a, b = ab[:nvh], ab[nvh:]
                    wc = self.bf16(p + "gdn.convolution")  # [4, 8192]
                    u = wc[0] * gdn_ring[i][0] + wc[1] * gdn_ring[i][1] + wc[2] * gdn_ring[i][2] + wc[3] * qkv
                    gdn_ring[i] = np.vstack([gdn_ring[i][1:], qkv[None, :]])
                    conv = silu(u)
                    q = conv[:2048].reshape(nkh, 128)
                    k = conv[2048:4096].reshape(nkh, 128)
                    v = conv[4096:].reshape(nvh, 128)
                    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps) / np.sqrt(128.0)
                    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)
                    alog = self.f32(p + "gdn.a_log")
                    dtb = self.f32(p + "gdn.dt_bias")
                    decay = np.exp(-np.exp(alog) * softplus(a + dtb))
                    beta = sigmoid(b)
                    out_h = np.zeros((nvh, 128), dtype=np.float64)
                    for h in range(nvh):
                        kh = h % nkh
                        S = gdn_S[i][h] * decay[h]
                        kv = k[kh] @ S
                        delta = (v[h] - kv) * beta[h]
                        S = S + np.outer(k[kh], delta)
                        gdn_S[i][h] = S
                        out_h[h] = q[kh] @ S
                    wn = self.bf16(p + "gdn.norm")
                    gated = rms_norm(out_h, wn, eps).reshape(-1) * sigmoid(z)
                    tmp = self.linear_i8(p + "gdn.output", gated)
                else:
                    big = self.linear_i8(p + "attention.query", cur)
                    q = big[:nh * hd].reshape(nh, hd)
                    k = big[nh * hd:nh * hd + nkv * hd].reshape(nkv, hd)
                    gate = big[nh * hd + nkv * hd:2 * nh * hd + nkv * hd].reshape(nh, hd)
                    v = big[2 * nh * hd + nkv * hd:].reshape(nkv, hd)
                    q = neox_rope(rms_norm(q, self.bf16(p + "attention.query_norm") + 1.0, eps), pos, rot, theta)
                    k = neox_rope(rms_norm(k, self.bf16(p + "attention.key_norm") + 1.0, eps), pos, rot, theta)
                    kv_K[i].append(k.astype(np.float16).astype(np.float64))
                    kv_V[i].append(v.astype(np.float16).astype(np.float64))

                    # Indexer
                    iqk = self.bf16(p + "indexer.qk_proj") @ cur
                    iq = neox_rope(rms_norm(iqk[:512].reshape(4, 128), self.f32(p + "indexer.q_norm"), eps), pos, rot, theta)
                    qsa_rawK[i].append(iqk[512:].astype(np.float16).astype(np.float64))
                    if (pos + 1) % 4 == 0:
                        first = pos - 3
                        pm = np.mean(qsa_rawK[i][first:first + 4], axis=0)
                        pk = neox_rope(rms_norm(pm, self.f32(p + "indexer.k_norm"), eps), first, rot, theta)
                        qsa_poolK[i].append(pk.astype(np.float16).astype(np.float64))

                    # Retained positions
                    real_pools = (pos + 1) // 4
                    if pos + 1 <= 2051:
                        cells = np.arange(pos + 1)
                    else:
                        Pmat = np.stack(qsa_poolK[i][:real_pools], axis=0)  # [P, 128]
                        sc = np.sum(np.maximum(Pmat @ iq.T, 0.0), axis=1) / np.sqrt(128.0)
                        # Deterministic tie-break: descending score, ascending pool id
                        order = np.lexsort((np.arange(real_pools), -sc))[:512]
                        cells = np.concatenate([np.arange(4 * pid, 4 * pid + 4) for pid in order] +
                                               [np.arange(real_pools * 4, pos + 1)])
                    Kall = np.stack([kv_K[i][c_] for c_ in cells], axis=0)  # [N, nkv, hd]
                    Vall = np.stack([kv_V[i][c_] for c_ in cells], axis=0)
                    attn_o = np.zeros((nh, hd), dtype=np.float64)
                    for h in range(nh):
                        kvh = h // (nh // nkv)
                        logits_h = (Kall[:, kvh, :] @ q[h]) / 16.0
                        logits_h -= np.max(logits_h)
                        w_h = np.exp(logits_h)
                        w_h /= np.sum(w_h)
                        attn_o[h] = (w_h @ Vall[:, kvh, :]) * sigmoid(gate[h])
                    tmp = self.linear_i8(p + "attention.output", attn_o.reshape(-1))

                res = res + tmp[None, :] * (2.0 * sigmoid(inj))[:, None]

                cur, inj = self.hc_mix(p + "hc_ffn", True, res)
                rlog = self.bf16(p + "moe.router") @ cur
                el = rlog[:E]
                el_s = el - np.max(el)
                probs = np.exp(el_s) / np.sum(np.exp(el_s))
                top = np.argsort(-probs)[:topK]
                wts = probs[top]
                wts = wts / np.sum(wts)
                sh_w = sigmoid(rlog[E])

                # Routed experts (exact SHI4P dequant)
                gw = self.wmap[p + "moe.experts.0.gate"]
                dw = self.wmap[p + "moe.experts.0.down"]
                g_codes = np.frombuffer(self.g.raw(gw["core"]), dtype=np.uint8).reshape(E * 2 * F, H // 2)
                g_corr = np.frombuffer(self.g.raw(gw["corrections"]), dtype=np.uint8).reshape(E * 2 * F, H // 16)
                g_so = self.bf16_t(gw["output_scale"])
                g_si = self.bf16_t(gw["input_scale"]).reshape(E, H)
                g_sg = self.bf16_t(gw["signs"])
                d_codes = np.frombuffer(self.g.raw(dw["core"]), dtype=np.uint8).reshape(E * H, F // 2)
                d_corr = np.frombuffer(self.g.raw(dw["corrections"]), dtype=np.uint8).reshape(E * H, F // 16)
                d_so = self.bf16_t(dw["output_scale"])
                d_si = self.bf16_t(dw["input_scale"]).reshape(E, F)
                d_sg = self.bf16_t(dw["signs"])

                moe_out = np.zeros(H, dtype=np.float64)
                for idx_k, ex in enumerate(top):
                    Wg = dequant_shi4p_rows(g_codes, g_corr, g_so, g_si, g_sg, slice(ex * 2 * F, (ex + 1) * 2 * F), ex, H, 512)
                    gu = Wg @ cur
                    act = silu(gu[:F]) * gu[F:]
                    Wd = dequant_shi4p_rows(d_codes, d_corr, d_so, d_si, d_sg, slice(ex * H, (ex + 1) * H), ex, F, 512)
                    moe_out += wts[idx_k] * (Wd @ act)

                gus = self.linear_i8(p + "moe.shared.gate", cur)
                ys = self.linear_i8(p + "moe.shared.down", silu(gus[:F]) * gus[F:])
                moe_out += sh_w * ys
                res = res + moe_out[None, :] * (2.0 * sigmoid(inj))[:, None]

            last_res_hc = res.copy()
            prev2 = [prev2[1], int(tok)]
            if pos == len(ids) - 1:
                head_in, _ = self.hc_mix("text.hc_head", False, res)
                logits = self.linear_i8("text.output_head", head_in)

        return logits, last_res_hc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engram", default=None)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--compare", default=None, help="engine FP32 logits binary file to compare against")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x]
    ref = Qwen4Ref(args.model, args.engram)
    logits, _ = ref.run(ids)
    print(f"ref: argmax={int(np.argmax(logits))} max={logits.max():.6f} min={logits.min():.6f}")
    if args.compare:
        eng = np.fromfile(args.compare, dtype=np.float32).astype(np.float64)
        diff = np.abs(logits - eng)
        p_ref = np.exp(logits - logits.max()); p_ref /= p_ref.sum()
        p_eng = np.exp(eng - eng.max()); p_eng /= p_eng.sum()
        kl = float(np.sum(p_ref * np.log(np.maximum(p_ref, 1e-30) / np.maximum(p_eng, 1e-30))))
        cos = float(np.dot(logits, eng) / (np.linalg.norm(logits) * np.linalg.norm(eng)))
        print(f"vs engine: argmax ref={int(np.argmax(logits))} eng={int(np.argmax(eng))}  "
              f"max_abs={diff.max():.6e}  rel_l2={np.linalg.norm(diff)/np.linalg.norm(logits):.6e}  "
              f"cos={cos:.8f}  KL={kl:.6e}")


if __name__ == "__main__":
    main()

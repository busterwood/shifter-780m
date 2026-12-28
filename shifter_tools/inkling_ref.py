#!/usr/bin/env python3
"""Float64 reference oracle for Inkling-2-Mini over a Shifter SHI4+I8 GGUF.

Usage:
  inkling_ref.py MODEL.gguf --ids 371,151451,149879,151194,149884 [--mode a8|float] [--gen 8] [--trace OUT.npy]
"""
import argparse

import numpy as np

from shifter_serve import sqref


def rms_norm(x, w=None, eps=1e-6):
    # x: [..., D]
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y if w is None else y * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def clip_l2(x, scale, thr):
    # x: [..., H, D], scale: [H, D] or None
    if scale is not None:
        x = x * scale
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    denom = np.maximum(norm, thr)
    return x * (thr / denom)


def mix(blocks, cur, query, hidden):
    # blocks: list of [hidden], cur: [hidden], query: [Q, hidden] or [hidden]
    q = query[None, :] if query.ndim == 1 else query
    states = np.stack([rms_norm(b) for b in blocks] + [rms_norm(cur)], axis=0)  # [M, hidden]
    scores = (states @ q.T) / np.sqrt(float(hidden))  # [M, Q]
    scores = scores - np.max(scores, axis=0, keepdims=True)
    w = np.exp(scores)
    w = w / np.sum(w, axis=0, keepdims=True)
    out = w.T @ states  # [Q, hidden]
    return out[0] if query.ndim == 1 else out


def fast_shi4_rows(p, r0, r1):
    raw = p.g.raw(p.core).reshape(p.n, p.k // 2)[r0:r1]
    cb = p.g.raw(p.corr).reshape(p.n, p.k // 16)[r0:r1]
    nr = r1 - r0
    q = np.empty((nr, p.k), dtype=np.int8)
    q[:, 0::2] = ((raw & 0x0F) << 4).view(np.int8) >> 4
    q[:, 1::2] = (raw & 0xF0).view(np.int8) >> 4
    r = np.empty((nr, p.k // 8), dtype=np.int8)
    r[:, 0::2] = ((cb & 0x0F) << 4).view(np.int8) >> 4
    r[:, 1::2] = (cb & 0xF0).view(np.int8) >> 4
    p16 = (16 * q.astype(np.int16) + np.repeat(r.astype(np.int16), 8, axis=1))
    return np.clip(p16, -128, 127).astype(np.int8)


class InklingModel:
    def __init__(self, path, mode="a8"):
        self.g = sqref.Gguf(path)
        self.mode = mode
        self.cfg = self.g.map["model_components"]["text"]["config"]
        self.projs = {
            w["name"]: sqref.Projection(self.g, w)
            for w in self.g.map["weights"]
            if len(w["shape"]) == 2 and w["codec"] in ("shi4-g8-planar-v1", "int8-channel-v1")
        }
        for name, p in self.projs.items():
            if p.codec == sqref.SHI4P:
                p.rows = lambda r0, r1, _p=p: fast_shi4_rows(_p, r0, r1)
            elif p.codec.startswith("int8-channel"):
                p.cache()
        self.H = self.cfg["hidden_size"]
        self.L = self.cfg["num_hidden_layers"]
        self.heads = self.cfg["num_attention_heads"]
        self.kv_heads = self.cfg["num_key_value_heads"]
        self.hd = self.cfg["head_dim"]
        self.d_rel = self.cfg["d_rel"]
        self.rel_extent = self.cfg["rel_extent"]
        self.swa = self.cfg["sliding_window_size"]
        self.is_swa = self.cfg["sliding_window_pattern"]
        self.n_conv = self.cfg["sconv_kernel_size"]
        self.eps = self.cfg["rms_norm_eps"]
        self.qk_clip = self.cfg["qk_l2_clip_threshold"]
        self.rel_clip = self.cfg["rel_l2_clip_threshold"]
        self.log_floor = self.cfg["log_scaling_n_floor"]
        self.log_alpha = self.cfg["log_scaling_alpha"]
        self.block_sz = self.cfg["n_layers_per_attn_res_block"]
        self.experts = self.cfg["num_experts"]
        self.top_k = self.cfg["num_experts_per_tok"]
        self.ff_exp = self.cfg["moe_intermediate_size"]
        self.situ_beta = self.cfg["mlp_gate_softcap"]
        self.situ_lb = self.cfg["mlp_up_softcap"]
        self.route_scale = self.cfg["route_scale"]
        self.logit_cap = self.cfg["final_logit_softcapping"]
        self.unpadded_vocab = self.cfg["unpadded_vocab_size"]
        lc = self.cfg["loop_config"]
        self.loop_start = lc["core_start"]
        self.loop_end = lc["core_end"]
        self.loop_passes = lc["num_passes"]
        self.n_slots = self.L + (self.loop_passes - 1) * (self.loop_end - self.loop_start)

        self.embed = self.projs["text.embed"]
        self.lm_head = self.projs["lm_head"]
        self.tok_norm = self._vec("token_embd_norm.weight")
        self.out_norm = self._vec("output_norm.weight")
        self.out_res_q = self._vec("output_res_query.weight")

        self.layers = []
        for l in range(self.L):
            gp = f"blk.{l}."
            tp = f"text.layers.{l}."
            d = {
                "is_swa": self.is_swa[l],
                "q": self.projs[tp + "attention.q"],
                "k": self.projs[tp + "attention.k"],
                "v": self.projs[tp + "attention.v"],
                "gate": self.projs[tp + "attention.gate"],
                "rel": self.projs[tp + "attention.rel"],
                "out": self.projs[tp + "attention.output"],
                "gate_up": self.projs[tp + "moe.experts.0.gate"],
                "down": self.projs[tp + "moe.experts.0.down"],
                "q_clip": self._vec(gp + "attn_q_clip.weight").reshape(self.heads, self.hd),
                "rel_clip": self._vec(gp + "attn_rel_clip.weight").reshape(self.heads, self.d_rel),
                "rel_bias": np.pad(self._vec(gp + "attn_rel_bias.weight").reshape(-1, self.d_rel), ((0, 1), (0, 0))),
                "sink_proj": self._vec(gp + "attn_sink_proj.weight").reshape(self.heads, self.H),
                "k_conv": self._vec(gp + "attn_k_conv.weight").reshape(self.kv_heads * self.hd, self.n_conv),
                "v_conv": self._vec(gp + "attn_v_conv.weight").reshape(self.kv_heads * self.hd, self.n_conv),
                "attn_post_conv": self._vec(gp + "attn_post_conv.weight").reshape(self.H, self.n_conv),
                "ffn_post_conv": self._vec(gp + "ffn_post_conv.weight").reshape(self.H, self.n_conv),
                "ffn_norm": self._vec(gp + "ffn_norm.weight"),
                "ffn_res_q": self._vec(gp + "ffn_res_query.weight"),
                "router": self._vec(gp + "ffn_gate_inp.weight").reshape(self.experts, self.H),
                "exp_bias": self._vec(gp + "exp_probs_b.bias"),
            }
            if l > 0:
                rq = self._vec(gp + "attn_res_query.weight")
                d["attn_res_q"] = rq.reshape(-1, self.H)
            if self.is_swa[l]:
                d["attn_norm"] = self._vec(gp + "attn_norm.weight")
            else:
                d["q_norm"] = self._vec(gp + "attn_q_inp_norm.weight")
                d["k_norm"] = self._vec(gp + "attn_k_inp_norm.weight")
                d["v_norm"] = self._vec(gp + "attn_v_inp_norm.weight")
                d["k_conv_proj"] = self._vec(gp + "attn_k_conv_proj.weight").reshape(self.kv_heads * self.n_conv, self.H)
                d["v_conv_proj"] = self._vec(gp + "attn_v_conv_proj.weight").reshape(self.kv_heads * self.n_conv, self.H)
            if self.loop_start <= l < self.loop_end:
                d["loop_msg_q"] = self._vec(gp + "loop_msg_query.weight").reshape(4, self.H)
                ctrls = []
                for cname in ("q", "k", "v", "ffn"):
                    ctrls.append((
                        self._vec(gp + f"loop_{cname}_ctrl_down.weight").reshape(-1, 2 * self.H),
                        self._vec(gp + f"loop_{cname}_ctrl_gain.weight").reshape(self.H, -1),
                        self._vec(gp + f"loop_{cname}_ctrl_forget.weight").reshape(self.H, -1),
                    ))
                d["ctrls"] = ctrls
            self.layers.append(d)

        self.reset()

    def _vec(self, name):
        e = self.g.storage[name]
        return self.g.bf16(name) if e["type"] == 30 else self.g.f32(name)

    def reset(self):
        self.pos = 0
        self.k_cache = [None] * self.n_slots
        self.v_cache = [None] * self.n_slots
        self.conv_k = [np.zeros((self.n_conv - 1, self.kv_heads * self.hd), dtype=np.float64) for _ in range(self.n_slots)]
        self.conv_v = [np.zeros((self.n_conv - 1, self.kv_heads * self.hd), dtype=np.float64) for _ in range(self.n_slots)]
        self.conv_ao = [np.zeros((self.n_conv - 1, self.H), dtype=np.float64) for _ in range(self.n_slots)]
        self.conv_fo = [np.zeros((self.n_conv - 1, self.H), dtype=np.float64) for _ in range(self.n_slots)]

    def _convolve(self, cur, w, ring, dyn=None):
        # cur: [C], w: [C, n_conv], ring: [n_conv - 1, C], dyn: [n_heads, n_conv] or None
        hist = np.concatenate([ring, cur[None, :]], axis=0)  # [n_conv, C]
        ring[:] = hist[1:]
        # ggml_ssm_conv: sum_{lag=0..n_conv-1} hist[lag] * w[:, lag]
        out = np.sum(hist.T * w, axis=1)
        if dyn is not None:
            # dyn: [n_heads, n_conv], tap at lag multiplies hist[n_conv - 1 - lag]
            c_per_h = cur.shape[0] // dyn.shape[0]
            for lag in range(self.n_conv):
                win = hist[self.n_conv - 1 - lag].reshape(dyn.shape[0], c_per_h)
                out += (win * dyn[:, lag:lag + 1]).reshape(-1)
        denom = np.sqrt(float((2 if dyn is not None else 1) * self.n_conv + 1))
        return (cur + out) / denom

    def _control(self, cur, msg, ctrl):
        down, gain_w, forget_w = ctrl
        gate_in = np.concatenate([rms_norm(cur, eps=self.eps), rms_norm(msg, eps=self.eps)])
        h = down @ gate_in
        gain = np.tanh(gain_w @ h)
        forget = np.tanh(forget_w @ h)
        return (1.0 - forget) * cur + gain * msg

    def _run_layer(self, slot, phys, cur, blocks, tau, messages=None):
        ly = self.layers[phys]
        inp_sa = cur
        if "attn_res_q" in ly:
            mixed = mix(blocks, cur, ly["attn_res_q"], self.H)
            if ly["is_swa"]:
                inputs = [mixed[0].copy(), mixed[0].copy(), mixed[0].copy()]
            else:
                inputs = [mixed[0], mixed[1], mixed[2]]
        else:
            inputs = [cur, cur, cur]

        if messages is not None:
            for j in range(3):
                inputs[j] = self._control(inputs[j], messages[j], ly["ctrls"][j])

        if ly["is_swa"]:
            if messages is not None:
                normed = [rms_norm(inputs[j], ly["attn_norm"], self.eps) for j in range(3)]
            else:
                n0 = rms_norm(inputs[0], ly["attn_norm"], self.eps)
                normed = [n0, n0, n0]
        else:
            normed = [
                rms_norm(inputs[0], ly["q_norm"], self.eps),
                rms_norm(inputs[1], ly["k_norm"], self.eps),
                rms_norm(inputs[2], ly["v_norm"], self.eps),
            ]

        q_raw = ly["q"].apply(normed[0], 0, ly["q"].n, self.mode).reshape(self.heads, self.hd)
        k_proj = ly["k"].apply(normed[1], 0, ly["k"].n, self.mode)
        v_proj = ly["v"].apply(normed[2], 0, ly["v"].n, self.mode)
        r_raw = ly["rel"].apply(normed[0], 0, ly["rel"].n, self.mode).reshape(self.heads, self.d_rel)

        k_dyn = None if ly["is_swa"] else (ly["k_conv_proj"] @ normed[1]).reshape(self.kv_heads, self.n_conv)
        v_dyn = None if ly["is_swa"] else (ly["v_conv_proj"] @ normed[2]).reshape(self.kv_heads, self.n_conv)
        k_conv = self._convolve(k_proj, ly["k_conv"], self.conv_k[slot], k_dyn)
        v_conv = self._convolve(v_proj, ly["v_conv"], self.conv_v[slot], v_dyn)

        q = clip_l2(q_raw, ly["q_clip"], self.qk_clip)
        k = clip_l2(k_conv.reshape(self.kv_heads, self.hd), None, self.qk_clip)
        v = rms_norm(v_conv.reshape(self.kv_heads, self.hd), None, self.eps)
        r = clip_l2(r_raw, ly["rel_clip"], self.rel_clip)
        if not ly["is_swa"]:
            q = q * tau
            r = r * tau

        if self.k_cache[slot] is None:
            self.k_cache[slot] = k[None, :, :]
            self.v_cache[slot] = v[None, :, :]
        else:
            self.k_cache[slot] = np.concatenate([self.k_cache[slot], k[None, :, :]], axis=0)
            self.v_cache[slot] = np.concatenate([self.v_cache[slot], v[None, :, :]], axis=0)

        sinks = ly["sink_proj"] @ normed[0]  # [heads]
        pos = self.pos
        p0 = max(0, pos + 1 - self.swa) if ly["is_swa"] else 0
        extent = self.swa if ly["is_swa"] else self.rel_extent
        ks = self.k_cache[slot][p0:pos + 1]  # [T_kv, kv_heads, hd]
        vs = self.v_cache[slot][p0:pos + 1]
        dists = pos - np.arange(p0, pos + 1)
        b_idxs = np.where((dists >= 0) & (dists < extent), dists, extent)
        rel_tbl = ly["rel_bias"][b_idxs]  # [T_kv, d_rel]

        g_ratio = self.heads // self.kv_heads
        attn_out = np.empty((self.heads, self.hd), dtype=np.float64)
        scale_qk = 1.0 / np.sqrt(float(self.hd))
        for h in range(self.heads):
            kvh = h // g_ratio
            logits = (ks[:, kvh, :] @ q[h]) * scale_qk + (rel_tbl @ r[h]) - sinks[h]
            m = max(0.0, float(np.max(logits)))
            exps = np.exp(logits - m)
            denom = np.exp(-m) + np.sum(exps)
            attn_out[h] = (exps / denom) @ vs[:, kvh, :]

        attn_gate = sigmoid(ly["gate"].apply(normed[0], 0, ly["gate"].n, self.mode))
        attn_gated = attn_out.reshape(-1) * attn_gate
        attn_proj = ly["out"].apply(attn_gated, 0, ly["out"].n, self.mode)
        cur = self._convolve(attn_proj, ly["attn_post_conv"], self.conv_ao[slot])

        if phys % self.block_sz == 0:
            blocks.append(inp_sa)
        else:
            cur = inp_sa + cur
        ffn_inp = cur

        cur = mix(blocks, cur, ly["ffn_res_q"], self.H)
        if messages is not None:
            cur = self._control(cur, messages[3], ly["ctrls"][3])
        cur = rms_norm(cur, ly["ffn_norm"], self.eps)

        # Router + SiTU MoE
        r_logits = ly["router"] @ cur
        r_probs = sigmoid(r_logits)
        sel_scores = r_probs + ly["exp_bias"]
        top_idx = np.argsort(-sel_scores, kind="stable")[:self.top_k]
        w_top = r_probs[top_idx]
        w_top = (w_top / (np.sum(w_top) + 1e-20)) * self.route_scale

        moe_acc = np.zeros(self.H, dtype=np.float64)
        gu_rows = 2 * self.ff_exp
        for rank, ex in enumerate(top_idx):
            gu = ly["gate_up"].apply(cur, ex * gu_rows, (ex + 1) * gu_rows, self.mode)
            g_part, u_part = gu[:self.ff_exp], gu[self.ff_exp:]
            act = (self.situ_beta * np.tanh(g_part / self.situ_beta) * sigmoid(g_part)) * (
                self.situ_lb * np.tanh(u_part / self.situ_lb)
            )
            dn = ly["down"].apply(act, ex * self.H, (ex + 1) * self.H, self.mode)
            moe_acc += w_top[rank] * dn

        ffn_out = self._convolve(moe_acc, ly["ffn_post_conv"], self.conv_fo[slot])
        return ffn_inp + ffn_out

    def step(self, token_id, trace=None):
        e_row = self.embed.rows(token_id, token_id + 1)[0].astype(np.float64) * self.embed.scale_out[token_id]
        cur = rms_norm(e_row, self.tok_norm, self.eps)
        tau = 1.0 + self.log_alpha * np.log(max(1.0, float(self.pos + 1) / float(self.log_floor)))
        blocks = []

        for il in range(self.loop_start):
            cur = self._run_layer(il, il, cur, blocks, tau)
            if trace is not None:
                trace.append(cur.copy())

        prelude = cur
        prelude_blocks = list(blocks)
        for ps in range(self.loop_passes):
            bank = None
            bank_out = None
            if ps > 0:
                bank = blocks[len(prelude_blocks) + 1:]
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)
            for ip in range(self.loop_start, self.loop_end):
                slot = ip if ps == 0 else self.L + (ps - 1) * (self.loop_end - self.loop_start) + (ip - self.loop_start)
                msgs = None if ps == 0 else mix(bank, bank_out, self.layers[ip]["loop_msg_q"], self.H)
                cur = self._run_layer(slot, ip, cur, blocks, tau, msgs)
                if trace is not None:
                    trace.append(cur.copy())

        for il in range(self.loop_end, self.L):
            cur = self._run_layer(il, il, cur, blocks, tau)
            if trace is not None:
                trace.append(cur.copy())

        cur = mix(blocks, cur, self.out_res_q, self.H)
        cur = rms_norm(cur, self.out_norm, self.eps)
        logits = self.lm_head.apply(cur, 0, self.unpadded_vocab, self.mode)
        if self.logit_cap > 0:
            logits = self.logit_cap * np.tanh(logits / self.logit_cap)
        self.pos += 1
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mode", default="a8", choices=("a8", "float"))
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--trace", default="")
    args = ap.parse_args()

    m = InklingModel(args.model, args.mode)
    ids = [int(x) for x in args.ids.split(",") if x]
    traces = []
    logits = None
    for i, tok in enumerate(ids):
        tr = [] if (args.trace and i == len(ids) - 1) else None
        logits = m.step(tok, tr)
        if tr is not None:
            traces = tr
    if args.trace and traces:
        np.save(args.trace, np.stack(traces, axis=0).astype(np.float32))
    out = []
    for _ in range(args.gen):
        nxt = int(np.argmax(logits))
        out.append(nxt)
        logits = m.step(nxt)
    print(",".join(map(str, out)))


if __name__ == "__main__":
    main()

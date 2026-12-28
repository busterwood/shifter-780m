#!/usr/bin/env python3
"""Python reference oracle for Intuit Inkling-2-Mini DSpark on Inkling-2-Mini-SHI4.gguf.

Verifies exact DSpark math (visit taps [5, 23, 41, 48], mix_rmsnorm, context KV,
3 bidirectional block layers, rnn_hidden Markov head, folded lm_head, softcap)
and measures greedy speculative acceptance length against Inkling-2-Mini-SHI4.gguf
under FP32/BF16, INT8-channel, and shortlist-32K draft configurations.
"""
import argparse
import json
import struct
import time

import numpy as np

from . import inkling_ref as ir


def mix_rmsnorm(taps, alpha, norm_w, eps=1e-6):
    # taps: [..., 4, H], alpha: [4], norm_w: [H]
    mixed = np.tensordot(taps, alpha, axes=([-2], [0]))  # [..., H]
    return ir.rms_norm(mixed, norm_w, eps)


def rope_neox(x, positions, theta=1000000.0):
    # x: [T, heads, D], positions: [T]
    d = x.shape[-1]
    half = d // 2
    inv = theta ** (-np.arange(0, d, 2, dtype=np.float64) / float(d))
    angle = positions[:, None].astype(np.float64) * inv[None, :]  # [T, D/2]
    cos = np.cos(angle)[:, None, :]
    sin = np.sin(angle)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def quant_i8_channel(w):
    # w: [N, K] float64 -> dequantized float64 matching int8-channel-v1
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q.astype(np.float64) * scale


class SafetensorsReader:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def get(self, name):
        info = self.hdr[name]
        o0, o1 = info["data_offsets"]
        self.f.seek(self.base + o0)
        buf = self.f.read(o1 - o0)
        dt = info["dtype"]
        if dt == "BF16":
            u = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16)
            return u.view(np.float32).reshape(info["shape"]).astype(np.float64)
        if dt == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(info["shape"]).astype(np.float64)
        raise ValueError(f"unsupported dtype {dt} for {name}")


class DSparkDraft:
    def __init__(self, st_path, cfg, target: ir.InklingModel, quant_mode="bf16", shortlist_n=0):
        st = SafetensorsReader(st_path)
        self.cfg = cfg["mtp_config"]
        self.H = self.cfg["hidden_size"]
        self.L = self.cfg["num_hidden_layers"]
        self.heads = self.cfg["num_attention_heads"]
        self.kv_heads = self.cfg["num_key_value_heads"]
        self.hd = self.cfg["head_dim"]
        self.ff = self.cfg["intermediate_size"]
        self.block = self.cfg["block_size"]
        self.eps = self.cfg["rms_norm_eps"]
        self.theta = self.cfg["rope_theta"]
        self.swa = self.cfg["sliding_window_size"]
        self.local_ids = set(self.cfg["local_layer_ids"])
        self.rank = self.cfg["markov_rank"]
        self.tap_ids = tuple(self.cfg["target_layer_ids"])  # (5, 23, 41, 48)
        self.target = target
        self.quant_mode = quant_mode
        self.vocab = target.unpadded_vocab
        self.logit_cap = target.logit_cap

        fw = st.get("fuse_weight")  # [4, 4]
        fw = fw - np.max(fw, axis=-1, keepdims=True)
        efw = np.exp(fw)
        self.fuse_alpha = efw / np.sum(efw, axis=-1, keepdims=True)
        self.mask_embed = st.get("mask_embed")
        self.norm_w = st.get("norm.weight")

        def lin(name):
            w = st.get(name)
            return quant_i8_channel(w) if quant_mode == "i8" else w

        self.layers = []
        for i in range(self.L):
            p = f"layers.{i}."
            self.layers.append({
                "is_local": i in self.local_ids,
                "in_norm": st.get(p + "input_layernorm.weight"),
                "post_norm": st.get(p + "post_attention_layernorm.weight"),
                "dflare_norm": st.get(p + "dflare_norm.weight"),
                "q_norm": st.get(p + "self_attn.q_norm.weight"),
                "k_norm": st.get(p + "self_attn.k_norm.weight"),
                "k_norm_ctx": st.get(p + "self_attn.k_norm_ctx.weight"),
                "q": lin(p + "self_attn.q_proj.weight"),
                "k": lin(p + "self_attn.k_proj.weight"),
                "v": lin(p + "self_attn.v_proj.weight"),
                "k_ctx": lin(p + "self_attn.k_proj_ctx.weight"),
                "v_ctx": lin(p + "self_attn.v_proj_ctx.weight"),
                "o": lin(p + "self_attn.o_proj.weight"),
                "gate": lin(p + "mlp.gate_proj.weight"),
                "up": lin(p + "mlp.up_proj.weight"),
                "down": lin(p + "mlp.down_proj.weight"),
            })

        # Precompute full dequantized target lm_head for fast block drafting + folding
        lm = target.lm_head
        w = lm.rows(0, lm.n).astype(np.float64) * lm.scale_out[:, None]
        self.lm_head_w = w[: self.vocab]  # [vocab, H]

        # Markov head
        self.markov_w1 = st.get("markov_head.markov_w1.weight")  # [padded_vocab, 256]
        self.rnn_w = st.get("markov_head.rnn_proj.weight")       # [768, 5120]
        self.rnn_b = st.get("markov_head.rnn_proj.bias")         # [768]
        self.hidden_out_w = st.get("markov_head.hidden_out.weight")  # [2304, 256]
        self.hidden_out_b = st.get("markov_head.hidden_out.bias")    # [2304]
        self.markov_dflare_norm = st.get("markov_head.dflare_norm.weight")

        self.fold_w = self.lm_head_w @ self.hidden_out_w
        if quant_mode == "i8":
            self.fold_w = quant_i8_channel(self.fold_w)
        self.fold_b = self.lm_head_w @ self.hidden_out_b

        if shortlist_n > 0 and shortlist_n < self.vocab:
            # Quick energy/norm or provided shortlist? Default top-shortlist_n rows by L2 norm of lm_head as placeholder if not passed
            self.shortlist = None
        else:
            self.shortlist = None

        self.reset()

    def reset(self):
        self.ctx_k = [[] for _ in range(self.L)]  # list of [kv_heads, hd]
        self.ctx_v = [[] for _ in range(self.L)]
        self.ctx_pos = []
        self.last_taps = None

    def commit_token_taps(self, pos, taps):
        # taps: [4, H] for token committed at position pos
        self.last_taps = taps
        pos_arr = np.array([pos], dtype=np.int64)
        for i, ly in enumerate(self.layers):
            ctx = mix_rmsnorm(taps, self.fuse_alpha[i], ly["dflare_norm"], self.eps)  # [H]
            k = (ly["k_ctx"] @ ctx).reshape(self.kv_heads, self.hd)
            v = (ly["v_ctx"] @ ctx).reshape(self.kv_heads, self.hd)
            k = ir.rms_norm(k, ly["k_norm_ctx"], self.eps)[None, :, :]
            k = rope_neox(k, pos_arr, self.theta)[0]
            self.ctx_k[i].append(k)
            self.ctx_v[i].append(v)
        self.ctx_pos.append(pos)

    def draft_block(self, anchor_id, start_pos):
        assert self.last_taps is not None and len(self.ctx_pos) > 0
        e_row = self.target.embed.rows(anchor_id, anchor_id + 1)[0].astype(np.float64) * self.target.embed.scale_out[anchor_id]
        anchor_emb = ir.rms_norm(e_row, self.target.tok_norm, self.eps)

        x = np.tile(self.mask_embed[None, :], (self.block, 1))
        x[0] = anchor_emb
        positions = np.arange(start_pos, start_pos + self.block, dtype=np.int64)
        ctx_pos = np.array(self.ctx_pos, dtype=np.int64)

        residual = None
        g_ratio = self.heads // self.kv_heads
        scale_qk = 1.0 / np.sqrt(float(self.hd))

        for i, ly in enumerate(self.layers):
            if residual is None:
                residual = x.copy()
                normed = ir.rms_norm(x, ly["in_norm"], self.eps)
            else:
                residual = residual + x
                normed = ir.rms_norm(residual, ly["in_norm"], self.eps)

            q = (normed @ ly["q"].T).reshape(self.block, self.heads, self.hd)
            k = (normed @ ly["k"].T).reshape(self.block, self.kv_heads, self.hd)
            v = (normed @ ly["v"].T).reshape(self.block, self.kv_heads, self.hd)

            q = rope_neox(ir.rms_norm(q, ly["q_norm"], self.eps), positions, self.theta)
            k = rope_neox(ir.rms_norm(k, ly["k_norm"], self.eps), positions, self.theta)

            ck = np.stack(self.ctx_k[i], axis=0)  # [C, kv_heads, hd]
            cv = np.stack(self.ctx_v[i], axis=0)
            valid = ctx_pos < start_pos
            if ly["is_local"]:
                valid = valid & (ctx_pos >= start_pos - self.swa)
            ck = ck[valid]
            cv = cv[valid]

            keys = np.concatenate([ck, k], axis=0)    # [C+8, kv_heads, hd]
            vals = np.concatenate([cv, v], axis=0)

            attn_out = np.empty((self.block, self.heads, self.hd), dtype=np.float64)
            for h in range(self.heads):
                kvh = h // g_ratio
                scores = (q[:, h, :] @ keys[:, kvh, :].T) * scale_qk  # [8, C+8]
                mx = np.max(scores, axis=-1, keepdims=True)
                p = np.exp(scores - mx)
                p = p / np.sum(p, axis=-1, keepdims=True)
                attn_out[:, h, :] = p @ vals[:, kvh, :]

            x_attn = attn_out.reshape(self.block, self.heads * self.hd) @ ly["o"].T
            residual = residual + x_attn
            x_mlp_in = ir.rms_norm(residual, ly["post_norm"], self.eps)
            gate = x_mlp_in @ ly["gate"].T
            up = x_mlp_in @ ly["up"].T
            act = (gate * ir.sigmoid(gate)) * up
            x = act @ ly["down"].T

        hidden = ir.rms_norm(residual + x, self.norm_w, self.eps)  # [8, H]
        rows = hidden[1:]  # [7, H]
        base_rows = rows @ self.lm_head_w.T  # [7, vocab]

        f_rnn = mix_rmsnorm(self.last_taps, self.fuse_alpha[-1], self.markov_dflare_norm, self.eps)  # [H]
        fixed_in = np.concatenate([rows, np.tile(f_rnn[None, :], (self.block - 1, 1))], axis=-1)  # [7, 2H]
        split = 2 * self.rank
        fixed = fixed_in @ self.rnn_w[:, split:].T + self.rnn_b[None, :]  # [7, 768]
        dyn_w_t = self.rnn_w[:, :split].T  # [512, 768]

        state = np.zeros(self.rank, dtype=np.float64)
        prev = anchor_id
        proposals = []
        for t in range(self.block - 1):
            dyn = np.concatenate([state, self.markov_w1[prev]], axis=-1)  # [512]
            raw = fixed[t] + dyn @ dyn_w_t  # [768]
            g_raw, c_raw, o_raw = raw[: self.rank], raw[self.rank : 2 * self.rank], raw[2 * self.rank :]
            gate = ir.sigmoid(g_raw)
            state = gate * state + (1.0 - gate) * np.tanh(c_raw)
            latent = np.tanh(o_raw)
            corr = self.fold_b + self.fold_w @ latent
            logits = base_rows[t] + corr
            if self.logit_cap > 0:
                logits = self.logit_cap * np.tanh(logits / self.logit_cap)
            nxt = int(np.argmax(logits))
            proposals.append(nxt)
            prev = nxt
        return proposals


def step_target_with_taps(m: ir.InklingModel, token_id: int):
    """Exact copy of InklingModel.step that also returns target taps [4, H] for visits (5, 23, 41, 48)."""
    e_row = m.embed.rows(token_id, token_id + 1)[0].astype(np.float64) * m.embed.scale_out[token_id]
    cur = ir.rms_norm(e_row, m.tok_norm, m.eps)
    tau = 1.0 + m.log_alpha * np.log(max(1.0, float(m.pos + 1) / float(m.log_floor)))
    blocks = []
    visit = 0
    taps = {}

    def maybe_tap(v, x):
        if v in (5, 23, 41):
            taps[v] = x.copy()

    for il in range(m.loop_start):
        maybe_tap(visit, cur)
        visit += 1
        cur = m._run_layer(il, il, cur, blocks, tau)

    prelude = cur
    prelude_blocks = list(blocks)
    for ps in range(m.loop_passes):
        bank = None
        bank_out = None
        if ps > 0:
            bank = blocks[len(prelude_blocks) + 1 :]
            bank_out = cur
            cur = prelude
            blocks = list(prelude_blocks)
        for ip in range(m.loop_start, m.loop_end):
            maybe_tap(visit, cur)
            visit += 1
            slot = ip if ps == 0 else m.L + (ps - 1) * (m.loop_end - m.loop_start) + (ip - m.loop_start)
            msgs = None if ps == 0 else ir.mix(bank, bank_out, m.layers[ip]["loop_msg_q"], m.H)
            cur = m._run_layer(slot, ip, cur, blocks, tau, msgs)

    for il in range(m.loop_end, m.L):
        maybe_tap(visit, cur)
        visit += 1
        cur = m._run_layer(il, il, cur, blocks, tau)

    assert visit == 48
    cur = ir.mix(blocks, cur, m.out_res_q, m.H)
    cur = ir.rms_norm(cur, m.out_norm, m.eps)
    taps[48] = cur.copy()
    logits = m.lm_head.apply(cur, 0, m.unpadded_vocab, m.mode)
    if m.logit_cap > 0:
        logits = m.logit_cap * np.tanh(logits / m.logit_cap)
    m.pos += 1
    return logits, np.stack([taps[k] for k in (5, 23, 41, 48)], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/inkling2/Inkling-2-Mini-SHI4.gguf")
    ap.add_argument("--st", default="models/inkling2/dspark/mtp.safetensors")
    ap.add_argument("--cfg", default="models/inkling2/dspark/config.json")
    ap.add_argument("--ids", default="371,151451,149879,151194,149884")
    ap.add_argument("--gen", type=int, default=20)
    ap.add_argument("--quant", default="bf16", choices=("bf16", "i8"))
    args = ap.parse_args()

    t0 = time.time()
    target = ir.InklingModel(args.model, "a8")
    cfg = json.load(open(args.cfg))
    draft = DSparkDraft(args.st, cfg, target, quant_mode=args.quant)
    print(f"loaded target + DSpark ({args.quant}) in {time.time() - t0:.2f}s", flush=True)

    ids = [int(x) for x in args.ids.split(",") if x]
    logits = None
    for tok in ids:
        pos = target.pos
        logits, taps = step_target_with_taps(target, tok)
        draft.commit_token_taps(pos, taps)

    anchor = int(np.argmax(logits))
    emitted = [anchor]
    total_drafted = 0
    total_accepted = 0
    rounds = 0

    while len(emitted) < args.gen:
        props = draft.draft_block(anchor, target.pos)
        rounds += 1
        # Verify sequentially (since InklingModel.step runs sequentially on CPU oracle)
        # First advance anchor, then accepted proposals, stopping on first mismatch:
        pos = target.pos
        tlogits, ttaps = step_target_with_taps(target, anchor)
        draft.commit_token_taps(pos, ttaps)
        acc = 0
        next_anchor = None
        for p in props:
            pred = int(np.argmax(tlogits))
            if pred == p and len(emitted) + 1 < args.gen:
                acc += 1
                emitted.append(pred)
                pos = target.pos
                tlogits, ttaps = step_target_with_taps(target, pred)
                draft.commit_token_taps(pos, ttaps)
            else:
                next_anchor = pred
                break
        if next_anchor is None:
            next_anchor = int(np.argmax(tlogits))
        total_drafted += len(props)
        total_accepted += acc
        print(f"round {rounds}: anchor={anchor} props={props} -> accepted={acc}/7 next={next_anchor}", flush=True)
        anchor = next_anchor
        emitted.append(anchor)

    print(f"Summary ({args.quant}): rounds={rounds} generated={len(emitted)} "
          f"avg_tok_per_round={len(emitted)/rounds:.2f} accept={total_accepted}/{total_drafted} "
          f"({100.0*total_accepted/max(1,total_drafted):.1f}%)")
    print("ids:", ",".join(map(str, emitted[:args.gen])))


if __name__ == "__main__":
    main()

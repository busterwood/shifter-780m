#!/usr/bin/env python3
"""Pack intuit/Inkling-2-Mini-dspark (mtp.safetensors) into a compact GGUF v3 draft checkpoint.

Quantizes dense layer projections and pre-folded Markov logits to Shifter's
int8-channel format (I8 weights + BF16 per-row output scale) for fast GPU inference.
"""
import argparse
import glob
import json
import os
import struct
import time

import numpy as np

from shifter_serve import sqref

GGML_F32 = 0
GGML_I8 = 24
GGML_BF16 = 30
ALIGN = 32


def f32_to_bf16_u16(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)


def quant_i8_rowwise(w_f64):
    # w_f64: [N, K] float64 -> (int8 [N, K], uint16 [N] bf16 scale)
    amax = np.max(np.abs(w_f64), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    # Match BF16 scale precision when computing codes so codes*scale is optimal
    scale_u16 = f32_to_bf16_u16(scale)
    scale_f64 = (scale_u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    q = np.clip(np.rint(w_f64 / scale_f64[:, None]), -127, 127).astype(np.int8)
    return q, scale_u16


class SafetensorsReader:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def get_f64(self, name):
        info = self.hdr[name]
        o0, o1 = info["data_offsets"]
        self.f.seek(self.base + o0)
        buf = self.f.read(o1 - o0)
        dt = info["dtype"]
        if dt == "BF16":
            u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(info["shape"]).astype(np.float64)
        if dt == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(info["shape"]).astype(np.float64)
        raise ValueError(f"unsupported dtype {dt}")


def build_shortlist(tok_path, unpadded_vocab, limit=65536):
    from collections import Counter
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    tok.no_padding()
    tok.no_truncation()
    added = sorted({int(i) for i in tok.get_added_tokens_decoder() if int(i) < unpadded_vocab}
                   | {int(i) for i in range(min(512, unpadded_vocab))})
    counts = Counter()
    patterns = [
        "src/**/*.cpp", "src/**/*.hpp", "src/shaders/*.comp", "shifter_tools/*.py",
        "models/inkling2/*.py", "models/inkling2/*.md", "*.md",
    ]
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat, recursive=True)))
    for fn in files:
        try:
            txt = open(fn, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for start in range(0, len(txt), 16384):
            counts.update(tok.encode(txt[start:start + 16384], add_special_tokens=False).ids)

    seen = set(added)
    ordered = list(added)
    for tid, _ in counts.most_common():
        if tid < unpadded_vocab and tid not in seen:
            seen.add(tid)
            ordered.append(tid)
            if len(ordered) >= limit:
                break
    # Fill remaining slots from BPE vocab tokens (English/code blocks tend to be clustered; scan in id order)
    for tid in range(unpadded_vocab):
        if len(ordered) >= limit:
            break
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    return ordered[:limit]


def put_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_gguf(out_path, meta_kv, tensors):
    # tensors: list of (name, ggml_type, shape_tuple, numpy_array)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta_kv)))
        for k, v in meta_kv:
            put_str(f, k)
            if isinstance(v, str):
                f.write(struct.pack("<I", 8))
                put_str(f, v)
            elif isinstance(v, int):
                f.write(struct.pack("<II", 4, v))
            else:
                raise ValueError(f"unsupported meta type for {k}")

        offset = 0
        for name, gt, shape, arr in tensors:
            put_str(f, name)
            rank = len(shape)
            f.write(struct.pack("<I", rank))
            # GGUF ne[0] is fastest-varying (innermost = shape[-1])
            for d in reversed(shape):
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", gt, offset))
            nbytes = arr.nbytes
            offset += (nbytes + ALIGN - 1) // ALIGN * ALIGN

        pos = f.tell()
        pad = (ALIGN - (pos % ALIGN)) % ALIGN
        if pad:
            f.write(b"\x00" * pad)

        for name, gt, shape, arr in tensors:
            raw = np.ascontiguousarray(arr).tobytes()
            f.write(raw)
            rpad = (ALIGN - (len(raw) % ALIGN)) % ALIGN
            if rpad:
                f.write(b"\x00" * rpad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/inkling2/Inkling-2-Mini-SHI4.gguf")
    ap.add_argument("--st", default="models/inkling2/dspark/mtp.safetensors")
    ap.add_argument("--cfg", default="models/inkling2/dspark/config.json")
    ap.add_argument("--tok", default="models/inkling2/tokenizer.json")
    ap.add_argument("--out", default="models/inkling2/Inkling-2-Mini-DSpark.gguf")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.load(open(args.cfg))
    mc = cfg["mtp_config"]
    tc = cfg["text_config"]
    unpadded_vocab = int(tc.get("unpadded_vocab_size", tc["vocab_size"]))
    st = SafetensorsReader(args.st)

    print("Loading target lm_head for Markov folding...", flush=True)
    g = sqref.Gguf(args.model)
    lm_wdef = next(w for w in g.map["weights"] if w["name"] == "lm_head")
    lm_p = sqref.Projection(g, lm_wdef)
    lm_head_f64 = lm_p.rows(0, unpadded_vocab).astype(np.float64) * lm_p.scale_out[:unpadded_vocab, None]

    tensors = []
    tmeta = {}

    def add_f32(name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, GGML_F32, a.shape, a))
        tmeta[name] = {"dtype": "f32", "shape": list(a.shape)}

    def add_bf16(name, arr):
        u16 = f32_to_bf16_u16(arr)
        tensors.append((name, GGML_BF16, u16.shape, u16))
        tmeta[name] = {"dtype": "bf16", "shape": list(u16.shape)}

    def add_i8(name, arr_f64):
        q, sc = quant_i8_rowwise(arr_f64)
        wn = name + ".weight"
        sn = name + ".scale"
        tensors.append((wn, GGML_I8, q.shape, q))
        tensors.append((sn, GGML_BF16, sc.shape, sc))
        tmeta[wn] = {"dtype": "i8", "shape": list(q.shape), "scale": sn}
        tmeta[sn] = {"dtype": "bf16", "shape": list(sc.shape)}

    # Fuse alpha (softmaxed in fp64)
    fw = st.get_f64("fuse_weight")
    fw -= np.max(fw, axis=-1, keepdims=True)
    efw = np.exp(fw)
    add_f32("fuse_alpha", efw / np.sum(efw, axis=-1, keepdims=True))
    add_f32("mask_embed", st.get_f64("mask_embed"))
    add_f32("norm.weight", st.get_f64("norm.weight"))

    # Markov head
    add_f32("markov.dflare_norm", st.get_f64("markov_head.dflare_norm.weight"))
    rnn_w = st.get_f64("markov_head.rnn_proj.weight")  # [768, 5120]
    add_bf16("markov.rnn_dyn", rnn_w[:, :512])           # [768, 512]
    add_bf16("markov.rnn_ctx", rnn_w[:, 512:])           # [768, 4608]
    add_f32("markov.rnn_bias", st.get_f64("markov_head.rnn_proj.bias"))
    add_bf16("markov.w1", st.get_f64("markov_head.markov_w1.weight")[:unpadded_vocab])

    hidden_out_w = st.get_f64("markov_head.hidden_out.weight")  # [2304, 256]
    hidden_out_b = st.get_f64("markov_head.hidden_out.bias")    # [2304]
    fold_w = lm_head_f64 @ hidden_out_w                          # [unpadded_vocab, 256]
    fold_b = lm_head_f64 @ hidden_out_b                          # [unpadded_vocab]
    add_i8("markov.fold", fold_w)
    add_f32("markov.fold_bias", fold_b)

    # Layers 0..L-1
    for i in range(mc["num_hidden_layers"]):
        sp = f"layers.{i}."
        add_f32(sp + "input_layernorm", st.get_f64(sp + "input_layernorm.weight"))
        add_f32(sp + "post_attention_layernorm", st.get_f64(sp + "post_attention_layernorm.weight"))
        add_f32(sp + "dflare_norm", st.get_f64(sp + "dflare_norm.weight"))
        add_f32(sp + "q_norm", st.get_f64(sp + "self_attn.q_norm.weight"))
        add_f32(sp + "k_norm", st.get_f64(sp + "self_attn.k_norm.weight"))
        add_f32(sp + "k_norm_ctx", st.get_f64(sp + "self_attn.k_norm_ctx.weight"))

        qkv = np.concatenate([
            st.get_f64(sp + "self_attn.q_proj.weight"),
            st.get_f64(sp + "self_attn.k_proj.weight"),
            st.get_f64(sp + "self_attn.v_proj.weight"),
        ], axis=0)
        add_i8(sp + "qkv_proj", qkv)

        kv_ctx = np.concatenate([
            st.get_f64(sp + "self_attn.k_proj_ctx.weight"),
            st.get_f64(sp + "self_attn.v_proj_ctx.weight"),
        ], axis=0)
        add_i8(sp + "kv_proj_ctx", kv_ctx)

        add_i8(sp + "o_proj", st.get_f64(sp + "self_attn.o_proj.weight"))

        gu = np.concatenate([
            st.get_f64(sp + "mlp.gate_proj.weight"),
            st.get_f64(sp + "mlp.up_proj.weight"),
        ], axis=0)
        add_i8(sp + "gate_up_proj", gu)
        add_i8(sp + "down_proj", st.get_f64(sp + "mlp.down_proj.weight"))
        print(f"Packed layer {i} in {time.time() - t0:.1f}s", flush=True)

    shortlist = build_shortlist(args.tok, unpadded_vocab, limit=65536) if os.path.exists(args.tok) else []
    if shortlist:
        sl_arr = np.ascontiguousarray(shortlist, dtype=np.uint32)
        tensors.append(("shortlist_ids", 26, sl_arr.shape, sl_arr))
        tmeta["shortlist_ids"] = {"dtype": "u32", "shape": [len(shortlist)]}

    dspark_map = {
        "config": {
            "hidden_size": mc["hidden_size"],
            "intermediate_size": mc["intermediate_size"],
            "num_hidden_layers": mc["num_hidden_layers"],
            "num_attention_heads": mc["num_attention_heads"],
            "num_key_value_heads": mc["num_key_value_heads"],
            "head_dim": mc["head_dim"],
            "block_size": mc["block_size"],
            "markov_rank": mc["markov_rank"],
            "rms_norm_eps": mc["rms_norm_eps"],
            "rope_theta": mc["rope_theta"],
            "sliding_window_size": mc["sliding_window_size"],
            "local_layer_ids": mc["local_layer_ids"],
            "target_layer_ids": mc["target_layer_ids"],
            "vocab_size": tc["vocab_size"],
            "unpadded_vocab_size": unpadded_vocab,
            "final_logit_softcapping": tc.get("final_logit_softcapping", 30.0),
        },
        "tensors": tmeta,
    }
    meta_kv = [
        ("shifter.schema", "shifter-ggml-0.1"),
        ("shifter.profile", "inkling2-dspark-0.1"),
        ("shifter.dspark_map", json.dumps(dspark_map)),
    ]
    tmp = args.out + ".tmp"
    write_gguf(tmp, meta_kv, tensors)
    os.replace(tmp, args.out)
    sz = os.path.getsize(args.out)
    print(f"Wrote {args.out}: {sz / (1024*1024):.1f} MiB ({len(tensors)} tensors) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

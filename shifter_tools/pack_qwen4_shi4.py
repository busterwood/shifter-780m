#!/usr/bin/env python3
"""Pack a Shifter SHI4+I8 checkpoint for Qwen4-35B-A3B from convert_qwen4_shi4 parts.

  pack_qwen4_shi4.py SRC_SHARD0.gguf PARTS_DIR OUT.gguf \
      [--tokenizer-dir models/qwen4/tokenizer] \
      [--mtp-proposal-from models/Qwen3.6-35B-A3B-SQ4.gguf]
"""
import argparse
import hashlib
import json
import mmap
import os
import re
import struct
import sys

ALIGN = 32
GGML_F32, GGML_F16, GGML_I8, GGML_BF16 = 0, 1, 24, 30
GGML_U8 = 25
GGML_SQ6 = 2130837510


def gguf_name(name, layers):
    m = re.fullmatch(r"(text|mtp)\.layers\.(\d+)\.moe\.experts\.0\.(gate|down)\.weight", name)
    if not m:
        return name
    layer = int(m[2]) + (layers if m[1] == "mtp" else 0)
    return f"blk.{layer}.ffn_{'gate_up' if m[3] == 'gate' else 'down'}_exps.weight"


def put_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def put_value(f, kind, v):
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if kind == 8:
        put_str(f, v)
    elif kind in scal:
        f.write(struct.pack("<" + scal[kind], v))
    else:
        raise ValueError(f"unsupported scalar kind {kind}")


def parse_gguf(mm):
    p = [24]
    magic, ver, nt, nf = struct.unpack_from("<4sIQQ", mm, 0)
    assert magic == b"GGUF" and ver == 3

    def u(fmt):
        v = struct.unpack_from("<" + fmt, mm, p[0])
        p[0] += struct.calcsize("<" + fmt)
        return v

    def s():
        n, = u("Q")
        v = bytes(mm[p[0]:p[0] + n])
        p[0] += n
        return v

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def read_val(kind):
        if kind == 8:
            return s().decode("utf-8", "replace")
        if kind == 9:
            sub, n = u("IQ")
            if sub == 8:
                return [s().decode("utf-8", "replace") for _ in range(n)]
            return list(u(f"{n}{scal[sub]}"))
        return u(scal[kind])[0]

    meta_raw = {}
    meta_vals = {}
    for _ in range(nf):
        k = s().decode("utf-8")
        kind, = u("I")
        start = p[0]
        if kind == 8:
            val = s().decode("utf-8", "replace")
            meta_raw[k] = (8, val)
            meta_vals[k] = val
        elif kind == 9:
            meta_vals[k] = read_val(9)
            meta_raw[k] = (9, bytes(mm[start:p[0]]))
        else:
            val = u(scal[kind])[0]
            meta_raw[k] = (kind, val)
            meta_vals[k] = val

    tensors = {}
    for _ in range(nt):
        name = s().decode("utf-8")
        rank, = u("I")
        ne = list(u(f"{rank}Q"))
        gt, off = u("IQ")
        tensors[name] = (ne, gt, off)
    data_start = (p[0] + 31) // 32 * 32
    return meta_raw, meta_vals, tensors, data_start


def extract_mtp_proposal(path):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        _, meta_vals, _, _ = parse_gguf(mm)
        m = json.loads(meta_vals["shifter.model_map"])
        return m.get("mtp_proposal", None)


def chunks(src, size=64 << 20):
    kind, where, n = src
    if kind == "bytes":
        yield where
    else:
        with open(where, "rb") as f:
            while True:
                b = f.read(size)
                if not b:
                    break
                yield b


def sha256_of(src):
    h = hashlib.sha256()
    for b in chunks(src):
        h.update(b)
    return h.hexdigest()


def build_config(meta_vals):
    total_blocks = int(meta_vals["qwen4exp.block_count"])
    nextn = int(meta_vals.get("qwen4exp.nextn_predict_layers", 0))
    trunk_layers = total_blocks - nextn
    interval = int(meta_vals.get("qwen4exp.full_attention_interval", 4))
    recr = meta_vals.get("qwen4exp.attention.recurrent_layers", None)
    if recr and len(recr) >= trunk_layers:
        layer_types = ["linear_attention" if recr[i] else "full_attention" for i in range(trunk_layers)]
    else:
        layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(trunk_layers)]
    head_dim = int(meta_vals["qwen4exp.attention.key_length"])
    rot_dim = int(meta_vals.get("qwen4exp.rope.dimension_count", 64))
    comp = meta_vals.get("qwen4exp.attention.compress_ratios", [4])
    kpool = next((int(x) for x in comp if x > 0), 4)
    return {
        "model_type": "qwen4_moe_text",
        "hidden_size": int(meta_vals["qwen4exp.embedding_length"]),
        "num_hidden_layers": trunk_layers,
        "vocab_size": 248320,
        "num_attention_heads": int(meta_vals["qwen4exp.attention.head_count"]),
        "num_key_value_heads": int(meta_vals["qwen4exp.attention.head_count_kv"]),
        "head_dim": head_dim,
        "rms_norm_eps": float(meta_vals["qwen4exp.attention.layer_norm_rms_epsilon"]),
        "rope_parameters": {
            "partial_rotary_factor": float(rot_dim) / float(head_dim),
            "rope_theta": float(meta_vals["qwen4exp.rope.freq_base"]),
            "mrope_section": list(meta_vals.get("qwen4exp.rope.dimension_sections", [11, 11, 10, 0]))[:3],
        },
        "linear_num_key_heads": int(meta_vals["qwen4exp.ssm.group_count"]),
        "linear_num_value_heads": int(meta_vals["qwen4exp.ssm.time_step_rank"]),
        "linear_key_head_dim": int(meta_vals["qwen4exp.ssm.state_size"]),
        "linear_value_head_dim": int(meta_vals["qwen4exp.ssm.state_size"]),
        "linear_conv_kernel_dim": int(meta_vals["qwen4exp.ssm.conv_kernel"]),
        "num_experts": int(meta_vals["qwen4exp.expert_count"]),
        "num_experts_per_tok": int(meta_vals["qwen4exp.expert_used_count"]),
        "moe_intermediate_size": int(meta_vals["qwen4exp.expert_feed_forward_length"]),
        "shared_expert_intermediate_size": int(meta_vals["qwen4exp.expert_shared_feed_forward_length"]),
        "layer_types": layer_types,
        "hc_count": int(meta_vals["qwen4exp.hyper_connection.count"]),
        "hc_lowrank": int(meta_vals["qwen4exp.hyper_connection.low_rank"]),
        "indexer_n_heads": int(meta_vals["qwen4exp.attention.indexer.head_count"]),
        "indexer_head_dim": int(meta_vals["qwen4exp.attention.indexer.key_length"]),
        "indexer_budget": int(meta_vals["qwen4exp.attention.indexer.top_k"]),
        "indexer_compress_ratio": kpool,
        "ple_layers": [int(x) for x in meta_vals.get("qwen4exp.ple.layers", [])],
        "ple_ngram_size": int(meta_vals.get("qwen4exp.ple.ngram_size", 3)),
        "ple_heads_per_ngram": int(meta_vals.get("qwen4exp.ple.heads_per_ngram", 8)),
        "ple_head_dim": int(meta_vals.get("qwen4exp.embedding_length_per_layer_input", 128)),
        "ple_conv_kernel": int(meta_vals.get("qwen4exp.ple.conv_kernel", 4)),
        "ple_eos_token_id": int(meta_vals.get("qwen4exp.ple.eos_token_id", 248044)),
        "ple_layer_multipliers": [int(x) for x in meta_vals.get("qwen4exp.ple.layer_multipliers", [])],
        "ple_head_offsets": [int(x) for x in meta_vals.get("qwen4exp.ple.head_offsets", [])],
        "ple_head_vocab_sizes": [int(x) for x in meta_vals.get("qwen4exp.ple.head_vocab_sizes", [])],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_gguf")
    ap.add_argument("parts_dir")
    ap.add_argument("out_gguf")
    ap.add_argument("--tokenizer-dir", default="models/qwen4/tokenizer")
    ap.add_argument("--mtp-proposal-from", default="models/Qwen3.6-35B-A3B-SQ4.gguf")
    args = ap.parse_args()

    with open(args.src_gguf, "rb") as sf:
        mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
        meta_raw, meta_vals, _, _ = parse_gguf(mm)
        manifest = json.load(open(os.path.join(args.parts_dir, "manifest.json")))

        cfg = build_config(meta_vals)
        if "text.output_head" in manifest:
            cfg["vocab_size"] = int(manifest["text.output_head"]["shape"][0])
        layers = cfg["num_hidden_layers"]
        has_mtp = "mtp.input_projection" in manifest

        weights = []
        parameters = {}
        plan = []  # (map_name, gguf_name, ggml_type, ne_list, src_tuple, map_shape)

        for wname, e in manifest.items():
            shape = e["shape"]
            codec = e["codec"]
            base = os.path.join(args.parts_dir, wname)
            if codec == "shi4-g8-planar-v1":
                n, k = shape
                s = len(e["segments"])
                hblk = e["hadamard_block"]
                w_map = wname + ".weight"
                w_gguf = gguf_name(w_map, layers)
                plan += [
                    (w_map, w_gguf, GGML_I8, [k // 2, n], ("file", base + ".codes", os.path.getsize(base + ".codes")), [n, k // 2]),
                    (wname + ".corr", wname + ".corr", GGML_I8, [k // 16, n], ("file", base + ".corr", os.path.getsize(base + ".corr")), [n, k // 16]),
                    (wname + ".scale_in", wname + ".scale_in", GGML_BF16, [k, s], ("file", base + ".si", os.path.getsize(base + ".si")), [s, k]),
                    (wname + ".scale_out", wname + ".scale_out", GGML_BF16, [n], ("file", base + ".so", os.path.getsize(base + ".so")), [n]),
                    (wname + ".signs", wname + ".signs", GGML_BF16, [k], ("file", base + ".signs", os.path.getsize(base + ".signs")), [k]),
                ]
                weights.append({
                    "codec": "shi4-g8-planar-v1",
                    "name": wname,
                    "shape": [n, k],
                    "core": w_map,
                    "corrections": wname + ".corr",
                    "input_scale": wname + ".scale_in",
                    "output_scale": wname + ".scale_out",
                    "signs": wname + ".signs",
                    "input_scale_segments": [{"begin": x["begin"], "end": x["end"], "scale_index": x["scale_index"]} for x in e["segments"]],
                    "rotation": {"block": hblk, "kind": "normalized_signed_hadamard", "order": "signs_then_hadamard_then_input_scale"},
                    "quantization": {
                        "bits": 4, "group": 8, "append_bits": 4, "shift_bits": 0,
                        "base_signed": True, "correction": "signed_additive",
                        "saturation": "int8", "drop_lsb_bits": 0, "layout": "planar",
                        "fit": "shifter_quant calibration-free (Vulkan VkFitter)",
                    },
                    "fit_rel_error": e["rel_error"],
                })
                parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}
            elif codec == "sq6-g8-a1s1-v1":
                n, k = shape
                hblk = e["hadamard_block"]
                plan += [
                    (wname + ".weight", wname + ".weight", GGML_SQ6, [k, n], ("file", base + ".sq6", os.path.getsize(base + ".sq6")), [n, k]),
                    (wname + ".scale_in", wname + ".scale_in", GGML_BF16, [k, 1], ("file", base + ".si", os.path.getsize(base + ".si")), [1, k]),
                    (wname + ".scale_out", wname + ".scale_out", GGML_BF16, [n], ("file", base + ".so", os.path.getsize(base + ".so")), [n]),
                    (wname + ".signs", wname + ".signs", GGML_BF16, [k], ("file", base + ".signs", os.path.getsize(base + ".signs")), [k]),
                ]
                weights.append({
                    "codec": "sq6-g8-a1s1-v1",
                    "name": wname,
                    "shape": [n, k],
                    "core": wname + ".weight",
                    "input_scale": wname + ".scale_in",
                    "output_scale": wname + ".scale_out",
                    "signs": wname + ".signs",
                    "input_scale_segments": [{"begin": 0, "end": n, "scale_index": 0}],
                    "rotation": {"block": hblk, "kind": "normalized_signed_hadamard", "order": "signs_then_hadamard_then_input_scale"},
                    "quantization": {
                        "bits": 6, "group": 8, "append_bits": 1, "shift_bits": 1,
                        "base_signed": True, "correction": "unsigned_append",
                        "order": "append_then_shift", "saturation": "none", "drop_lsb_bits": 0,
                    },
                    "fit_rel_error": e["rel_error"],
                })
                parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}
            elif codec == "int8-channel-v1":
                n, k = shape
                plan += [
                    (wname + ".weight", wname + ".weight", GGML_I8, [k, n], ("file", base + ".i8", os.path.getsize(base + ".i8")), [n, k]),
                    (wname + ".scale_in", wname + ".scale_in", GGML_BF16, [k, 1], ("file", base + ".si", os.path.getsize(base + ".si")), [1, k]),
                    (wname + ".scale_out", wname + ".scale_out", GGML_BF16, [n], ("file", base + ".so", os.path.getsize(base + ".so")), [n]),
                ]
                weights.append({
                    "codec": "int8-channel-v1",
                    "name": wname,
                    "shape": [n, k],
                    "core": wname + ".weight",
                    "input_scale": wname + ".scale_in",
                    "output_scale": wname + ".scale_out",
                    "input_scale_segments": [{"begin": 0, "end": n, "scale_index": 0}],
                    "fit_rel_error": e["rel_error"],
                })
                parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}
            elif codec == "bf16":
                fpath = base + ".bf16"
                ne = list(reversed(shape))
                plan.append((wname, wname, GGML_BF16, ne, ("file", fpath, os.path.getsize(fpath)), shape))
                weights.append({"codec": "bf16", "name": wname, "shape": shape, "core": wname})
                parameters[wname] = {"tensor": wname}
            elif codec == "fp32":
                fpath = base + ".f32"
                ne = list(reversed(shape))
                plan.append((wname, wname, GGML_F32, ne, ("file", fpath, os.path.getsize(fpath)), shape))
                weights.append({"codec": "fp32", "name": wname, "shape": shape, "core": wname})
                parameters[wname] = {"tensor": wname}
            else:
                raise ValueError(f"unsupported codec {codec}")

        # Embed tokenizer resources for a self-contained server
        if args.tokenizer_dir and os.path.isdir(args.tokenizer_dir):
            res_map = [
                ("resources.text.tokenizer.json", "compat_tokenizer.json"),
                ("resources.text.tokenizer_config.json", "compat_tokenizer_config.json"),
                ("resources.text.chat_template.jinja", "compat_chat_template.jinja"),
                ("resources.text.generation_config.json", "generation_config.json"),
            ]
            for rname, fname in res_map:
                fpath = os.path.join(args.tokenizer_dir, fname)
                if os.path.isfile(fpath):
                    raw = open(fpath, "rb").read()
                    plan.append((rname, rname, GGML_I8, [len(raw)], ("bytes", raw, len(raw)), [len(raw)]))
                    weights.append({"codec": "resource", "name": rname, "shape": [len(raw)], "core": rname})

        # Compute offsets & SHA-256 hashes
        storage, offset, entries = [], 0, []
        print(f"hashing {len(plan)} tensors...", file=sys.stderr)
        for mname, gname, gt, ne, src, shape in plan:
            sz = src[2]
            entries.append((gname, gt, ne, offset, src))
            storage.append({
                "name": mname,
                "offset": offset,
                "bytes": sz,
                "shape": shape,
                "type": gt,
                "sha256": sha256_of(src),
            })
            offset += (sz + ALIGN - 1) // ALIGN * ALIGN

        model_map = {
            "contract": {"format_version": "ggml-qwen4-mapped-0.1", "execution_profile": "protected-a8"},
            "preset": "Qwen4-35B-A3B SHI4 (H512) + I8",
            "provenance": {"source_gguf": os.path.basename(args.src_gguf), "converter": "convert_qwen4_shi4 + pack_qwen4_shi4"},
            "model_components": {"text": {"config": cfg}},
            "weights": weights,
            "parameters": parameters,
            "storage": storage,
        }
        if has_mtp:
            model_map["model_components"]["mtp"] = {"num_hidden_layers": 1}
            if args.mtp_proposal_from and os.path.isfile(args.mtp_proposal_from):
                prop = extract_mtp_proposal(args.mtp_proposal_from)
                if prop:
                    model_map["mtp_proposal"] = prop
                    print(f"embedded mtp_proposal ({len(prop.get('token_ids', []))} token IDs)", file=sys.stderr)

        # Strip split.* keys so llama/generic tools see a standalone single GGUF
        meta_out = {k: v for k, v in meta_raw.items() if not k.startswith("split.")}
        meta_out["shifter.schema"] = (8, "shifter-ggml-0.1")
        meta_out["shifter.profile"] = (8, "qwen4-mapped-sq")
        meta_out["shifter.model_map"] = (8, json.dumps(model_map, separators=(",", ":")))

        with open(args.out_gguf, "wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<IQQ", 3, len(entries), len(meta_out)))
            for k, (kind, v) in meta_out.items():
                put_str(out, k)
                out.write(struct.pack("<I", kind))
                if kind == 9:
                    out.write(v)
                else:
                    put_value(out, kind, v)
            for gname, gt, ne, off, src in entries:
                put_str(out, gname)
                out.write(struct.pack("<I", len(ne)))
                out.write(struct.pack(f"<{len(ne)}Q", *ne))
                out.write(struct.pack("<IQ", gt, off))
            out.write(b"\0" * ((-out.tell()) % ALIGN))
            start = out.tell()
            for gname, gt, ne, off, src in entries:
                assert out.tell() - start == off, gname
                for b in chunks(src):
                    out.write(b)
                out.write(b"\0" * ((-(out.tell() - start)) % ALIGN))
        print(f"wrote {args.out_gguf}: {len(entries)} tensors, {offset / 2**30:.2f} GiB data", file=sys.stderr)


if __name__ == "__main__":
    main()

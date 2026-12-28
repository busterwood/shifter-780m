#!/usr/bin/env python3
"""Pack a Shifter SHI4+I8 checkpoint for Inkling-2-Mini from convert_inkling_shi4 parts.

  pack_inkling_shi4.py SRC.gguf PARTS_DIR OUT.gguf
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
TYPE_SIZE = {GGML_F32: 4, GGML_F16: 2, GGML_I8: 1, GGML_BF16: 2}
TYPE_CODEC = {GGML_F32: "fp32", GGML_BF16: "bf16"}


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

    def skip_val(kind):
        if kind == 8:
            s()
        elif kind == 9:
            sub, n = u("IQ")
            for _ in range(n):
                skip_val(sub)
        else:
            p[0] += struct.calcsize("<" + scal[kind])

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


def chunks(mm, src, size=64 << 20):
    kind, where, n = src
    if kind == "gguf":
        for o in range(0, n, size):
            yield mm[where + o: where + min(n, o + size)]
    else:
        with open(where, "rb") as f:
            while True:
                b = f.read(size)
                if not b:
                    break
                yield b


def sha256_of(mm, src):
    h = hashlib.sha256()
    for b in chunks(mm, src):
        h.update(b)
    return h.hexdigest()


def build_config(meta_vals):
    return {
        "model_type": "inkling2_loop_text",
        "hidden_size": meta_vals["inkling2_loop.embedding_length"],
        "num_hidden_layers": meta_vals["inkling2_loop.block_count"],
        "vocab_size": meta_vals["inkling2_loop.vocab_size"],
        "unpadded_vocab_size": meta_vals.get("inkling2_loop.vocab_size_unpadded", meta_vals["inkling2_loop.vocab_size"]),
        "num_attention_heads": meta_vals["inkling2_loop.attention.head_count"][0],
        "num_key_value_heads": meta_vals["inkling2_loop.attention.head_count_kv"][0],
        "head_dim": meta_vals["inkling2_loop.attention.key_length"],
        "rms_norm_eps": meta_vals["inkling2_loop.attention.layer_norm_rms_epsilon"],
        "num_experts": meta_vals["inkling2_loop.expert_count"],
        "num_experts_per_tok": meta_vals["inkling2_loop.expert_used_count"],
        "moe_intermediate_size": meta_vals["inkling2_loop.expert_feed_forward_length"],
        "sconv_kernel_size": meta_vals["inkling2_loop.shortconv.l_cache"],
        "sliding_window_size": meta_vals["inkling2_loop.attention.sliding_window"],
        "sliding_window_pattern": meta_vals["inkling2_loop.attention.sliding_window_pattern"],
        "d_rel": meta_vals["inkling2_loop.attention.relative_length"],
        "rel_extent": meta_vals["inkling2_loop.attention.relative_extent"],
        "qk_l2_clip_threshold": meta_vals["inkling2_loop.attention.qk_clip"],
        "rel_l2_clip_threshold": meta_vals["inkling2_loop.attention.relative_clip"],
        "log_scaling_n_floor": meta_vals["inkling2_loop.attention.log_scale_floor"],
        "log_scaling_alpha": meta_vals["inkling2_loop.attention.log_scale_alpha"],
        "n_layers_per_attn_res_block": meta_vals["inkling2_loop.attn_res.block_size"],
        "final_logit_softcapping": meta_vals.get("inkling2_loop.final_logit_softcapping", 30.0),
        "mlp_gate_softcap": meta_vals["inkling2_loop.activation.situ_beta"],
        "mlp_up_softcap": meta_vals["inkling2_loop.activation.situ_linear_beta"],
        "route_scale": meta_vals["inkling2_loop.expert_weights_scale"],
        "loop_config": {
            "core_start": meta_vals["inkling2_loop.loop.start"],
            "core_end": meta_vals["inkling2_loop.loop.end"],
            "num_passes": meta_vals["inkling2_loop.loop.count"],
            "gate_rank": meta_vals["inkling2_loop.loop.gate_rank"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_gguf")
    ap.add_argument("parts_dir")
    ap.add_argument("out_gguf")
    ap.add_argument("--allow-partial", action="store_true", help="skip non-F32/BF16 tensors not yet in manifest")
    args = ap.parse_args()

    with open(args.src_gguf, "rb") as sf:
        mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
        meta_raw, meta_vals, src_tensors, data_start = parse_gguf(mm)
        manifest = json.load(open(os.path.join(args.parts_dir, "manifest.json")))

        layers = meta_vals["inkling2_loop.block_count"]
        replaced_src = {e["src"] for e in manifest.values()}
        dropped_src = set(replaced_src)
        for name in src_tensors:
            if name.endswith(".scale") and (name[:-6] + ".weight") in replaced_src:
                dropped_src.add(name)

        weights = []
        parameters = {}
        plan = []  # (map_name, gguf_name, ggml_type, ne_list, src_tuple, map_shape)

        # 1. Converted weights from manifest
        for wname, e in manifest.items():
            n, k = e["shape"]
            codec = e["codec"]
            base = os.path.join(args.parts_dir, wname)
            if codec == "shi4-g8-planar-v1":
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
            elif codec == "int8-channel-v1":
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
            else:
                raise ValueError(f"unsupported codec {codec}")
            parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}

        # 2. Remaining small tensors (F32 / BF16) copied directly from source GGUF
        for tname, (ne, gt, off) in src_tensors.items():
            if tname in dropped_src:
                continue
            if gt not in TYPE_CODEC:
                if args.allow_partial:
                    continue
                raise ValueError(f"kept tensor {tname} has unsupported type {gt} (expected F32/BF16)")
            nbytes = TYPE_SIZE[gt]
            for d in ne:
                nbytes *= d
            map_shape = list(reversed(ne))
            plan.append((tname, tname, gt, ne, ("gguf", data_start + off, nbytes), map_shape))
            weights.append({
                "codec": TYPE_CODEC[gt],
                "name": tname,
                "shape": map_shape,
                "core": tname,
            })
            parameters[tname] = {"tensor": tname}

        # 3. Compute offsets & SHA-256 hashes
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
                "sha256": sha256_of(mm, src),
            })
            offset += (sz + ALIGN - 1) // ALIGN * ALIGN

        model_map = {
            "contract": {"format_version": "ggml-inkling2-mapped-0.1", "execution_profile": "protected-a8"},
            "preset": "Inkling-2-Mini SHI4 (shi4-g8-planar-v1) + I8",
            "provenance": {"source_gguf": os.path.basename(args.src_gguf), "converter": "convert_inkling_shi4 + pack_inkling_shi4"},
            "model_components": {"text": {"config": build_config(meta_vals)}},
            "weights": weights,
            "parameters": parameters,
            "storage": storage,
        }

        meta_out = dict(meta_raw)
        meta_out["shifter.schema"] = (8, "shifter-ggml-0.1")
        meta_out["shifter.profile"] = (8, "inkling2-mapped-sq")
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
                for b in chunks(mm, src):
                    out.write(b)
                out.write(b"\0" * ((-(out.tell() - start)) % ALIGN))
        print(f"wrote {args.out_gguf}: {len(entries)} tensors, {offset / 2**30:.2f} GiB data", file=sys.stderr)


if __name__ == "__main__":
    main()

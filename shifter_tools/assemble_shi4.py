#!/usr/bin/env python3
"""Assemble a SHI4 checkpoint: the SQ4 GGUF with the weights fitted by
make_shi4 (models/shi4-parts/manifest.json) replaced by planar SHI4 tensors.

  assemble_shi4.py SQ4.gguf PARTS_DIR OUT.gguf [--only REGEX]

Weights absent from the manifest (or not matching --only) keep their SQ4/INT8
form, so partial conversions give valid mixed checkpoints. Everything else
(embedding, head, norms, router, GDN vectors, MTP, resources) is copied.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

from shifter_serve import sqref

ALIGN = 32
GGML_I8, GGML_BF16 = 24, 30


def put_str(f, s):
    b = s.encode()
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def put_value(f, kind, v):
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if kind == 8:
        put_str(f, v)
    elif kind in scal:
        f.write(struct.pack("<" + scal[kind], v))
    else:
        raise ValueError("array metadata is written by copy only")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sq4")
    ap.add_argument("parts")
    ap.add_argument("out")
    ap.add_argument("--only", default=".*", help="regex over weight names to replace")
    a = ap.parse_args()
    g = sqref.Gguf(a.sq4)
    m = g.map
    man = json.load(open(os.path.join(a.parts, "manifest.json")))
    only = re.compile(a.only)
    repl = {n: e for n, e in man.items() if only.search(n)}
    print(f"replacing {len(repl)} weights", file=sys.stderr)

    weights = {w["name"]: w for w in m["weights"]}
    drop = set()
    new_tensors = []  # (name, ggml_type, ne list, path, map shape)
    for name, e in repl.items():
        w = weights[name]
        for key in ("core", "input_scale", "output_scale", "signs"):
            if key in w:
                drop.add(w[key])
        n, k = e["shape"]
        s = len(e["segments"])
        base = os.path.join(a.parts, name)
        new_tensors += [
            (name + ".weight", GGML_I8, [k // 2, n], base + ".codes", [n, k // 2]),
            (name + ".corr", GGML_I8, [k // 16, n], base + ".corr", [n, k // 16]),
            (name + ".scale_in", GGML_BF16, [k, s], base + ".si", [s, k]),
            (name + ".scale_out", GGML_BF16, [n], base + ".so", [n]),
            (name + ".signs", GGML_BF16, [k], base + ".signs", [k]),
        ]
        rec = {
            "codec": sqref.SHI4P, "name": name, "shape": [n, k],
            "core": name + ".weight", "corrections": name + ".corr",
            "input_scale": name + ".scale_in", "output_scale": name + ".scale_out",
            "signs": name + ".signs",
            "input_scale_segments": [{"begin": x["begin"], "end": x["end"], "scale_index": x["scale_index"]}
                                     for x in e["segments"]],
            "rotation": {"block": 512, "kind": "normalized_signed_hadamard",
                         "order": "signs_then_hadamard_then_input_scale"},
            "quantization": {"bits": 4, "group": 8, "append_bits": 4, "shift_bits": 0,
                             "base_signed": True, "correction": "signed_additive",
                             "saturation": "int8", "drop_lsb_bits": 0, "layout": "planar",
                             "fit": "shifter_quant calibration-free (GPU port), BF16 source"},
            "fit_rel_error": e["rel_error"],
        }
        weights[name] = rec

    # Tensor list: kept storage entries (by original GGUF table name) + new ones.
    kept = [s for s in m["storage"] if s["name"] not in drop]
    plan = []
    for s in kept:
        src = g.storage[s["name"]]
        plan.append((s["name"], s["type"], None, ("gguf", g.data + src["offset"], s["bytes"]), s["shape"]))
    for name, gt, ne, path, shape in new_tensors:
        plan.append((name, gt, ne, ("file", path, os.path.getsize(path)), shape))

    # GGUF dims (ne) for kept tensors come from the source table.
    dims = read_dims(a.sq4)
    layers = m["model_components"]["text"]["config"]["num_hidden_layers"]

    storage, offset, entries = [], 0, []
    for name, gt, ne, src, shape in plan:
        gname = name if name in dims else sqref.gguf_name(name, layers)
        if ne is None:
            ne, gt = dims[gname]
        size = src[2]
        entries.append((name, gt, ne, offset, src))
        storage.append({"name": name, "offset": offset, "bytes": size, "shape": shape, "type": gt})
        offset += (size + ALIGN - 1) // ALIGN * ALIGN

    m = dict(m)
    m["weights"] = [weights[w["name"]] for w in g.map["weights"]]
    m["preset"] = "SHI4 (shi4-g8-planar-v1) + SQ4 remainder"
    m["provenance"] = dict(m.get("provenance", {}), shi4_conversion="make_shi4: BF16 Qwen/Qwen3.6-35B-A3B, GPU port of shifter_quant calibration-free fit")

    # Hash while copying: write data first to a temp file? Hashes are computed
    # in a first pass so the header (which embeds them) precedes the data.
    print("hashing tensors", file=sys.stderr)
    for st, (name, gt, ne, off, src) in zip(storage, entries):
        st["sha256"] = sha256_of(g, src)
    m["storage"] = storage
    meta = read_meta(a.sq4)
    meta["shifter.model_map"] = (8, json.dumps(m, separators=(",", ":")))

    with open(a.out, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(entries), len(meta)))
        for k, (kind, v) in meta.items():
            put_str(f, k)
            f.write(struct.pack("<I", kind))
            if kind == 9:
                f.write(v)  # raw array bytes copied from the source
            else:
                put_value(f, kind, v)
        for name, gt, ne, off, src in entries:
            put_str(f, name)
            f.write(struct.pack("<I", len(ne)))
            f.write(struct.pack(f"<{len(ne)}Q", *ne))
            f.write(struct.pack("<IQ", gt, off))
        pad = (-f.tell()) % ALIGN
        f.write(b"\0" * pad)
        start = f.tell()
        for name, gt, ne, off, src in entries:
            assert f.tell() - start == off, name
            copy(g, src, f)
            f.write(b"\0" * ((-(f.tell() - start)) % ALIGN))
    print(f"wrote {a.out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB of data", file=sys.stderr)


def read_dims(path):
    """GGUF tensor name -> (ne list, type)."""
    import mmap
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    p = [24]
    nt, nf = struct.unpack_from("<QQ", mm, 8)

    def u(fmt):
        v = struct.unpack_from("<" + fmt, mm, p[0])
        p[0] += struct.calcsize("<" + fmt)
        return v

    def s():
        n, = u("Q")
        v = bytes(mm[p[0]:p[0] + n])
        p[0] += n
        return v

    def skip(kind):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind == 8:
            s()
        elif kind == 9:
            sub, n = u("IQ")
            for _ in range(n):
                skip(sub)
        else:
            p[0] += sizes[kind]

    for _ in range(nf):
        s()
        kind, = u("I")
        skip(kind)
    out = {}
    for _ in range(nt):
        name = s().decode()
        rank, = u("I")
        ne = list(u(f"{rank}Q"))
        gt, off = u("IQ")
        out[name] = (ne, gt)
    return out


def read_meta(path):
    """Metadata in order: key -> (kind, value); arrays kept as raw bytes."""
    import mmap
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    p = [24]
    nt, nf = struct.unpack_from("<QQ", mm, 8)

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

    def skip(kind):
        if kind == 8:
            s()
        elif kind == 9:
            sub, n = u("IQ")
            for _ in range(n):
                skip(sub)
        else:
            p[0] += struct.calcsize("<" + scal[kind])

    meta = {}
    for _ in range(nf):
        k = s().decode()
        kind, = u("I")
        start = p[0]
        if kind == 8:
            meta[k] = (8, s().decode())
        elif kind == 9:
            skip(9)
            meta[k] = (9, bytes(mm[start:p[0]]))
        else:
            meta[k] = (kind, u(scal[kind])[0])
    return meta


def chunks(g, src, size=64 << 20):
    kind, where, n = src
    if kind == "gguf":
        for o in range(0, n, size):
            yield g.mm[where + o: where + min(n, o + size)]
    else:
        with open(where, "rb") as f:
            while True:
                b = f.read(size)
                if not b:
                    break
                yield b


def sha256_of(g, src):
    h = hashlib.sha256()
    for b in chunks(g, src):
        h.update(b)
    return h.hexdigest()


def copy(g, src, f):
    for b in chunks(g, src):
        f.write(b)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dump a GGUF v3 header: metadata (long values abbreviated) and tensor table.

Works on a truncated file as long as the header itself is complete.
Usage: python -m shifter_tools.gguf_dump FILE [--tensors] [--full KEY...]
"""
import struct
import sys
from collections import Counter

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
           10: "Q", 11: "q", 12: "d"}


class R:
    def __init__(self, data):
        self.d, self.p = data, 0

    def u(self, fmt):
        fmt = "<" + fmt
        v = struct.unpack_from(fmt, self.d, self.p)
        self.p += struct.calcsize(fmt)
        return v

    def s(self):
        n, = self.u("Q")
        v = self.d[self.p:self.p + n].decode("utf-8", "replace")
        self.p += n
        return v

    def val(self, kind):
        if kind == 8:
            return self.s()
        if kind in SCALARS:
            return self.u(SCALARS[kind])[0]
        sub, n = self.u("IQ")
        if sub == 8:
            return [self.s() for _ in range(n)]
        return list(self.u(f"{n}{SCALARS[sub]}"))


def main():
    path = sys.argv[1]
    show_tensors = "--tensors" in sys.argv
    full = set(sys.argv[sys.argv.index("--full") + 1:]) if "--full" in sys.argv else set()
    r = R(open(path, "rb").read())
    magic, ver, nt, nf = r.u("4sIQQ")
    print(magic, ver, "tensors", nt, "fields", nf)
    meta = {}
    for _ in range(nf):
        k = r.s()
        kind, = r.u("I")
        v = r.val(kind)
        meta[k] = v
        text = repr(v)
        if k not in full and len(text) > 160:
            text = text[:160] + f"... ({len(v) if hasattr(v, '__len__') else ''})"
        print(f"{k} [{kind}] = {text}")
    types = Counter()
    for _ in range(nt):
        name = r.s()
        rank, = r.u("I")
        shape = r.u(f"{rank}Q")
        dtype, off = r.u("IQ")
        types[dtype] += 1
        if show_tensors:
            print(f"T {name} {list(shape)} type={dtype:#x} off={off}")
    print("header bytes", r.p)
    for t, c in sorted(types.items()):
        print(f"type {t:#x}: {c} tensors")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a language-specific MTP draft shortlist for ENGINE_MTP_VOCAB_FILE.

With `--mtp-vocab V` the MTP draft head only scores V token ids. By default these are the first ids of the
checkpoint's proposal order (for EXL3: the BPE merge order), which favours English and code. For other languages
many common tokens fall outside the shortlist and the draft is wrong before verification starts.

This script ranks token ids by their weighted frequency in sample text of the target language and writes them
best-first, one id per line. Point ENGINE_MTP_VOCAB_FILE at the output: the engine takes these ids first and fills
the rest of the shortlist in its default order.

Inputs (repeat as needed; WEIGHT is the share of the combined distribution, default 1):
  --text PATH[:WEIGHT]     running text. A line "N<TAB>sentence" (Leipzig Corpora Collection *-sentences.txt) keeps
                           only the sentence; other lines are used as they are.
  --words PATH[:WEIGHT]    word frequency list, "word count" per line (e.g. hermitdave/FrequencyWords); each word is
                           tokenized with a leading space and weighted by its count.
  --heldout NAME=PATH      text used only to report shortlist coverage (default order vs the new list).
A prior ALPHA/(rank+100) on the default order keeps the code / English tokens a model still emits in other
languages (identifiers, paths, markdown). The default ALPHA is the one that gave the best worst-case coverage for
Italian; --alpha 0 disables it.

Example (Italian, as in the shipped vocab/qwen4_mtp_it.txt):
  python3 -m shifter_tools.build_mtp_vocab --tokenizer models/qwen4-exl3-3.17bpw/tokenizer.json \\
      --text ita_news_2023_1M-sentences.txt --text ita_wikipedia_2021_1M-sentences.txt \\
      --words it_full.txt --out vocab/qwen4_mtp_it.txt
"""
import argparse
import collections
import sys

from tokenizers import Tokenizer

DEFAULT_ORDER_FIRST = 71093  # the EXL3 loader puts the markdown fence first, then ids 0..131071
SPECIAL = range(248044, 248100)  # always in the shortlist (engine side)


def spec(arg):
    path, _, w = arg.rpartition(":")
    if not path or not w.replace(".", "", 1).isdigit():
        return arg, 1.0
    return path, float(w)


def read_text(path, holdout):
    lines = [l.rstrip("\n") for l in open(path, encoding="utf-8")]
    lines = [l.split("\t", 1)[1] if "\t" in l and l.split("\t", 1)[0].isdigit() else l for l in lines]
    lines = [l for l in lines if l.strip()]
    cut = len(lines) - holdout if 0 < holdout < len(lines) // 2 else len(lines)
    # join short lines (one sentence each) into paragraphs so line starts look like running text
    para = lambda ls: [" ".join(ls[i:i + 8]) for i in range(0, len(ls), 8)]
    return para(lines[:cut]), para(lines[cut:])


def count(tok, texts):
    c = collections.Counter()
    for i in range(0, len(texts), 20000):
        for e in tok.encode_batch(texts[i:i + 20000], add_special_tokens=False):
            c.update(e.ids)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json of the model")
    ap.add_argument("--text", action="append", default=[], metavar="PATH[:WEIGHT]")
    ap.add_argument("--words", action="append", default=[], metavar="PATH[:WEIGHT]")
    ap.add_argument("--words-max", type=int, default=200000, help="read at most this many words per list")
    ap.add_argument("--heldout", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--holdout-lines", type=int, default=50000,
                    help="keep the last N lines of each --text out of the ranking and report coverage on them")
    ap.add_argument("--alpha", type=float, default=0.004, help="weight of the default-order prior (0 = off)")
    ap.add_argument("--max-ids", type=int, default=65536, help="ids to write")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.text and not a.words:
        ap.error("give at least one --text or --words")

    tok = Tokenizer.from_file(a.tokenizer)
    V = tok.get_vocab_size()
    sources, evals = [], {}
    for t in a.text:
        path, w = spec(t)
        tr, te = read_text(path, a.holdout_lines)
        sources.append((path, w, count(tok, tr)))
        if te:
            evals[path.rsplit("/", 1)[-1] + " (held-out)"] = count(tok, te)
    for t in a.words:
        path, w = spec(t)
        c = collections.Counter()
        for n, line in enumerate(open(path, encoding="utf-8")):
            if n >= a.words_max:
                break
            word, _, f = line.rstrip("\n").rpartition(" ")
            if not word or not f.isdigit():
                continue
            for i in tok.encode(" " + word, add_special_tokens=False).ids:
                c[i] += int(f)
        sources.append((path, w, c))
    for h in a.heldout:
        name, _, path = h.partition("=")
        evals[name] = count(tok, [open(path, encoding="utf-8").read()])

    wsum = sum(w for _, w, _ in sources)
    score = collections.Counter()
    for path, w, c in sources:
        tot = sum(c.values())
        print(f"{path}: weight {w / wsum:.2f}, {tot:,} tokens, {len(c):,} distinct", file=sys.stderr)
        for i, n in c.items():
            if i < V:
                score[i] += (w / wsum) * n / tot
    default = [DEFAULT_ORDER_FIRST] + [i for i in range(min(131072, V)) if i != DEFAULT_ORDER_FIRST]
    if a.alpha > 0:
        for r, i in enumerate(default):
            score[i] += a.alpha / (r + 100)
    ranked = [i for i, _ in score.most_common()][: a.max_ids]

    if evals:
        def shortlist(order, n):
            out = set(SPECIAL)
            for i in order:
                if len(out) >= n:
                    break
                out.add(i)
            return out
        print(f"\nshortlist coverage of held-out tokens", file=sys.stderr)
        print(f"{'size':>6s} {'order':10s} " + " ".join(f"{k[:28]:>28s}" for k in evals), file=sys.stderr)
        for n in (16384, 24576, 32768, 49152, 65536):
            for name, order in (("default", default), ("new", ranked + default)):
                sl = shortlist(order, n)
                cov = [sum(v for i, v in c.items() if i in sl) / sum(c.values()) for c in evals.values()]
                print(f"{n:>6d} {name:10s} " + " ".join(f"{100 * x:27.2f}%" for x in cov), file=sys.stderr)

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("# MTP draft shortlist order for ENGINE_MTP_VOCAB_FILE: one token id per line, best first.\n")
        f.write("# Built by shifter_tools.build_mtp_vocab from: "
                + ", ".join(f"{p.rsplit('/', 1)[-1]} ({w / wsum:.2f})" for p, w, _ in sources)
                + f"; default-order prior alpha={a.alpha}.\n")
        for i in ranked:
            f.write(f"{i}\n")
    print(f"\nwrote {len(ranked)} ids to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

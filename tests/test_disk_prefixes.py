#!/usr/bin/env python3
"""Persisted prefix caches: checksum, limit, and the log of why a prompt is read again."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import shifter_serve.engine as serve_engine  # noqa: E402

N = serve_engine.PIN_MIN_TOKENS + 10


def bare_engine(cache_dir, fp="fp"):
    e = serve_engine.Engine.__new__(serve_engine.Engine)
    e.cache_dir, e.model_fp, e.capacity, e.max_disk_pins = cache_dir, fp, 200000, 16
    e.pinned, e.disk_pins, e.active, e.sessions, e.tokens = {}, {}, {}, {}, []
    e.calls = []

    def call(**r):
        e.calls.append(r["op"])
        if r["op"] == "save_snapshot":
            with open(r["path"], "wb") as f:
                f.write(b"state" * 1000)
        return {"ok": True}
    e.call = call
    return e


def save(e, tokens):
    key = serve_engine.prefix_key(e.model_fp, tokens)
    e._save_pin_to_disk(0, tokens, key)
    return key


class IntegrityTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.err = io.StringIO()
        redirect = contextlib.redirect_stderr(self.err)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_intact_prefix_survives_a_restart(self):
        key = save(bare_engine(self.dir.name), list(range(N)))
        e = bare_engine(self.dir.name)
        e._load_disk_cache()
        self.assertEqual([r["key"] for r in e.pinned.values()], [key])

    def test_damaged_prefix_is_discarded_and_never_loaded(self):
        key = save(bare_engine(self.dir.name), list(range(N)))
        path = os.path.join(self.dir.name, key + ".kv")
        with open(path, "r+b") as f:  # same size, one byte changed
            f.seek(1234)
            f.write(b"X")
        e = bare_engine(self.dir.name)
        e._load_disk_cache()
        self.assertEqual((e.pinned, e.disk_pins), ({}, {}))
        self.assertNotIn("load_snapshot", e.calls)
        self.assertEqual(os.listdir(self.dir.name), [])
        self.assertIn("checksum mismatch", self.err.getvalue())

    def test_checksum_survives_the_last_used_update(self):
        e = bare_engine(self.dir.name)
        key = save(e, list(range(N)))
        e._touch_disk_pin(key)
        with open(os.path.join(self.dir.name, key + ".json")) as f:
            self.assertEqual(json.load(f)["crc32"], serve_engine.file_crc32(os.path.join(self.dir.name, key + ".kv")))

    def test_vanished_file_is_a_miss(self):
        e = bare_engine(self.dir.name)
        key = save(e, list(range(N)))
        os.remove(os.path.join(self.dir.name, key + ".kv"))
        self.assertFalse(e._load_disk_pin(0, key))
        self.assertEqual(e.disk_pins, {})

    def test_startup_respects_the_limit(self):
        e = bare_engine(self.dir.name)
        for i in range(6):
            save(e, [i] * N)
        e = bare_engine(self.dir.name)
        e.max_disk_pins = 3
        e._load_disk_cache()
        self.assertEqual((len(e.disk_pins), len(os.listdir(self.dir.name))), (3, 6))


class ReadLogTest(unittest.TestCase):
    def test_common_prefix(self):
        f = serve_engine.common_prefix
        self.assertEqual([f([], [1]), f([1, 2], [1, 2, 3]), f([1, 2, 3], [1, 9, 3]), f([5], [6])], [0, 2, 1, 0])
        a = list(range(5000))
        for i in (0, 1, 2499, 4999):
            self.assertEqual(f(a, a[:i] + [-1] + a[i + 1:]), i)

    def test_log_says_where_the_prompt_changed(self):
        e = bare_engine("")
        e.disk_pins = {"k": {"tokens": list(range(9000))}}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            e._explain_read(list(range(5680)) + [-1] * 4000, 0)
        self.assertIn("reading 9680 of 9680 tokens; closest saved prefix (9000 tokens) agrees up to token 5680",
                      err.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Regression tests for cache recovery after client aborts and bg-compaction takeovers.

Uses a simulated stdio worker that models engine state as a token list plus
snapshot slots, so no GPU or model file is needed.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve

FAKE_ENGINE = r'''
#!/usr/bin/env python3
import json, sys
state = []
snaps = {}
def reply(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
reply({"ready": True, "capacity": 32768, "spec_k": 0, "vision": False})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    op = r.get("op")
    if op == "reset":
        state.clear()
        reply({"pos": 0})
    elif op == "feed":
        state.extend(r["ids"])
        reply({"pos": len(state)})
    elif op == "snapshot":
        snaps[r["slot"]] = (list(state), r.get("kv", False))
        reply({"ok": True, "pos": len(state)})
    elif op == "restore":
        s = snaps.get(r["slot"])
        if s is None:
            reply({"ok": False})
        else:
            state[:] = s[0]
            reply({"ok": True, "pos": len(state)})
    elif op == "begin":
        reply({"ok": True})
    elif op == "next":
        state.append(999)
        reply({"tok": 999, "consumed": True, "pos": len(state)})
    elif op == "info":
        reply({"pos": len(state)})
    else:
        reply({"error": "unknown op " + str(op)})
'''


class TestAbortRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        model = os.path.join(self.tmp.name, "model.gguf")
        with open(model, "wb") as f:
            f.write(b"x" * 128)
        self.engine_py = os.path.join(self.tmp.name, "fake_engine.py")
        with open(self.engine_py, "w") as f:
            f.write(FAKE_ENGINE.lstrip("\n"))
        os.chmod(self.engine_py, 0o755)
        self.e = serve.Engine(model, 32768, self.engine_py, cache_dir="")

    def tearDown(self):
        try:
            self.e.p.kill()
            self.e.p.wait(timeout=5)
        except Exception:
            pass

    def test_rollback_after_aborted_decode_keeps_live_cache(self):
        prompt = list(range(100, 200))
        fed = self.e.prepare(prompt)
        self.assertEqual(fed, len(prompt))
        self.assertEqual(self.e.tokens, prompt)
        self.assertEqual(self.e.prompt_snapshot, prompt)

        # Simulate a partial decode that the client then abandons.
        self.e.call(op="begin", stop=[], temperature=0.0)
        msg = self.e.call(op="next")
        self.e.tokens.append(msg["tok"])  # what Engine.generate does on consume
        self.assertGreater(len(self.e.tokens), len(prompt))

        # Client disconnect -> run()'s finally rolls the engine back.
        self.e.rollback_to_prompt()
        self.assertEqual(self.e.tokens, prompt)
        self.assertEqual(self.e.call(op="info")["pos"], len(prompt))

        # The next request for the same conversation hits the live tier.
        fed2 = self.e.prepare(prompt + [300, 301])
        self.assertEqual(fed2, 2)
        self.assertTrue(self.e.last_cache.startswith("live@"), self.e.last_cache)

    def test_active_snapshots_survive_bg_candidate_takeover(self):
        prompt = list(range(100, 150))
        self.e.prepare(prompt)
        # Background compaction: save fg state, take over with candidate tokens.
        self.e.call(op="snapshot", slot=serve.FG_SAVE_SLOT, kv=True)
        self.e.fg_saved_tokens = list(prompt)
        self.e.active = {serve.ACTIVE_SYS_SLOT: list(prompt[:30])}
        self.e.call(op="feed", ids=[7, 7, 7])
        self.e.live_owner = "candidate"

        self.e.ensure_active_live()
        self.assertEqual(self.e.tokens, prompt)
        self.assertEqual(self.e.live_owner, "active")
        self.assertIn(serve.ACTIVE_SYS_SLOT, self.e.active)
        self.assertEqual(self.e.call(op="info")["pos"], len(prompt))

        # A request for another conversation still gets the sys snapshot back.
        other = prompt[:30] + [500, 501, 502]
        fed = self.e.prepare(other)
        self.assertEqual(fed, 3)
        self.assertTrue(self.e.last_cache.startswith("snap@"), self.e.last_cache)

    def test_active_snapshots_cleared_when_fg_state_lost(self):
        self.e.active = {serve.ACTIVE_SYS_SLOT: [1, 2, 3]}
        self.e.fg_saved_tokens = None
        self.e.live_owner = "candidate"
        self.e.ensure_active_live()
        self.assertEqual(self.e.tokens, [])
        self.assertEqual(self.e.active, {})
        self.assertEqual(self.e.live_owner, "active")

    def test_rollback_without_snapshot_is_noop(self):
        self.e.prompt_snapshot = None
        self.e.call(op="feed", ids=[1, 2, 3])
        self.e.rollback_to_prompt()  # must not raise or touch state
        self.assertEqual(self.e.call(op="info")["pos"], 3)

    def test_chunked_feed_advances_progress_base(self):
        # Regression: chunked feeds must keep the cumulative progress base in
        # sync, or the prefill display freezes at the first chunk boundary.
        prompt = list(range(100, 100 + 2 * serve.FEED_CHUNK + 100))
        self.e._start_progress(len(prompt), 0, "miss")
        self.e._feed_range(prompt, 0, len(prompt))
        self.assertEqual(self.e._progress_ctx["base"], len(prompt))
        self.e._finish_progress()

    def test_prefill_preemption_without_checkpoint_resets(self):
        prompt = list(range(100, 100 + 2 * serve.FEED_CHUNK + 100))
        n = {"calls": 0}

        def preempted():
            n["calls"] += 1
            return n["calls"] >= 2  # superseded after the second feed chunk

        with self.assertRaises(serve.Preempted):
            self.e.prepare(prompt, preempted=preempted)
        self.assertEqual(self.e.tokens, [])
        self.assertIsNone(self.e.prompt_snapshot)
        self.assertEqual(self.e.call(op="info")["pos"], 0)

    def test_prefill_preemption_restores_last_checkpoint(self):
        prompt = list(range(100, 100 + 2 * serve.FEED_CHUNK + 100))
        split = serve.FEED_CHUNK
        n = {"calls": 0}

        def preempted():
            n["calls"] += 1
            return n["calls"] >= 3  # checkpoint feed + two chunks of the tail

        with self.assertRaises(serve.Preempted):
            self.e.prepare(prompt, split=split, preempted=preempted)
        # The engine rewound to the active_split checkpoint taken mid-prepare.
        self.assertEqual(self.e.tokens, prompt[:split])
        self.assertEqual(self.e.call(op="info")["pos"], split)
        self.assertIsNone(self.e.prompt_snapshot)
        self.assertIn(serve.ACTIVE_SPLIT_SLOT, self.e.active)

    def test_feed_range_does_not_split_images(self):
        recorded = []
        self.e._feed_slice = lambda p, s, en, images=None: recorded.append((s, en))
        prompt = list(range(3 * serve.FEED_CHUNK))
        images = [{"offset": serve.FEED_CHUNK - 96, "n_vis": 300,
                   "width": 8, "height": 8, "rgb_b64": ""}]
        self.e._feed_range(prompt, 0, len(prompt), images=images)
        # First chunk boundary (4096) falls inside the image span [4000, 4300)
        # and must be extended past it.
        self.assertEqual(recorded[0], (0, serve.FEED_CHUNK + 204))
        self.assertEqual(recorded[1][0], serve.FEED_CHUNK + 204)


if __name__ == "__main__":
    unittest.main()
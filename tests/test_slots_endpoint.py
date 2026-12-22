#!/usr/bin/env python3
"""Contract tests for the llama.cpp-compatible GET /slots endpoint."""

import io
import json
import os
import sys
import threading
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402


def get(path, model, log=None):
    """Issue a GET against Handler; return (status head, parsed JSON body).

    log, when given, collects the (fmt, args) of every log_message call.
    """
    handler = Handler.__new__(Handler)
    handler.path = path
    handler.requestline = "GET %s HTTP/1.1" % path
    handler.request_version = "HTTP/1.1"
    handler.command = "GET"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = (lambda *a: log.append(a)) if log is not None else (lambda *a: None)
    handler.headers = {}
    handler.rfile = io.BytesIO(b"")
    handler.wfile = io.BytesIO()
    handler.model = model
    handler.do_GET()
    head, body = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    return head, json.loads(body)


def make_model(fg_waiting=0, spec_k=3):
    """A Model carrying only what do_GET /slots and slots_payload read."""
    model = Model.__new__(Model)
    model.engine = types.SimpleNamespace(capacity=4096, spec_k=spec_k,
                                         fg_waiting=fg_waiting)
    model.last_stats = None
    model.live_stats = None
    return model


class ScriptedEngine:
    """Minimal engine double driving the real Model.run through its tail."""

    def __init__(self, tokens, fg_serial=0):
        self.lock = threading.Lock()
        self.capacity = 4096
        self.spec_k = 3
        self.fg_waiting = 0
        self.fg_serial = fg_serial
        self.last_spec = (0, 0, 0)
        self.last_cache = "miss"
        self.last_cached_tokens = 0
        self.tokens = tokens

    def prepare(self, prompt_ids, **kwargs):
        return len(prompt_ids)

    def generate(self, limit, sampling, **kwargs):
        yield from self.tokens

    def run_ephemeral(self, prompt, max_tokens, sampling, **kwargs):
        cb = kwargs.get("progress_cb")
        if cb is not None:
            cb({"done": len(prompt), "total": len(prompt), "cached_tokens": 0})
        yield from self.tokens

    def rollback_to_prompt(self):
        pass


class ProgressEngine(ScriptedEngine):
    """prepare() fires one prefill progress event, then snapshots the live slot
    counters at that moment (before run()'s post-prepare definitive update)."""

    def prepare(self, prompt_ids, **kwargs):
        cb = kwargs.get("progress_cb")
        if cb is not None:
            cb({"done": 5, "total": 10, "cached_tokens": 3})
        self.live_seen = dict(self.model.live_stats)
        return len(prompt_ids)


def make_run_model(tokens, fg_serial=0):
    model = Model.__new__(Model)
    model.is_inkling = False
    model.is_qwen4 = False
    model.eos = {9}
    model.engine = ScriptedEngine(tokens, fg_serial=fg_serial)
    model.tok = types.SimpleNamespace(
        decode=lambda ids, **kw: "".join(chr(65 + i) for i in ids))
    model.sampling = lambda body: {}
    model.last_stats = None
    model.live_stats = None
    return model


class TestSlotsEndpoint(unittest.TestCase):
    def test_idle_slot_before_first_request(self):
        head, payload = get("/slots", make_model())
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload, [{"id": 0, "n_ctx": 4096,
                                    "speculative": True, "is_processing": False}])

    def test_speculative_false_without_draft(self):
        _, payload = get("/slots", make_model(spec_k=0))
        self.assertFalse(payload[0]["speculative"])

    def test_busy_slot_reports_last_completed_request(self):
        model = make_model(fg_waiting=1)
        model.last_stats = {
            "prompt_tokens": 10, "prefilled": 7, "cached_tokens": 3,
            "completion_tokens": 5, "prefill_s": 0.5, "decode_s": 2.0,
        }
        head, payload = get("/slots", model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        slot = payload[0]
        self.assertEqual(slot["id"], 0)
        self.assertEqual(slot["n_ctx"], 4096)
        self.assertTrue(slot["is_processing"])
        self.assertEqual(slot["n_prompt_tokens"], 10)
        self.assertEqual(slot["n_prompt_tokens_processed"], 7)
        self.assertEqual(slot["n_prompt_tokens_cache"], 3)
        # llama.cpp nests the decoded count in a one-element array.
        self.assertEqual(slot["next_token"], [{"n_decoded": 5}])
        # Only llama.cpp slot fields: no timings extension.
        self.assertNotIn("timings", slot)

    def test_live_prefill_counters_while_running(self):
        model = make_model(fg_waiting=1)
        model.live_stats = {"prompt_tokens": 10, "prefilled": 7,
                            "cached_tokens": 3, "decoded": 0}
        _, payload = get("/slots", model)
        slot = payload[0]
        self.assertTrue(slot["is_processing"])
        self.assertEqual(slot["n_prompt_tokens"], 10)
        self.assertEqual(slot["n_prompt_tokens_processed"], 7)
        self.assertEqual(slot["n_prompt_tokens_cache"], 3)
        self.assertEqual(slot["next_token"], [{"n_decoded": 0}])
        self.assertNotIn("timings", slot)

    def test_live_decode_counters_while_running(self):
        model = make_model(fg_waiting=1)
        model.live_stats = {"prompt_tokens": 10, "prefilled": 10,
                            "cached_tokens": 0, "decoded": 5}
        _, payload = get("/slots", model)
        slot = payload[0]
        self.assertEqual(slot["n_prompt_tokens_processed"], 10)
        self.assertEqual(slot["next_token"], [{"n_decoded": 5}])

    def test_live_counters_win_over_last_completed(self):
        model = make_model()
        model.last_stats = {"prompt_tokens": 4, "prefilled": 4, "cached_tokens": 0,
                            "completion_tokens": 2}
        model.live_stats = {"prompt_tokens": 9, "prefilled": 9,
                            "cached_tokens": 1, "decoded": 0}
        _, payload = get("/slots", model)
        self.assertEqual(payload[0]["n_prompt_tokens"], 9)
        self.assertEqual(payload[0]["next_token"], [{"n_decoded": 0}])

    def test_live_cache_unknown_omits_field(self):
        model = make_model()
        model.live_stats = {"prompt_tokens": 10, "prefilled": 4,
                            "cached_tokens": None, "decoded": 0}
        _, payload = get("/slots", model)
        self.assertNotIn("n_prompt_tokens_cache", payload[0])

    def test_fail_on_no_slot_gate(self):
        busy = make_model(fg_waiting=1)
        head, payload = get("/slots?fail_on_no_slot=1", busy)
        self.assertTrue(head.startswith(b"HTTP/1.1 503"))
        self.assertEqual(payload, {"error": {"code": 503,
                                             "message": "no slot available",
                                             "type": "unavailable_error"}})
        # The gate only applies with the query parameter: a busy slot still answers 200.
        head, _ = get("/slots", busy)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        # An idle slot passes the gate.
        head, _ = get("/slots?fail_on_no_slot=1", make_model())
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))

    def test_fail_on_no_slot_accepts_any_non_empty_value(self):
        # llama.cpp gates on any non-empty value ("0" included) and stays open
        # for absent or empty parameters.
        busy = make_model(fg_waiting=1)
        for qs in ("fail_on_no_slot=0", "fail_on_no_slot=true",
                   "fail_on_no_slot=x"):
            head, _ = get("/slots?" + qs, busy)
            self.assertTrue(head.startswith(b"HTTP/1.1 503"), qs)
        for qs in ("fail_on_no_slot=", "fail_on_no_slot"):
            head, _ = get("/slots?" + qs, busy)
            self.assertTrue(head.startswith(b"HTTP/1.1 200"), qs)

    def test_live_stats_marks_slot_processing_without_fg_counter(self):
        # Raw /v1/completions and ephemeral runs never bracket fg_waiting; the
        # live counters alone must still mark the slot busy.
        model = make_model(fg_waiting=0)
        model.live_stats = {"prompt_tokens": 10, "prefilled": 4,
                            "cached_tokens": 0, "decoded": 1}
        _, payload = get("/slots", model)
        self.assertTrue(payload[0]["is_processing"])

    def test_fail_on_no_slot_gate_closes_on_live_stats(self):
        model = make_model(fg_waiting=0)
        model.live_stats = {"prompt_tokens": 10, "prefilled": 4,
                            "cached_tokens": 0, "decoded": 1}
        head, payload = get("/slots?fail_on_no_slot=1", model)
        self.assertTrue(head.startswith(b"HTTP/1.1 503"))
        self.assertEqual(payload, {"error": {"code": 503,
                                             "message": "no slot available",
                                             "type": "unavailable_error"}})

    def test_gate_closes_during_a_real_run(self):
        # End to end: while a run() is in flight the gate is closed and the
        # slot reports is_processing, even though fg_waiting stays 0.
        model = make_run_model([1, 2, 9])
        gen = model.run([1, 2], {"max_tokens": 8})
        next(gen)
        self.assertEqual(model.engine.fg_waiting, 0)
        head, payload = get("/slots?fail_on_no_slot=1", model)
        self.assertTrue(head.startswith(b"HTTP/1.1 503"))
        _, payload = get("/slots", model)
        self.assertTrue(payload[0]["is_processing"])
        list(gen)
        head, _ = get("/slots?fail_on_no_slot=1", model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))

    def test_api_v1_slots_not_served(self):
        head, payload = get("/api/v1/slots", make_model())
        self.assertTrue(head.startswith(b"HTTP/1.1 404"))
        self.assertEqual(payload, {"error": {"message": "not found"}})

    def test_slots_requests_are_not_logged(self):
        log = []
        get("/slots", make_model(), log=log)
        get("/slots?fail_on_no_slot=1", make_model(fg_waiting=1), log=log)
        self.assertEqual(log, [])
        # Other endpoints keep their access log.
        get("/health", make_model(), log=log)
        self.assertEqual(len(log), 1)
        self.assertIn("/health", log[0][1])


class TestLastStatsRecording(unittest.TestCase):
    def test_completed_run_records_last_stats(self):
        model = make_run_model([1, 2, 9])
        pieces = list(model.run([1, 2], {"max_tokens": 8}))
        self.assertEqual(pieces[-1], ("", "stop"))
        stats = model.last_stats
        self.assertIsNotNone(stats)
        self.assertEqual(stats["prompt_tokens"], 2)
        self.assertEqual(stats["prefilled"], 2)
        self.assertEqual(stats["completion_tokens"], 2)
        self.assertIsNone(model.live_stats)
        _, payload = get("/slots", model)
        self.assertEqual(payload[0]["n_prompt_tokens"], 2)
        self.assertEqual(payload[0]["next_token"], [{"n_decoded": 2}])

    def test_preempted_run_keeps_previous_last_stats(self):
        model = make_run_model([1, 9])
        list(model.run([1, 2], {"max_tokens": 8}))
        completed = model.last_stats
        # fg_serial advanced past the request serial: the run is superseded.
        model.engine.fg_serial = 1
        pieces = list(model.run([1, 2], {"max_tokens": 8}, serial=0))
        self.assertEqual(pieces, [("", None)])
        self.assertIs(model.last_stats, completed)
        self.assertIsNone(model.live_stats)


class TestLiveStats(unittest.TestCase):
    def test_run_publishes_live_counters_during_decode(self):
        model = make_run_model([1, 2, 3, 9])
        gen = model.run([1, 2], {"max_tokens": 8})
        next(gen)
        self.assertEqual(model.live_stats["decoded"], 1)
        next(gen)
        self.assertEqual(model.live_stats["decoded"], 2)
        _, payload = get("/slots", model)
        self.assertEqual(payload[0]["next_token"], [{"n_decoded": 2}])
        pieces = list(gen)
        self.assertEqual(pieces[-1], ("", "stop"))
        self.assertIsNone(model.live_stats)

    def test_ephemeral_run_publishes_live_counters(self):
        model = make_run_model([1, 9])
        gen = model.run([1, 2], {"max_tokens": 8}, ephemeral=True)
        next(gen)
        self.assertEqual(model.live_stats["cached_tokens"], 0)
        self.assertEqual(model.live_stats["prefilled"], 2)
        self.assertEqual(model.live_stats["decoded"], 1)
        list(gen)
        self.assertIsNone(model.live_stats)

    def test_prefill_progress_updates_live_counters(self):
        model = make_run_model([1, 9])
        engine = ProgressEngine([1, 9])
        engine.model = model
        model.engine = engine
        seen = []
        list(model.run([1, 2], {"max_tokens": 8}, on_progress=seen.append))
        self.assertEqual(engine.live_seen["prefilled"], 5)
        self.assertEqual(engine.live_seen["cached_tokens"], 3)
        # the wrapper still forwards progress events to the caller (SSE heartbeats)
        self.assertEqual(seen, [{"done": 5, "total": 10, "cached_tokens": 3}])
        # after prepare, the definitive counts take over
        self.assertEqual(model.last_stats["prefilled"], 2)
        self.assertEqual(model.last_stats["cached_tokens"], 0)

    def test_prepare_failure_clears_live_stats(self):
        model = make_run_model([1, 9])

        def boom(*args, **kwargs):
            raise RuntimeError("engine died")

        model.engine.prepare = boom
        with self.assertRaises(RuntimeError):
            list(model.run([1, 2], {"max_tokens": 8}))
        self.assertIsNone(model.live_stats)


if __name__ == "__main__":
    unittest.main()
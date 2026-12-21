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

    def rollback_to_prompt(self):
        pass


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
        self.assertEqual(slot["timings"], {"prompt_ms": 500.0, "decoded_ms": 2000.0,
                                           "per_token_ms": 400.0})

    def test_zero_completion_tokens_gives_null_per_token_ms(self):
        model = make_model()
        model.last_stats = {"prompt_tokens": 4, "prefilled": 4, "cached_tokens": 0,
                            "completion_tokens": 0, "prefill_s": 0.1, "decode_s": 0.0}
        _, payload = get("/slots", model)
        self.assertIsNone(payload[0]["timings"]["per_token_ms"])

    def test_fail_on_no_slot_gate(self):
        busy = make_model(fg_waiting=1)
        head, payload = get("/slots?fail_on_no_slot=1", busy)
        self.assertTrue(head.startswith(b"HTTP/1.1 503"))
        self.assertEqual(payload, {"error": {"message": "no slot available",
                                             "type": "unavailable"}})
        # The gate only applies with the query parameter: a busy slot still answers 200.
        head, _ = get("/slots", busy)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        # An idle slot passes the gate.
        head, _ = get("/slots?fail_on_no_slot=1", make_model())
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


if __name__ == "__main__":
    unittest.main()
import unittest
from shifter_serve.metrics import record, exposition


class MetricsTest(unittest.TestCase):
    def test_native_mtp_breakdown(self):
        result = record(dict(completion_tokens=6,decode_s=.5,draft_n=4,draft_n_accepted=3,
                             mtp_tested_n=3,mtp_seed_ms=2,mtp_draft_ms=50,mtp_verify_ms=400,
                             mtp_commit_ms=10,mtp_batch_4_n=1,mtp_batch_2_n=1))
        self.assertEqual(result["predicted_per_second"],10)
        self.assertEqual(result["mtp_tested_n"],3)
        self.assertEqual(result["draft_rounds"],2)
        self.assertIn(b"shifter_draft_rounds_total ",exposition())
        self.assertIn(b"shifter_mtp_verify_ms_total ",exposition())
        self.assertIn(b"shifter_mtp_batch_4_n_total ",exposition())

    def test_worker_rounds(self):
        from shifter_serve.engine import Engine
        worker = Engine.__new__(Engine)
        worker.spec_k, worker.capacity, worker.generation = 3, 64, 0
        worker.tokens, worker.eos, worker.active = [], [], {}
        worker.ensure_active_live = lambda: None
        worker._start_progress = lambda *a, **k: None
        worker._feed_slice = lambda *a, **k: None
        worker._finish_progress = lambda *a, **k: None
        for ephemeral in (False, True):
            counts = iter([3, 0, 2])

            def reply(op, **kwargs):
                if op == "next_spec":
                    return dict(toks=[7], consumed=[True], accepted=0, drafted=next(counts))
                if op == "next":
                    return dict(tok=8, consumed=True)

            worker.call = reply
            def decode(spec):
                if ephemeral:
                    return list(worker.run_ephemeral([1], 3, {}, allow_spec=spec))
                return list(worker.generate(3, {}, allow_spec=spec))

            self.assertEqual(decode(True), [7, 7, 7])
            self.assertEqual(worker.last_spec, (3, 0, 5))
            self.assertEqual(worker.last_draft_rounds, 2)
            result = record(dict(completion_tokens=3, draft_n=5, draft_n_accepted=0,
                                 draft_rounds=worker.last_draft_rounds))
            self.assertEqual(result["draft_rounds"], 2)
            self.assertEqual(result["draft_n_accepted"], 0)
            self.assertEqual(decode(False), [8, 8, 8])
            self.assertEqual(worker.last_draft_rounds, 0)

    def test_partial_cache(self):
        result = record(dict(prefilled=20, cached_tokens=80, prefill_s=.25,
                             completion_tokens=10, decode_s=.5, draft_n=9, draft_n_accepted=5))
        self.assertEqual(result["prompt_per_second"], 80)
        self.assertEqual(result["predicted_per_second"], 18)
        self.assertEqual(result["cache_n"] + result["prompt_n"], 100)
        self.assertEqual(result["draft_n_accepted"], 5)
        self.assertNotIn("draft_rounds",result)
        self.assertIn(b"shifter_predicted_per_second 18.", exposition())

    def test_upstream_stats(self):
        result = record(dict(completion_tokens=4, decode_s=.75, prefill_s=None,
                             spec_drafted=8, spec_accepted=2))
        self.assertEqual(result["prompt_ms"], 0)
        self.assertEqual(result["predicted_per_token_ms"], 250)
        self.assertEqual(result["predicted_per_second"], 4)
        self.assertEqual(result["predicted_n"], 4)
        self.assertEqual(result["draft_n_accepted"], 2)
        self.assertEqual(result["draft_n"], 8)

    def test_no_work(self):
        result = record(dict(completion_tokens=0, cached_tokens=10))
        self.assertEqual(result["prompt_per_second"], 0)
        self.assertEqual(result["predicted_per_token_ms"], 0)

    def test_proxy_budget_on_qwen36(self):
        from shifter_serve.generation import Model
        model = Model.__new__(Model)
        model.is_inkling = model.is_qwen4 = False
        model.reasoning_budget = -1
        body = {"reasoning_budget_tokens": 2048}
        self.assertEqual(model.chat_reasoning_budget(body, False), 2048)
        self.assertEqual(model.chat_reasoning_budget(body, True), -1)

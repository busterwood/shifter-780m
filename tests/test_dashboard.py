import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from shifter_serve.http_api import Handler
from shifter_serve.ui import page
from shifter_serve.dashboard import Stats


class DashboardTests(unittest.TestCase):
    def test_routes_preserve_health_and_keep_model_names_out_of_html(self):
        h = Handler.__new__(Handler)
        h.request_version = 'HTTP/1.1'
        h.command = 'GET'
        h.log_message = lambda *args: None
        name = '<img src=x onerror=alert(1)>'
        h.model = SimpleNamespace(dashboard=Stats(name, 4096), live_stats=None,
                                  engine=SimpleNamespace(tokens=[], fg_waiting=0))
        for path in ('/', '/health', '/stats', '/chat', '/dashboard'):
            h.path = path
            h.requestline = f'GET {path} HTTP/1.1'
            h.wfile = io.BytesIO()
            h.do_GET()
            head, body = h.wfile.getvalue().split(b'\r\n\r\n', 1)
            self.assertIn(b'200 OK', head)
            if path in ('/', '/health'):
                self.assertEqual(json.loads(body), {'status': 'ok'})
            elif path == '/stats':
                self.assertEqual(json.loads(body)['model'], name)
            else:
                self.assertIn(b'text/html', head)
                self.assertNotIn(name.encode(), body)

    def test_self_contained_pages(self):
        for name in ('chat', 'dashboard'):
            with self.subTest(page=name):
                html = page(name)
                self.assertIs(html, page(name))
                self.assertIn('href="/dashboard"', html)
                self.assertIn('<style>', html)
                self.assertIn('<script>', html)
                self.assertNotIn('<script src=', html)
                self.assertNotIn('rel="stylesheet"', html)

    @patch('shifter_serve.dashboard.HWMON', None)
    @patch('shifter_serve.dashboard.GPU_BUSY_PATHS', [])
    def test_engine_counters_and_missing_sensors(self):
        stats = Stats('test', 4096)
        base = dict(prompt_tokens=20, prefilled=12, completion_tokens=8, cached_tokens=8,
                    prefill_s=0.1, decode_s=0.4, tok_s=20)
        stats.record(dict(base, spec_rounds=3, spec_drafted=8, spec_accepted=4,
                          ttft_s=0.122, content='private'), 'stop')
        stats.record(base, 'length')
        snap = stats.snapshot()
        first, second = snap['recent']
        self.assertNotIn('content', first)
        self.assertEqual(first['ttft_s'], 0.122)
        self.assertIsNone(second['ttft_s'])
        self.assertEqual(first['spec_rounds'], 3)
        self.assertEqual(snap['totals']['spec_accept'], 0.5)
        self.assertEqual(snap['totals']['cached_tokens'], 16)
        for key in ('gpu_busy_percent', 'temperature_c', 'power_w'):
            self.assertIsNone(snap[key])

    def test_live_snapshot_omits_text(self):
        stats = Stats('test', 4096)
        run = dict(t0=1, prompt_tokens=42, prefilled=12, cached_tokens=10, decoded=0,
                   prompt='private', generated='private')
        snap = stats.snapshot(run)
        self.assertEqual(snap['live']['prefill_total'], 32)
        self.assertNotIn('private', str(snap))

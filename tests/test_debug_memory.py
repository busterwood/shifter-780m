import json
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shifter_serve.http_api import Handler


def get(path, engine):
    handler = Handler.__new__(Handler)
    handler.path = path
    handler.requestline = "GET %s HTTP/1.1" % path
    handler.request_version = "HTTP/1.1"
    handler.command = "GET"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = lambda *a: None
    handler.headers = {}
    handler.rfile = None
    handler.wfile = __import__("io").BytesIO()
    handler.model = types.SimpleNamespace(engine=engine)
    handler.do_GET()
    return handler.wfile.getvalue()


class DebugMemoryTest(unittest.TestCase):
    def test_get_debug_memory_returns_worker_mem_info(self):
        class Engine:
            def memory_info(self):
                return {"allocated_bytes": 42, "budget_query": True}

        raw = get("/debug/memory", Engine())
        self.assertTrue(raw.startswith(b"HTTP/1.1 200"))
        body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
        self.assertEqual(body, {"allocated_bytes": 42, "budget_query": True})

    def test_get_debug_memory_returns_503_on_worker_error(self):
        class Engine:
            def memory_info(self):
                raise RuntimeError("worker gone")

        raw = get("/debug/memory", Engine())
        self.assertTrue(raw.startswith(b"HTTP/1.1 503"))
        body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
        self.assertIn("worker gone", body["error"]["message"])


if __name__ == "__main__":
    unittest.main()

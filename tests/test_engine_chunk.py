import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shifter_serve.engine as serve_engine


class TestEngineChunk(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
        f.write(b"x" * 16)
        f.close()
        self.model = f.name
        self.addCleanup(os.unlink, f.name)

    def make(self, **kw):
        proc = mock.Mock()
        hello = {"ready": True, "vocab": 100, "capacity": 128, "mtp": False,
                 "spec_k": 0, "vision": False, "caps": {"force_token": True}}
        with mock.patch.object(serve_engine.subprocess, "Popen", return_value=proc), \
                mock.patch.object(serve_engine.Engine, "read", return_value=hello):
            return serve_engine.Engine(self.model, 128, "build/engine", **kw)

    def test_default_engine_has_no_chunk_flag_unless_passed(self):
        e = self.make()
        self.assertNotIn("--chunk", e.cmd)

    def test_engine_chunk_is_passed_to_engine(self):
        e = self.make(engine_chunk=1024)
        i = e.cmd.index("--chunk")
        self.assertEqual(e.cmd[i + 1], "1024")

    def test_engine_chunk_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            self.make(engine_chunk=64)
        with self.assertRaises(ValueError):
            self.make(engine_chunk=999999)


if __name__ == "__main__":
    unittest.main()

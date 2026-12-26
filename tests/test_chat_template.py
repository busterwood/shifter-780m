import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from shifter_serve.generation import _chat_template


class TestChatTemplate(unittest.TestCase):
    def test_override_precedes_directory_and_gguf_defaults(self):
        gguf = SimpleNamespace(table={}, meta={'tokenizer.chat_template': 'embedded'})
        with TemporaryDirectory() as root:
            override = Path(root) / 'custom.jinja'
            override.write_text('Olá {{ messages }}', encoding='utf-8')
            for source in (None, gguf):
                self.assertEqual(_chat_template(root, source, override), 'Olá {{ messages }}')
            self.assertEqual(_chat_template(root, gguf), 'embedded')
            (Path(root) / 'chat_template.jinja').write_text('default')
            self.assertEqual(_chat_template(root, None), 'default')
            with self.assertRaises(FileNotFoundError):
                _chat_template(root, gguf, Path(root) / 'missing')

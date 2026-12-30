#!/usr/bin/env python3
"""Server side of `response_format` (the automaton: tests/json_grammar_test.cpp).

The random walks need `make build/json_grammar_test`."""

import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shifter_serve import engine as serve_engine  # noqa: E402
from shifter_serve import generation, http_api, responses  # noqa: E402
from shifter_serve.json_grammar import compile_response_format, compile_schema  # noqa: E402

WALKER = ROOT / "build" / "json_grammar_test"


def obj(props, required=None, closed=False):
    return {"type": "object", "properties": props, "additionalProperties": closed,
            "required": list(props) if required is None else required}


VERDICT = obj({"ok": {"type": "boolean"}, "reason": {"type": "string"}})
TRUTH = obj({"ok": {"type": "boolean"}, "claim": {"type": "string"}, "reason": {"type": "string"}})
NESTED = obj({"name": {"type": "string", "description": "d"}, "age": {"type": "integer"},
              "score": {"type": "number"}, "color": {"enum": ["red", "redder", None, 3]},
              "nothing": {"type": "null"}, "free": {"type": "object"}, "list": {"type": "array"},
              'odd "key" ñ': {"type": "array", "items": obj({"a": {"type": "string"}}, [])}},
             ["name", "age", "color"])


def validate(v, s):
    """Minimal checker for the subset (no dependencies)."""
    if "enum" in s:
        return any(type(v) is type(e) and v == e for e in s["enum"])
    kind = s["type"]
    if kind == "object":
        props = s.get("properties", {})
        return (isinstance(v, dict) and all(r in v for r in s.get("required", []))
                and (not props or all(k in props and validate(x, props[k]) for k, x in v.items()))
                and (props or s.get("additionalProperties") is not False or not v))
    if kind == "array":
        return isinstance(v, list) and all("items" not in s or validate(x, s["items"]) for x in v)
    return {"string": type(v) is str, "integer": type(v) is int, "number": type(v) in (int, float),
            "boolean": type(v) is bool, "null": v is None}[kind]


class TestCompile(unittest.TestCase):
    def test_free_text_has_no_grammar(self):
        self.assertIsNone(compile_response_format(None))
        self.assertIsNone(compile_response_format({"type": "text"}))

    def test_json_object(self):
        self.assertEqual(compile_response_format({"type": "json_object"}),
                         {"nodes": [{"t": "object", "free": True}], "root": 0})

    def test_json_schema_shape(self):
        spec = compile_response_format({"type": "json_schema", "json_schema": {"name": "out", "schema": VERDICT}})
        root = spec["nodes"][spec["root"]]
        self.assertEqual(root["keys"], ['"ok"', '"reason"'])
        self.assertEqual(root["required"], [True, True])

    def test_llama_cpp_schema_inside_json_object_is_enforced(self):
        self.assertEqual(compile_response_format({"type": "json_object", "schema": VERDICT}), compile_schema(VERDICT))

    def test_enum_is_filtered_by_type(self):
        spec = compile_schema({"type": "string", "enum": ["a", 1]})
        self.assertEqual(spec["nodes"][0]["values"], ['"a"'])

    def test_unsupported_is_an_error(self):
        bad = [
            {}, {"type": "text"}, {"type": ["string", "null"]}, {"anyOf": [{"type": "string"}]},
            {"$ref": "#/x"}, {"type": "string", "pattern": "a"}, {"type": "string", "maxLength": 3},
            {"type": "integer", "minimum": 0}, {"type": "array", "minItems": 1}, {"const": 1},
            {"type": "string", "enum": [1]}, {"enum": [{}]}, {"enum": []},
            {"type": "object", "required": ["a"]}, obj({"a": {"type": "string"}}, ["b"]),
            obj({"a": {"type": "string"}}, closed=True), obj({"a": {"type": "string"}}, closed={"type": "string"}),
            {"properties": {}}, obj({f"p{i}": {"type": "string"} for i in range(65)}),
            {"type": "array", "items": [{"type": "string"}]},
        ]
        for schema in bad:
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                compile_schema(schema)
        for fmt in ("json_object", {"type": "xml"}, {"type": "json_schema"}, {"type": "json_schema", "json_schema": {}}):
            with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                compile_response_format(fmt)


@unittest.skipUnless(WALKER.is_file(), "make build/json_grammar_test")
class TestRandomWalks(unittest.TestCase):
    """Everything the grammar lets through is valid JSON and fits the schema."""

    def walk(self, spec, n=3000):
        out = subprocess.run([str(WALKER), "walk", str(n)], input=json.dumps(spec).encode(),
                             capture_output=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr.decode(errors="replace"))
        docs = out.stdout.split(b"\0")[:-1]
        self.assertEqual(len(docs), n)
        values = [json.loads(d.decode("utf-8")) for d in docs]
        json.dumps(values, ensure_ascii=False).encode("utf-8")   # no lone surrogates
        return values

    def test_json_object(self):
        values = self.walk(compile_response_format({"type": "json_object"}))
        self.assertTrue(all(isinstance(v, dict) for v in values))
        self.assertGreater(sum(map(bool, values)), 100)

    def test_schemas(self):
        for schema in (VERDICT, TRUTH, NESTED, {"type": "array", "items": NESTED}, {"type": "number"}):
            with self.subTest(schema=schema):
                for v in self.walk(compile_schema(schema)):
                    self.assertTrue(validate(v, schema), v)


class TestServer(unittest.TestCase):
    def model(self, caps=True, base={"think_open": 7, "think_close": 8}):
        m = object.__new__(generation.Model)
        m.json_grammar_base = base
        m.engine = SimpleNamespace(json_grammar_ok=lambda: caps)
        return m

    def test_no_response_format_no_grammar(self):
        m = self.model(caps=False, base=None)
        self.assertIsNone(m.response_grammar({}))
        self.assertIsNone(m.response_grammar({"response_format": {"type": "text"}, "tools": [{}]}))

    def test_refused_rather_than_ignored(self):
        body = {"response_format": {"type": "json_object"}}
        for m, b in ((self.model(caps=False), body), (self.model(base=None), body),
                     (self.model(), dict(body, tools=[{"type": "function"}]))):
            with self.assertRaises(ValueError):
                m.response_grammar(b)
        self.assertIsNotNone(self.model().response_grammar(dict(body, tools=[{}], tool_choice="none")))

    def test_in_think_follows_the_prompt(self):
        m = self.model()
        spec = {"nodes": [], "root": 0}
        self.assertTrue(m.json_grammar(spec, [1, 7, 2])["in_think"])
        self.assertFalse(m.json_grammar(spec, [1, 7, 8])["in_think"])
        self.assertFalse(m.json_grammar(spec, [1])["in_think"])
        self.assertEqual(m.json_grammar(spec, [1])["kind"], "json")

    def test_constrained_requests_are_never_one_shot(self):
        body = {"messages": [{"role": "system", "content": "You are a title generator."},
                             {"role": "user", "content": "x"}]}
        self.assertTrue(http_api.is_ephemeral_request(body))
        self.assertTrue(http_api.is_ephemeral_request(dict(body, response_format={"type": "text"})))
        self.assertFalse(http_api.is_ephemeral_request(dict(body, response_format={"type": "json_object"})))

    def test_responses_api_reaches_the_same_compiler(self):
        chat = responses.responses_to_chat(
            {"input": "x", "text": {"format": {"type": "json_schema", "name": "out", "schema": VERDICT}}})
        self.assertEqual(compile_response_format(chat["response_format"]), compile_schema(VERDICT))

    def test_the_begin_request_only_carries_a_grammar_when_there_is_one(self):
        for grammar in (None, {"kind": "json"}):
            sent = []
            e = object.__new__(serve_engine.Engine)
            e.spec_k = 0
            e.tokens = []
            e.eos = ()
            e.call = lambda **kw: (sent.append(kw), {"tok": 1, "consumed": False})[1]
            list(e.generate(4, {"temperature": 0.0}, grammar=grammar))
            self.assertEqual(sent[0].get("grammar"), grammar)
            self.assertEqual("grammar" in sent[0], grammar is not None)

    def test_token_table_is_sent_for_json_alone(self):
        e = object.__new__(serve_engine.Engine)
        e.caps = {"json_grammar": True}
        sent = []
        e.call = lambda **kw: sent.append(kw)
        e.set_token_table([b"a"], [])
        self.assertEqual(sent[0]["op"], "token_table")
        self.assertTrue(e.json_grammar_ok())
        self.assertFalse(e.grammar_ok())


if __name__ == "__main__":
    unittest.main()

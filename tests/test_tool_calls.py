#!/usr/bin/env python3
"""Unit tests for parse_tool_calls: string arguments must stay text when the tool schema says so (#14)."""

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shifter_serve.output import parse_tool_calls  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "pick", "parameters": {"type": "object", "properties": {
        "n": {"type": "integer"}, "flag": {"type": "boolean"}, "items": {"type": "array"},
        "note": {"type": ["string", "null"]}, "mode": {"enum": ["1", "2"]},
        "alt": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "opt_flag": {"type": ["boolean", "null"]},
        "any_flag": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
        "bool_enum": {"enum": [True, False]},
        "str_or_bool": {"anyOf": [{"type": "string"}, {"type": "boolean"}]},
        "free": {}}}}},
]


def call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def args(text, tools=TOOLS):
    _, calls = parse_tool_calls(text, tools)
    return json.loads(calls[0]["function"]["arguments"])


class StringArgumentsTest(unittest.TestCase):
    def test_string_params_stay_text(self):
        for raw in ["42", "true", "null", "[1, 2]", '{"a": [1, 2]}', "line1\nline2"]:
            a = args(call("write", path="x.json", content=raw))
            self.assertEqual(a["content"], raw)
            self.assertIsInstance(a["content"], str)

    def test_typed_params_still_decoded(self):
        a = args(call("pick", n="42", flag="true", items="[1, 2]", free="3"))
        self.assertEqual(a["n"], 42)
        self.assertIs(a["flag"], True)
        self.assertEqual(a["items"], [1, 2])
        self.assertEqual(a["free"], 3)  # no type in the schema: previous behaviour

    def test_schemas_that_accept_a_string(self):
        a = args(call("pick", note="7", mode="1", alt="5"))
        self.assertEqual((a["note"], a["mode"], a["alt"]), ("7", "1", "5"))

    def test_without_schema_previous_behaviour(self):
        self.assertEqual(args(call("write", content="42"), None)["content"], 42)
        self.assertEqual(args(call("unknown", x="42"))["x"], 42)
        self.assertEqual(args(call("write", content="42"), [None, "x", {"function": "y"}])["content"], 42)

    def test_boolean_params_python_case(self):
        a = args(call("pick", flag="True", opt_flag="False", any_flag="TRUE", bool_enum="false"))
        self.assertIs(a["flag"], True)
        self.assertIs(a["opt_flag"], False)
        self.assertIs(a["any_flag"], True)
        self.assertIs(a["bool_enum"], False)
        # String-accepting and untyped/non-boolean schemas must NOT coerce capitalized literals
        b = args(call("pick", str_or_bool="True", free="True", n="True"))
        self.assertEqual((b["str_or_bool"], b["free"], b["n"]), ("True", "True", "True"))
        self.assertEqual(args(call("write", path="a", content="True"))["content"], "True")
        self.assertEqual(args(call("pick", flag="True"), None)["flag"], "True")

    def test_multiple_calls_and_content(self):
        content, calls = parse_tool_calls("Hi " + call("write", path="a", content="1") + call("pick", n="2"), TOOLS)
        self.assertEqual(content, "Hi")
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls],
                         [{"path": "a", "content": "1"}, {"n": 2}])


if __name__ == "__main__":
    unittest.main()

"""`response_format`: turns the request into the node tree of the worker's JSON grammar
(src/json_grammar.hpp). Whatever cannot be enforced is a ValueError (HTTP 400), never ignored."""

import json

MAX_KEYS = 64        # JsonNode::kMaxKeys
MAX_NODES = 2000
MAX_DEPTH = 32       # schema nesting
ANNOTATIONS = frozenset({"title", "description", "default", "examples", "$schema", "$id", "$comment"})
KEYWORDS = frozenset({"type", "enum", "properties", "required", "additionalProperties", "items"}) | ANNOTATIONS
TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")


def _literal(v):
    return json.dumps(v, ensure_ascii=False, allow_nan=False)


def _matches(v, kind):
    if kind == "string":
        return isinstance(v, str)
    if kind == "boolean":
        return isinstance(v, bool)
    if kind == "null":
        return v is None
    if kind in ("integer", "number"):
        return not isinstance(v, bool) and isinstance(v, int if kind == "integer" else (int, float))
    return False


def _bad(path, why):
    raise ValueError(f"unsupported json_schema at {path}: {why}")


def compile_schema(schema):
    """{"nodes": [...], "root": n} for a JSON schema of the supported subset."""
    nodes = []

    def add(node):
        if len(nodes) >= MAX_NODES:
            raise ValueError("unsupported json_schema: too large")
        nodes.append(node)
        return len(nodes) - 1

    def visit(s, path, depth):
        if depth > MAX_DEPTH:
            _bad(path, "nested too deeply")
        if not isinstance(s, dict):
            _bad(path, "a schema must be an object")
        extra = sorted(set(s) - KEYWORDS)
        if extra:
            _bad(path, "unsupported keyword(s) " + ", ".join(extra))
        kind = s.get("type")
        if kind is not None and kind not in TYPES:
            _bad(path, f"unsupported type {kind!r}")
        for key, owner in (("properties", "object"), ("required", "object"),
                           ("additionalProperties", "object"), ("items", "array")):
            if key in s and kind != owner:
                _bad(path, f"'{key}' needs \"type\": \"{owner}\"")
        if "enum" in s:
            values = s["enum"]
            if not isinstance(values, list) or not all(v is None or isinstance(v, (str, int, float)) for v in values):
                _bad(path, "'enum' must be a list of scalars")
            if kind is not None:
                values = [v for v in values if _matches(v, kind)]
            if not values:
                _bad(path, "no 'enum' value fits")
            return add({"t": "enum", "values": [_literal(v) for v in values]})
        if kind is None:
            _bad(path, "missing 'type'")
        if kind == "boolean":
            return add({"t": "enum", "values": ["true", "false"]})
        if kind == "null":
            return add({"t": "enum", "values": ["null"]})
        if kind in ("string", "integer", "number"):
            return add({"t": kind})
        if kind == "array":
            items = visit(s["items"], path + ".items", depth + 1) if "items" in s else add({"t": "any"})
            return add({"t": "array", "items": items})
        props = s.get("properties", {})
        required = s.get("required", [])
        closed = s.get("additionalProperties")
        if not isinstance(props, dict):
            _bad(path, "'properties' must be an object")
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            _bad(path, "'required' must be a list of names")
        if closed not in (None, False, True):
            _bad(path, "'additionalProperties' must be a boolean")
        if not props and closed is not False:
            if required:
                _bad(path, "'required' without 'properties'")
            return add({"t": "object", "free": True})
        if closed is True:
            _bad(path, "'additionalProperties': true together with 'properties'")
        undeclared = [r for r in required if r not in props]
        if undeclared:
            _bad(path, "'required' names undeclared properties: " + ", ".join(undeclared))
        if len(props) > MAX_KEYS:
            _bad(path, f"more than {MAX_KEYS} properties")
        kids = [visit(v, f"{path}.{k}", depth + 1) for k, v in props.items()]
        return add({"t": "object", "keys": [_literal(k) for k in props], "kids": kids,
                    "required": [k in required for k in props]})

    root = visit(schema, "$", 0)
    return {"nodes": nodes, "root": root}


def compile_response_format(fmt):
    """The grammar (without token ids) `response_format` asks for, or None for free text."""
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ValueError("response_format must be an object")
    kind = fmt.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        if fmt.get("schema") is not None:   # llama.cpp's form
            return compile_schema(fmt["schema"])
        return {"nodes": [{"t": "object", "free": True}], "root": 0}
    if kind == "json_schema":
        spec = fmt.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema.schema must be an object")
        return compile_schema(spec["schema"])
    raise ValueError("response_format.type must be 'text', 'json_object' or 'json_schema'")

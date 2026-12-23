#!/usr/bin/env python3
"""Tests for the ViT W8A16 path (INT8 weights with 32-column block scales, FP16 activations).

The suite is layered so it is useful on a developer workstation and on the GPU
box:

* report parsing / image fixture tests always run;
* kernel and probe integration tests run when a Vulkan device and built
  artifacts are present, and skip with a clear message otherwise;
* comparisons against the legacy FP16 path need a baseline engine built from
  HEAD with ``tools/build_vit_baseline.sh``;
* slow opt-in checks (performance, VLM HTTP end-to-end, external VRAM sampler)
  are enabled with environment variables.

Typical run on the GPU machine::

    make -j$(nproc)
    tools/build_vit_baseline.sh
    python3 -m unittest -v tests/test_vit_w8a16.py

or simply ``make test-vit-w8a16`` for the kernel + unit levels.

The numbers quoted in docs/vit-w8a16.md were measured on the 780M with
``Qwen4-35B-A3B-SHI4.gguf`` plus ``Qwen4-35B-A3B-engram-IQ4_NL.gguf`` and
``mmproj-BF16.gguf``.

Environment:
  VIT_ENGINE / VIT_SPV          new engine (default build/engine, build/spv)
  VIT_MMPROJ                    projector GGUF path (F16 or BF16; auto-discovered
                                under models/)
  VIT_TEST_SIZES                comma-separated WxH list for encoder accuracy,
                                default 32x32,32x64,64x32,64x64,256x256,512x512,1024x1024
  VIT_TEST_2048=1               append 2048x2048 to accuracy and external VRAM sizes
  VIT_BASELINE_ENGINE           pre-W8A16 engine (default build-baseline/engine)
  VIT_BASELINE_SPV              baseline SPIR-V dir (default next to engine)
  VIT_MODEL                     text/VLM checkpoint for LLM regression / E2E
  VIT_ENGRAM                    optional Qwen4 PLE engram file passed as
                                --engram (otherwise auto-detected next to model)
  VIT_CAPACITY                  KV context capacity for LLM regression / E2E,
                                default 4096 (the engine default is 204800)
  VIT_LLM_IDS, VIT_LLM_GEN      prompt ids and greedy steps for LLM regression
  VIT_PERF=1                    run timing / load-time comparison vs baseline
  VIT_PERF_SIZES                sizes for perf, default 512x512,1024x1024
  VIT_E2E=1                     run the serve.py image chat end-to-end test
  VIT_MEASURE_VRAM=1            sample amdgpu sysfs VRAM around probe runs
  SHAPE_MMPROJ=1                ask VisionModel to log loaded tensor shapes
  VIT_GPU=1|0                   override /dev/dri device detection

The engine log must report ``LOAD_MMPROJ=<tech>`` (e.g.
``LOAD_MMPROJ=quant+w8a16``); without it the load is silent.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import zlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Paths, environment and process helpers


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser().resolve() if value else None


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path.resolve()
    return None


def _mmproj_label(path: Path) -> str:
    stem = path.stem
    return stem[len("mmproj-"):] if stem.startswith("mmproj-") else stem


def _find_mmproj(name: str) -> Path | None:
    candidates = [ROOT / "models" / name, ROOT / "models" / "qwen4" / name, ROOT / name]
    found = _first_existing(candidates)
    if found:
        return found
    models = ROOT / "models"
    if models.is_dir():
        matches = sorted(models.rglob(name))
        if matches:
            return matches[0].resolve()
    return None


def _default_mmproj(kind: str) -> Path | None:
    return _find_mmproj(f"mmproj-{kind}.gguf")


def _engine_path() -> Path:
    return _env_path("VIT_ENGINE") or (ROOT / "build" / "engine")


def _spv_path() -> Path:
    p = _env_path("VIT_SPV")
    if p:
        return p
    sibling = _engine_path().parent / "spv"
    return sibling if sibling.exists() else ROOT / "build" / "spv"


def _test_bin(env_name: str, default_name: str) -> Path:
    return _env_path(env_name) or (ROOT / "build" / default_name)


def _baseline_engine() -> Path | None:
    p = _env_path("VIT_BASELINE_ENGINE")
    if p:
        return p
    return _first_existing([ROOT / "build-baseline" / "engine"])


def _baseline_spv(engine: Path) -> Path | None:
    p = _env_path("VIT_BASELINE_SPV")
    if p:
        return p
    sibling = engine.parent / "spv"
    return sibling if sibling.exists() else None


def _baseline_tool(engine: Path) -> Path | None:
    p = _env_path("VIT_BASELINE_VISION_TOOL")
    if p:
        return p
    return _first_existing([engine.parent / "test_vit_vision"])


def _model_path() -> Path | None:
    return _env_path("VIT_MODEL") or _env_path("VIT_TEST_MODEL")


def _model_capacity() -> int:
    raw = os.environ.get("VIT_CAPACITY", "4096").strip()
    try:
        capacity = int(raw)
    except ValueError as exc:
        raise ValueError(f"VIT_CAPACITY must be a positive integer, got {raw!r}") from exc
    if capacity <= 0:
        raise ValueError(f"VIT_CAPACITY must be a positive integer, got {raw!r}")
    return capacity


def _gpu_available() -> bool:
    override = os.environ.get("VIT_GPU", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    return any(Path("/dev/dri").glob("renderD*")) or any(Path("/dev/dri").glob("card*"))


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("LOAD_MMPROJ", "ENGINE_VIT_LAYERS_PER_SUBMIT")}
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def _run(cmd: list[str], *, env: dict[str, str] | None = None,
         timeout: float = 600, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, cwd=str(cwd or ROOT), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=False)


def _process_group_alive(pgid: int) -> bool:
    """True when a non-zombie process remains in process group pgid."""
    try:
        os.killpg(pgid, 0)
    except OSError:
        return False
    try:
        names = os.listdir("/proc")
    except OSError:
        return True
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = Path(f"/proc/{name}/stat").read_text()
        except OSError:
            continue
        rparen = stat.rfind(")")
        if rparen < 0:
            continue
        fields = stat[rparen + 2:].split()
        if len(fields) < 3 or fields[0] == "Z":
            continue
        try:
            if int(fields[2]) == pgid:
                return True
        except ValueError:
            continue
    return False


# ---------------------------------------------------------------------------
# Log parsing and embedding metrics


_WEIGHT_RE = re.compile(
    r"mmproj \[(?P<tech>[^\]]+)\]: weight arena (?P<legacy>[0-9.]+) MB \(legacy FP16\) "
    r"-> (?P<arena>[0-9.]+) MB \(INT8 block-32 FP32 scales\), saved (?P<saved>[0-9.]+) MB"
)
_SCRATCH_RE = re.compile(
    r"mmproj \[(?P<tech>[^\]]+)\]: scratch (?P<scratch>[0-9.]+) MB \(legacy "
    r"(?P<legacy>[0-9.]+) MB, no A8\), net VRAM saved (?P<net>-?[0-9.]+) MB"
)
_ENCODE_RE = re.compile(
    r"vision encode (?P<w>\d+)x(?P<h>\d+) -> (?P<floats>\d+) floats in (?P<ms>[0-9.]+) ms"
)
_LOADED_RE = re.compile(
    r"vision: loaded (?P<file>\S+) \((?P<layers>\d+)L hidden=(?P<hidden>\d+) "
    r"heads=(?P<heads>\d+) merge=(?P<merge>\d+) out=(?P<out>\d+), (?P<mb>[0-9.]+) MB VRAM\)"
)
_SHAPE_RE = re.compile(
    r"mmproj \[(?P<tech>[^\]]+)\]: shape (?P<name>\S+) rows=(?P<rows>\d+) "
    r"cols=(?P<cols>\d+) bytes=(?P<bytes>\d+)"
)


def parse_weight_reports(stderr: str) -> list[dict[str, Any]]:
    out = []
    for m in _WEIGHT_RE.finditer(stderr):
        d = m.groupdict()
        out.append({"tech": d["tech"], "legacy": float(d["legacy"]),
                    "arena": float(d["arena"]), "saved": float(d["saved"])})
    return out


def parse_scratch_reports(stderr: str) -> list[dict[str, Any]]:
    out = []
    for m in _SCRATCH_RE.finditer(stderr):
        d = m.groupdict()
        out.append({"tech": d["tech"], "scratch": float(d["scratch"]),
                    "legacy": float(d["legacy"]), "net": float(d["net"])})
    return out


def parse_shape_reports(stderr: str) -> list[dict[str, Any]]:
    out = []
    for m in _SHAPE_RE.finditer(stderr):
        d = m.groupdict()
        out.append({"tech": d["tech"], "name": d["name"], "rows": int(d["rows"]),
                    "cols": int(d["cols"]), "bytes": int(d["bytes"])})
    return out


def parse_loaded_reports(stderr: str) -> list[dict[str, Any]]:
    out = []
    for m in _LOADED_RE.finditer(stderr):
        d = m.groupdict()
        out.append({"file": d["file"], "layers": int(d["layers"]),
                    "hidden": int(d["hidden"]), "heads": int(d["heads"]),
                    "merge": int(d["merge"]), "out": int(d["out"]),
                    "mb": float(d["mb"])})
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    aa = float(np.dot(a, a))
    bb = float(np.dot(b, b))
    if aa == 0.0 or bb == 0.0:
        return 1.0 if aa == bb else 0.0
    return float(np.dot(a, b) / math.sqrt(aa * bb))


def embedding_metrics(ref: np.ndarray, got: np.ndarray) -> dict[str, float]:
    if ref.shape != got.shape:
        raise ValueError(f"embedding shape changed: {ref.shape} vs {got.shape}")
    ref64 = ref.astype(np.float64)
    got64 = got.astype(np.float64)
    dot = np.sum(ref64 * got64, axis=1)
    nr = np.linalg.norm(ref64, axis=1)
    ng = np.linalg.norm(got64, axis=1)
    denom = nr * ng
    per_tok = np.ones_like(dot)
    nz = denom > 0
    per_tok[nz] = dot[nz] / denom[nz]
    diff = got64 - ref64
    ref_norm = float(np.linalg.norm(ref64))
    return {
        "cosine": cosine(ref64, got64),
        "min_token_cosine": float(np.min(per_tok)) if per_tok.size else 1.0,
        "rel_l2": float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0 else 0.0,
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
    }


# ---------------------------------------------------------------------------
# Deterministic RGB fixtures (no external image files needed)


_FONT: dict[str, list[str]] = {
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    " ": ["00000"] * 7,
}


def _draw_text(arr: np.ndarray, text: str, color: tuple[int, int, int] = (15, 15, 15)) -> None:
    h, w = arr.shape[:2]
    lines = text.split("\n")
    max_cols = max(len(line) * 6 - 1 for line in lines)
    total_rows = len(lines) * 7 + (len(lines) - 1) * 2
    scale = max(1, min(int(w * 0.80 / max_cols), int(h * 0.55 / total_rows)))
    block_w = scale * max_cols
    block_h = scale * total_rows
    ox = (w - block_w) // 2
    oy = (h - block_h) // 2
    for li, line in enumerate(lines):
        y0 = oy + li * (7 + 2) * scale
        x = ox
        for ch in line:
            glyph = _FONT.get(ch, _FONT[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        arr[y0 + gy * scale:y0 + (gy + 1) * scale,
                            x + gx * scale:x + (gx + 1) * scale] = color
            x += 6 * scale


def make_rgb(w: int, h: int, tag: str) -> np.ndarray:
    """Return a deterministic [H,W,3] uint8 image for a named pattern.

    ``photo`` is a smooth gradient with colored shapes and mild noise; ``text``
    is a high-contrast OCR-like card; ``grid`` is a 4x4 colored chart; other
    tags produce deterministic pseudo-random/structured images.
    """
    if w <= 0 or h <= 0:
        raise ValueError("image dimensions must be positive")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(1, w - 1)
    yn = yy / max(1, h - 1)
    rng = np.random.default_rng(zlib.crc32(tag.encode("utf-8")) & 0xFFFFFFFF)

    if tag == "text":
        img = np.full((h, w, 3), 242, dtype=np.uint8)
        img[: max(1, h // 24), :] = (25, 25, 80)
        img[-max(1, h // 24):, :] = (25, 25, 80)
        _draw_text(img, "VISION\n42", (10, 10, 10))
        return img

    if tag == "grid":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        palette = np.array([
            [230, 40, 40], [40, 160, 70], [40, 80, 220], [230, 190, 40],
            [180, 60, 200], [30, 30, 30], [240, 240, 240], [30, 180, 200],
        ], dtype=np.uint8)
        for gy in range(4):
            for gx in range(4):
                a = gy * w // 4
                b = (gy + 1) * w // 4
                c = gx * h // 4
                d = (gx + 1) * h // 4
                img[a:b, c:d] = palette[(gy * 7 + gx * 3) % len(palette)]
        lw = max(1, min(w, h) // 64)
        for k in range(5):
            y = min(h - 1, k * h // 4)
            x = min(w - 1, k * w // 4)
            img[max(0, y - lw):min(h, y + lw), :] = 0
            img[:, max(0, x - lw):min(w, x + lw)] = 0
        return img

    if tag == "photo":
        r = 70 + 120 * xn + 40 * np.sin(yn * 9.0) + rng.normal(0, 6, (h, w))
        g = 50 + 130 * yn + 30 * np.cos(xn * 7.0) + rng.normal(0, 6, (h, w))
        b = 80 + 100 * (1 - xn) + 60 * yn + rng.normal(0, 6, (h, w))
        img = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
        # A few geometric objects so the encoder sees edges and color patches.
        ry, rx = h * 0.25, w * 0.25
        cy, cx = h * 0.35, w * 0.35
        yy2, xx2 = np.ogrid[0:h, 0:w]
        circle = ((yy2 - cy) / ry) ** 2 + ((xx2 - cx) / rx) ** 2 <= 1.0
        img[circle] = (235, 215, 60)
        img[int(h * 0.62):int(h * 0.82), int(w * 0.55):int(w * 0.88)] = (30, 100, 190)
        img[int(h * 0.12):int(h * 0.28), int(w * 0.68):int(w * 0.92)] = (200, 55, 65)
        return img

    # Generic deterministic pattern for repeat/perf tests.
    noise = rng.integers(0, 80, size=(h, w, 3), dtype=np.uint8)
    base = np.stack([
        90 + 110 * xn + 20 * np.sin(yn * 8),
        70 + 120 * yn + 25 * np.cos(xn * 6),
        110 + 70 * ((xx // 16 + yy // 16) % 2),
    ], axis=-1).clip(0, 255).astype(np.uint8)
    return (base.astype(np.uint16) + noise.astype(np.uint16)).clip(0, 255).astype(np.uint8)


def _rgb_bytes(w: int, h: int, tag: str) -> bytes:
    return np.ascontiguousarray(make_rgb(w, h, tag)).tobytes()


# ---------------------------------------------------------------------------
# Engine probe and C++ driver helpers


@dataclass
class ProbeResult:
    stderr: str
    stdout: str
    emb: np.ndarray
    wall_s: float
    encode_ms: float | None


_PROBE_CACHE: dict[tuple[Any, ...], ProbeResult] = {}


def _expected_tokens(w: int, h: int) -> int:
    return (w // 32) * (h // 32)


def _read_embeddings(path: Path, w: int, h: int) -> np.ndarray:
    units = _expected_tokens(w, h)
    expected = units * 2048
    size = path.stat().st_size
    if size != expected * 4:
        raise AssertionError(
            f"embedding size mismatch for {w}x{h}: got {size} bytes, expected "
            f"{expected * 4} ({units} tokens x 2048)")
    arr = np.fromfile(path, dtype="<f4")
    return arr.reshape(units, 2048)


def run_probe(engine: Path, spv: Path, mmproj: Path, w: int, h: int, tag: str,
              extra_env: dict[str, str] | None = None, timeout: float = 600,
              cache: bool = True) -> ProbeResult:
    key = (str(engine), str(spv), str(mmproj), w, h, tag,
           tuple(sorted((extra_env or {}).items())))
    if cache and key in _PROBE_CACHE:
        return _PROBE_CACHE[key]

    with tempfile.TemporaryDirectory(prefix="vit_w8a16_probe_") as td:
        td_path = Path(td)
        rgb_path = td_path / "image.rgb"
        out_path = td_path / "out.f32"
        rgb_path.write_bytes(_rgb_bytes(w, h, tag))
        cmd = [str(engine), "--spv", str(spv), "--mmproj", str(mmproj),
               "--probe-vision", str(rgb_path), str(w), str(h), str(out_path)]
        t0 = time.monotonic()
        cp = _run(cmd, env=_clean_env(extra_env), timeout=timeout)
        wall = time.monotonic() - t0
        if cp.returncode != 0:
            raise AssertionError(
                f"probe failed (rc={cp.returncode}) for {w}x{h} tag={tag}:\n"
                f"cmd: {' '.join(cmd)}\n{cp.stderr}\n{cp.stdout}")
        emb = _read_embeddings(out_path, w, h)
        m = _ENCODE_RE.search(cp.stderr)
        encode_ms = None
        if m:
            if (int(m["w"]), int(m["h"])) != (w, h) or int(m["floats"]) != emb.size:
                raise AssertionError(f"unexpected encode log line: {m.group(0)}")
            encode_ms = float(m["ms"])
        else:
            raise AssertionError(f"missing 'vision encode' line in stderr:\n{cp.stderr}")
        result = ProbeResult(cp.stderr, cp.stdout, emb, wall, encode_ms)
    if cache:
        _PROBE_CACHE[key] = result
    return result


_ENCODED_LINE_RE = re.compile(
    r"^encoded (?P<idx>\d+) (?P<w>\d+)x(?P<h>\d+) -> (?P<floats>\d+) floats in (?P<ms>[0-9.]+) ms$",
    re.MULTILINE,
)


@dataclass
class ToolResult:
    stderr: str
    stdout: str
    arrays: list[np.ndarray]
    timings_ms: list[float]
    wall_s: float


def _parse_spec(spec: str) -> tuple[int, int, str]:
    dims, tag = spec.split(":", 1)
    w, h = dims.lower().split("x", 1)
    return int(w), int(h), tag


def run_vision_tool(tool: Path, spv: Path, mmproj: Path, specs: list[str],
                    extra_env: dict[str, str] | None = None, timeout: float = 600) -> ToolResult:
    with tempfile.TemporaryDirectory(prefix="vit_w8a16_tool_") as td:
        td_path = Path(td)
        cmd = [str(tool), str(spv), str(mmproj), str(td_path)] + list(specs)
        t0 = time.monotonic()
        cp = _run(cmd, env=_clean_env(extra_env), timeout=timeout)
        wall = time.monotonic() - t0
        if cp.returncode != 0:
            raise AssertionError(
                f"test_vit_vision failed (rc={cp.returncode}):\n"
                f"cmd: {' '.join(cmd)}\n{cp.stderr}\n{cp.stdout}")
        lines = list(_ENCODED_LINE_RE.finditer(cp.stdout))
        if len(lines) != len(specs):
            raise AssertionError(
                f"expected {len(specs)} encoded lines, got {len(lines)}:\n{cp.stdout}\n{cp.stderr}")
        arrays: list[np.ndarray] = []
        timings: list[float] = []
        for idx, (line, spec) in enumerate(zip(lines, specs)):
            w, h, _ = _parse_spec(spec)
            if int(line["idx"]) != idx or (int(line["w"]), int(line["h"])) != (w, h):
                raise AssertionError(f"bad encoded line: {line.group(0)}")
            units = _expected_tokens(w, h)
            if int(line["floats"]) != units * 2048:
                raise AssertionError(f"bad float count in: {line.group(0)}")
            arr = np.fromfile(td_path / f"{idx}.f32", dtype="<f4")
            if arr.size != units * 2048:
                raise AssertionError(f"output {idx} has {arr.size} floats, expected {units * 2048}")
            arrays.append(arr.reshape(units, 2048))
            timings.append(float(line["ms"]))
        return ToolResult(cp.stderr, cp.stdout, arrays, timings, wall)


# ---------------------------------------------------------------------------
# Unit tests that need neither GPU nor model files


class TestVitW8A16ReportParsing(unittest.TestCase):
    def test_parses_full_load_report(self):
        log = (
            "mmproj [quant+w8a16]: weight arena 888.9 MB (legacy FP16) -> 555.0 MB "
            "(INT8 block-32 FP32 scales), saved 333.8 MB\n"
            "mmproj [quant+w8a16]: scratch 271.1 MB (legacy 271.1 MB, no A8), "
            "net VRAM saved 333.8 MB\n"
            "vision encode 1024x1024 -> 2097152 floats in 12.34 ms\n"
        )
        weights = parse_weight_reports(log)
        scratch = parse_scratch_reports(log)
        self.assertEqual(len(weights), 1)
        self.assertEqual(weights[0]["tech"], "quant+w8a16")
        self.assertAlmostEqual(weights[0]["legacy"], 888.9)
        self.assertAlmostEqual(weights[0]["arena"], 555.0)
        self.assertAlmostEqual(weights[0]["saved"], 333.8)
        self.assertEqual(len(scratch), 1)
        self.assertEqual(scratch[0]["tech"], "quant+w8a16")
        # W8A16 keeps the master scratch layout, so scratch == legacy.
        self.assertAlmostEqual(scratch[0]["scratch"], scratch[0]["legacy"])
        self.assertAlmostEqual(scratch[0]["net"], weights[0]["saved"])
        m = _ENCODE_RE.search(log)
        self.assertIsNotNone(m)
        self.assertEqual((int(m["w"]), int(m["h"]), int(m["floats"])), (1024, 1024, 2097152))

    def test_parses_multiple_scratch_growth_lines(self):
        log = "\n".join([
            "mmproj [1]: scratch 4.2 MB (legacy 4.2 MB, no A8), net VRAM saved 333.8 MB",
            "mmproj [1]: scratch 271.1 MB (legacy 271.1 MB, no A8), net VRAM saved 333.8 MB",
        ])
        scratch = parse_scratch_reports(log)
        self.assertEqual(len(scratch), 2)
        self.assertEqual(scratch[0]["tech"], "1")
        self.assertLess(scratch[0]["scratch"], scratch[1]["scratch"])

    def test_parses_shape_reports(self):
        log = (
            "mmproj [quant+w8a16]: shape v.blk.1.attn_qkv.weight rows=3456 cols=1152 "
            "bytes=4478976\n"
            "mmproj [quant+w8a16]: shape mm.0.weight rows=4608 cols=4608 bytes=42467328\n"
            "mmproj [quant+w8a16]: shapes 2 tensors, 46946304 bytes\n"
        )
        shapes = parse_shape_reports(log)
        self.assertEqual(len(shapes), 2)
        self.assertEqual(shapes[0], {"tech": "quant+w8a16", "name": "v.blk.1.attn_qkv.weight",
                                     "rows": 3456, "cols": 1152, "bytes": 4478976})
        self.assertEqual(shapes[1]["name"], "mm.0.weight")
        self.assertEqual((shapes[1]["rows"], shapes[1]["cols"]), (4608, 4608))

    def test_fixture_patterns_are_deterministic_and_distinct(self):
        a = make_rgb(64, 64, "photo")
        b = make_rgb(64, 64, "photo")
        t = make_rgb(64, 64, "text")
        g = make_rgb(64, 64, "grid")
        self.assertEqual(a.shape, (64, 64, 3))
        self.assertEqual(a.dtype, np.uint8)
        np.testing.assert_array_equal(a, b)
        # Different patterns must actually differ substantially.
        self.assertGreater(float(np.abs(a.astype(int) - t.astype(int)).mean()), 15.0)
        self.assertGreater(float(np.abs(a.astype(int) - g.astype(int)).mean()), 15.0)
        # Non-square fixtures keep exact H,W order.
        self.assertEqual(make_rgb(32, 64, "text").shape, (64, 32, 3))

    def test_embedding_metrics(self):
        rng = np.random.default_rng(7)
        ref = rng.normal(size=(5, 16)).astype(np.float32)
        m = embedding_metrics(ref, ref)
        self.assertAlmostEqual(m["cosine"], 1.0, places=6)
        self.assertAlmostEqual(m["min_token_cosine"], 1.0, places=6)
        self.assertAlmostEqual(m["rel_l2"], 0.0)
        noisy = ref + rng.normal(scale=0.05, size=ref.shape).astype(np.float32)
        m2 = embedding_metrics(ref, noisy)
        self.assertGreater(m2["cosine"], 0.99)
        self.assertGreater(m2["max_abs"], 0.0)


# ---------------------------------------------------------------------------
# GPU kernel-level checks


_GPU_REASON = "no /dev/dri GPU device (set VIT_GPU=1 to force)"


class _GpuTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _gpu_available():
            raise unittest.SkipTest(_GPU_REASON)


class TestVitW8A16Kernel(_GpuTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.test_bin = _test_bin("VIT_TEST_BIN", "test_vit_w8a16")
        cls.spv = _spv_path()
        if not cls.test_bin.exists():
            raise unittest.SkipTest(f"missing {cls.test_bin}; run make")
        if not cls.spv.is_dir():
            raise unittest.SkipTest(f"missing SPIR-V directory {cls.spv}; run make")
        if not (cls.spv / "vit_gemm_f16.spv").exists() and \
                not (cls.spv / "vit_gemm_f16_rdna2.spv").exists():
            raise unittest.SkipTest(f"no vit_gemm_f16 SPIR-V files under {cls.spv}")

    def test_kernel_matches_vit_gemm_f16(self):
        t = os.environ.get("VIT_TEST_T", "257")
        cp = _run([str(self.test_bin), str(self.spv), t], timeout=300)
        self.assertEqual(cp.returncode, 0,
                         f"test_vit_w8a16 failed rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
        self.assertIn("ALL PASS", cp.stdout)
        self.assertNotIn("SOME FAILED", cp.stdout)
        # Each line: shape N K T mode dtype cos max|d| status, where dtype is
        # f16 (scale == 0 sentinel) or i8 (INT8 codes + FP32 block scales).
        line_re = re.compile(
            r"^(?P<shape>\S+)\s+N=(?P<N>\d+)\s+K=(?P<K>\d+)\s+T=(?P<T>\d+)\s+"
            r"(?P<mode>bias(?:\+res)?)\s+(?P<dtype>f16|i8)\s+cos=(?P<cos>[0-9.]+)\s+"
            r"max\|d\|=(?P<maxd>[0-9.eE+-]+)\s+(?P<status>PASS|FAIL)$")
        # Legacy ffPad = 4320 (not 4352): FFN hidden 4304 -> 4320.
        expected = {
            "attn_qkv": (3456, 1152), "attn_out": (1152, 1152),
            "ffn_up": (4320, 1152), "ffn_down": (1152, 4320),
            "mm.0": (4608, 4608), "mm.2": (2048, 4608),
        }
        quant_shapes = {"attn_qkv", "attn_out", "ffn_up", "ffn_down"}
        # The probe runs T in {1, 256, tArg}; every printed line must pass and
        # the requested tArg must be covered for each (shape, dtype, mode).
        seen: dict[tuple[str, str, str, int], tuple[int, int, float]] = {}
        for raw in cp.stdout.splitlines():
            line = raw.strip()
            if not line:
                continue
            m = line_re.match(line)
            if not m:
                continue
            shape = m["shape"]
            mode = m["mode"]
            dtype = m["dtype"]
            self.assertIn(shape, expected, f"unexpected shape in: {line}")
            self.assertEqual((int(m["N"]), int(m["K"])), expected[shape], line)
            self.assertEqual(m["status"], "PASS", line)
            c = float(m["cos"])
            self.assertGreaterEqual(c, 0.998, line)
            seen[(shape, dtype, mode, int(m["T"]))] = (int(m["N"]), int(m["K"]), c)
        for shape in expected:
            # Quantized shapes run FP16-sentinel and INT8 modes; the FP16
            # merger shapes (mm.0/mm.2) only run the FP16 modes.
            dtypes = ("f16", "i8") if shape in quant_shapes else ("f16",)
            for dtype in dtypes:
                for mode in ("bias", "bias+res"):
                    self.assertIn((shape, dtype, mode, int(t)), seen,
                                  f"missing kernel result for {shape} {dtype} {mode} "
                                  f"T={t}: {cp.stdout}")


# ---------------------------------------------------------------------------
# Probe-based load report, accuracy, scratch/reuse and error handling


def _available_mmprojs() -> list[tuple[str, Path]]:
    override = _env_path("VIT_MMPROJ")
    if override:
        return [(_mmproj_label(override), override)] if override.is_file() else []
    found: list[tuple[str, Path]] = []
    for kind in ("F16", "BF16"):
        p = _default_mmproj(kind)
        if p and p.is_file():
            found.append((kind, p))
    return found


def _parse_sizes(raw: str | None, include_2048: bool = False) -> list[tuple[int, int]]:
    if not raw:
        raw = "32x32,32x64,64x32,64x64,256x256,512x512,1024x1024"
        if include_2048 and os.environ.get("VIT_TEST_2048", "").strip().lower() in (
                "1", "true", "yes"):
            raw += ",2048x2048"
    out: list[tuple[int, int]] = []
    for item in raw.split(","):
        item = item.strip().lower()
        if not item:
            continue
        w, h = item.split("x", 1)
        w_i, h_i = int(w.strip()), int(h.strip())
        if w_i % 32 or h_i % 32 or w_i <= 0 or h_i <= 0:
            raise ValueError(f"bad VIT_TEST_SIZES entry {item!r}: must be multiples of 32")
        out.append((w_i, h_i))
    return out


class TestVitW8A16ProbeIntegration(_GpuTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine = _engine_path()
        cls.spv = _spv_path()
        cls.mmprojs = _available_mmprojs()
        if not cls.engine.is_file():
            raise unittest.SkipTest(f"missing engine {cls.engine}; run make")
        if not cls.spv.is_dir():
            raise unittest.SkipTest(f"missing SPIR-V directory {cls.spv}; run make")
        if not cls.mmprojs:
            raise unittest.SkipTest(
                "no mmproj-F16.gguf/mmproj-BF16.gguf found; place one under models/ "
                "or set VIT_MMPROJ to the projector GGUF")

    def test_load_report_and_vram_math(self):
        rows = []
        for kind, mmproj in self.mmprojs:
            with self.subTest(mmproj=kind):
                res = run_probe(self.engine, self.spv, mmproj, 1024, 1024, "photo",
                                {"LOAD_MMPROJ": "quant+w8a16"})
                self.assertTrue(np.isfinite(res.emb).all(), f"{kind}: non-finite embeddings")
                loaded = parse_loaded_reports(res.stderr)
                self.assertEqual(len(loaded), 1, res.stderr)
                self.assertEqual(loaded[0]["hidden"], 1152)
                self.assertEqual(loaded[0]["layers"], 27)
                self.assertEqual(loaded[0]["out"], 2048)

                weights = parse_weight_reports(res.stderr)
                self.assertEqual(len(weights), 1, f"expected one weight arena report:\n{res.stderr}")
                w = weights[0]
                self.assertEqual(w["tech"], "quant+w8a16")
                self.assertGreater(w["legacy"], w["arena"])
                self.assertAlmostEqual(w["saved"], w["legacy"] - w["arena"], delta=0.25)
                # Fixed Qwen4 ViT layout: blk.0, the final blk.26 and the merger
                # (mm.0/mm.2) stay FP16; the remaining 25 blocks are INT8 with
                # FP32 32-column block scales: legacy arena ~888.9 MB, new
                # arena ~555.0 MB, saving ~333.8 MB.
                self.assertGreater(w["legacy"], 875.0)
                self.assertLess(w["legacy"], 905.0)
                self.assertGreater(w["arena"], 548.0)
                self.assertLess(w["arena"], 562.0)
                self.assertGreater(w["saved"], 325.0)
                self.assertLess(w["saved"], 342.0)

                scratch = parse_scratch_reports(res.stderr)
                self.assertEqual(len(scratch), 1, f"expected one scratch report:\n{res.stderr}")
                s = scratch[0]
                self.assertEqual(s["tech"], "quant+w8a16")
                # W8A16 keeps the master scratch layout exactly (no A8 buffer,
                # ffPad 4320), so scratch == legacy and net == weight saving.
                self.assertAlmostEqual(s["scratch"], s["legacy"], delta=0.25)
                self.assertAlmostEqual(s["net"], w["saved"], delta=0.25)
                self.assertGreater(s["net"], 325.0)
                self.assertLess(s["net"], 342.0)
                rows.append((kind, w, s))
        print("\nLOAD_MMPROJ memory report:")
        for kind, w, s in rows:
            print(f"  {kind}: arena {w['legacy']:.1f} -> {w['arena']:.1f} MB "
                  f"(saved {w['saved']:.1f}); scratch {s['scratch']:.1f} MB "
                  f"(unchanged); net {s['net']:.1f} MB")

    def test_load_report_env_switching(self):
        kind, mmproj = self.mmprojs[0]
        tag = "photo"
        res_none = run_probe(self.engine, self.spv, mmproj, 64, 64, tag, {})
        res_zero = run_probe(self.engine, self.spv, mmproj, 64, 64, tag, {"LOAD_MMPROJ": "0"})
        res_tech = run_probe(self.engine, self.spv, mmproj, 64, 64, tag,
                             {"LOAD_MMPROJ": "quant+w8a16"})
        res_one = run_probe(self.engine, self.spv, mmproj, 64, 64, tag, {"LOAD_MMPROJ": "1"})
        res_shape = run_probe(self.engine, self.spv, mmproj, 64, 64, tag,
                              {"LOAD_MMPROJ": "quant+w8a16", "SHAPE_MMPROJ": "1"})
        for label, res in (("unset", res_none), ("0", res_zero)):
            self.assertEqual(parse_weight_reports(res.stderr), [],
                             f"unexpected load report with LOAD_MMPROJ {label}:\n{res.stderr}")
            self.assertEqual(parse_scratch_reports(res.stderr), [],
                             f"unexpected scratch report with LOAD_MMPROJ {label}:\n{res.stderr}")
        self.assertTrue(parse_weight_reports(res_tech.stderr))
        self.assertEqual(parse_weight_reports(res_tech.stderr)[0]["tech"], "quant+w8a16")
        self.assertTrue(parse_scratch_reports(res_tech.stderr))
        self.assertTrue(parse_weight_reports(res_one.stderr),
                        "LOAD_MMPROJ=1 should still enable the report")
        self.assertEqual(parse_weight_reports(res_one.stderr)[0]["tech"], "1")
        shapes = parse_shape_reports(res_shape.stderr)
        by_name = {sh["name"]: sh for sh in shapes}
        self.assertIn("v.blk.1.attn_qkv.weight", by_name)
        self.assertEqual(by_name["v.blk.1.attn_qkv.weight"]["rows"], 3456)
        self.assertEqual(by_name["v.blk.1.attn_qkv.weight"]["cols"], 1152)
        self.assertEqual(by_name["v.blk.1.attn_qkv.weight"]["tech"], "quant+w8a16")
        self.assertIn("mm.0.weight", by_name)
        self.assertEqual((by_name["mm.0.weight"]["rows"], by_name["mm.0.weight"]["cols"]),
                         (4608, 4608))
        # Reporting must not alter the numerical result (all runs use W8A16).
        for other in (res_zero, res_tech, res_one, res_shape):
            np.testing.assert_allclose(other.emb, res_none.emb, rtol=0, atol=1e-6)

    def test_encoder_accuracy_matches_fp16_baseline(self):
        baseline = _baseline_engine()
        if not baseline or not baseline.is_file():
            self.skipTest("no baseline engine; build it with tools/build_vit_baseline.sh "
                          "or set VIT_BASELINE_ENGINE")
        baseline_spv = _baseline_spv(baseline)
        if not baseline_spv or not baseline_spv.is_dir():
            self.skipTest(f"no baseline SPIR-V next to {baseline}; rebuild with "
                          "tools/build_vit_baseline.sh or set VIT_BASELINE_SPV")
        # Prefer F16 (same weights as the legacy docs); otherwise use BF16.
        kind, mmproj = next(((k, p) for k, p in self.mmprojs if k == "F16"),
                            self.mmprojs[0])
        sizes = _parse_sizes(os.environ.get("VIT_TEST_SIZES"), include_2048=True)
        cases: list[tuple[int, int, str]] = [(w, h, "photo") for w, h in sizes]
        # A second, high-contrast/OCR-like image exercises different activation
        # outlier distributions.
        for w, h in ((256, 256), (1024, 1024)):
            if (w, h) in sizes:
                cases.append((w, h, "text"))

        rows = []
        cache_ref: dict[tuple[int, int, str], np.ndarray] = {}
        for w, h, tag in cases:
            with self.subTest(size=f"{w}x{h}", tag=tag):
                ref = run_probe(baseline, baseline_spv, mmproj, w, h, tag, {})
                new = run_probe(self.engine, self.spv, mmproj, w, h, tag, {})
                for label, arr in (("baseline", ref.emb), ("new", new.emb)):
                    self.assertTrue(np.isfinite(arr).all(),
                                    f"{label} {w}x{h}/{tag}: NaN/Inf in embeddings")
                    self.assertEqual(arr.shape, (_expected_tokens(w, h), 2048))
                m = embedding_metrics(ref.emb, new.emb)
                cache_ref[(w, h, tag)] = new.emb
                rows.append((w, h, tag, m))
                self.assertGreaterEqual(
                    m["cosine"], 0.998,
                    f"{w}x{h}/{tag}: global cosine {m['cosine']:.6f} < 0.998 "
                    f"(max_abs={m['max_abs']:.4g})")
                self.assertGreaterEqual(
                    m["min_token_cosine"], 0.98,
                    f"{w}x{h}/{tag}: min per-token cosine {m['min_token_cosine']:.6f} < 0.98")
                self.assertLess(m["rel_l2"], 0.16, f"{w}x{h}/{tag}: rel_l2 too high")

        if (1024, 1024, "text") in cache_ref and (1024, 1024, "photo") in cache_ref:
            distinct = cosine(cache_ref[(1024, 1024, "photo")],
                              cache_ref[(1024, 1024, "text")])
            self.assertLess(distinct, 0.999,
                            "photo and OCR-like text produced nearly identical embeddings")
        print(f"\nEncoder accuracy vs legacy FP16 ({kind}, {mmproj.name}):")
        print("  size       tag    tokens  global_cos  min_tok_cos  rel_l2   max_abs")
        for w, h, tag, m in rows:
            print(f"  {w:4d}x{h:<4d} {tag:6s} {_expected_tokens(w, h):6d} "
                  f"{m['cosine']:11.6f} {m['min_token_cosine']:12.6f} "
                  f"{m['rel_l2']:8.5f} {m['max_abs']:8.4g}")

    def test_scratch_reuse_sequence_repeat_and_fresh_match(self):
        tool = _test_bin("VIT_VISION_TOOL", "test_vit_vision")
        if not tool.is_file():
            self.skipTest(f"missing {tool}; run make")
        kind, mmproj = self.mmprojs[0]
        seq = ["32x32:a", "1024x1024:a", "256x256:a"] + ["1024x1024:a"] * 5
        seq_res = run_vision_tool(tool, self.spv, mmproj, seq,
                                  {"LOAD_MMPROJ": "quant+w8a16"})
        self.assertEqual(len(parse_weight_reports(seq_res.stderr)), 1,
                         f"weight arena should be reported once:\n{seq_res.stderr}")
        scratch = parse_scratch_reports(seq_res.stderr)
        # 32x32 allocates the minimum P=64 scratch, 1024x1024 grows it to
        # P=4096; 256x256 and all repeated 1024x1024 encodes must reuse it.
        self.assertEqual(len(scratch), 2,
                         f"expected 2 scratch allocations (64 then 4096 patches), got "
                         f"{len(scratch)}:\n{seq_res.stderr}")
        self.assertLess(scratch[0]["scratch"], scratch[1]["scratch"])
        # No A8 scratch in W8A16: reported scratch always equals the legacy size.
        self.assertAlmostEqual(scratch[1]["scratch"], scratch[1]["legacy"], delta=0.25)

        # Same image at different sequence positions and repeated encodes must
        # be bit-identical. Indices 1,3,4,5,6,7 are all 1024x1024:a.
        first = seq_res.arrays[1]
        self.assertEqual(first.shape, (_expected_tokens(1024, 1024), 2048))
        for idx in range(3, len(seq)):
            self.assertTrue(np.array_equal(first, seq_res.arrays[idx]),
                            f"repeat index {idx} differs from first 1024x1024 encode")
        self.assertTrue(np.isfinite(seq_res.arrays[0]).all())
        self.assertEqual(seq_res.arrays[0].shape, (1, 2048))  # 32x32 -> 1 merged token
        self.assertEqual(seq_res.arrays[2].shape, (64, 2048))  # 256x256 -> 64 tokens

        # A fresh process encoding the same image must match the sequence run.
        fresh = run_vision_tool(tool, self.spv, mmproj, ["1024x1024:a"], {})
        self.assertTrue(np.array_equal(first, fresh.arrays[0]),
                        "1024x1024 output depends on earlier scratch growth / history")

    def test_layers_per_submit_consistency(self):
        tool = _test_bin("VIT_VISION_TOOL", "test_vit_vision")
        if not tool.is_file():
            self.skipTest(f"missing {tool}; run make")
        _, mmproj = self.mmprojs[0]
        specs = ["256x256:s", "512x512:s"]
        one = run_vision_tool(tool, self.spv, mmproj, specs,
                              {"ENGINE_VIT_LAYERS_PER_SUBMIT": "1"})
        zero = run_vision_tool(tool, self.spv, mmproj, specs,
                               {"ENGINE_VIT_LAYERS_PER_SUBMIT": "0"})
        for idx, (a, b) in enumerate(zip(one.arrays, zero.arrays)):
            self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
            c = cosine(a, b)
            self.assertGreaterEqual(c, 0.999999,
                                    f"layers-per-submit mismatch at spec {specs[idx]}: cos={c}")
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)

    def test_missing_and_truncated_mmproj_errors(self):
        with tempfile.TemporaryDirectory(prefix="vit_w8a16_bad_") as td:
            td_path = Path(td)
            rgb = td_path / "image.rgb"
            rgb.write_bytes(_rgb_bytes(32, 32, "photo"))
            out = td_path / "out.f32"
            missing = td_path / "does-not-exist.gguf"
            cp = _run([str(self.engine), "--spv", str(self.spv), "--mmproj", str(missing),
                       "--probe-vision", str(rgb), "32", "32", str(out)], timeout=120)
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("cannot open mmproj", cp.stderr)

            truncated = td_path / "truncated.gguf"
            truncated.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 8)
            cp2 = _run([str(self.engine), "--spv", str(self.spv), "--mmproj", str(truncated),
                        "--probe-vision", str(rgb), "32", "32", str(out)], timeout=120)
            self.assertNotEqual(cp2.returncode, 0)
            self.assertTrue(
                "truncated mmproj" in cp2.stderr or "mmproj is not GGUF" in cp2.stderr
                or "unsupported mmproj" in cp2.stderr,
                f"unclear error for truncated mmproj:\n{cp2.stderr}")


# ---------------------------------------------------------------------------
# Optional memory sampler using amdgpu sysfs


def _vram_used_paths() -> list[Path]:
    """amdgpu VRAM and GTT counters.

    Discrete GPUs account device allocations in mem_info_vram_used; APUs with
    unified system memory (e.g. Radeon 780M) place them in the GTT pool, so
    sum both counters across every DRM card.
    """
    paths: list[Path] = []
    for pattern in ("card*/device/mem_info_vram_used",
                    "card*/device/mem_info_gtt_used"):
        paths.extend(sorted(Path("/sys/class/drm").glob(pattern)))
    return paths


def _read_vram_used() -> int:
    total = 0
    for p in _vram_used_paths():
        try:
            total += int(p.read_text().strip())
        except (OSError, ValueError):
            pass
    return total


def _wait_vram_settle(max_wait: float = 5.0, quiet_s: float = 0.5) -> None:
    """Wait until prior GPU teardown stops changing the sysfs counters."""
    deadline = time.monotonic() + max_wait
    last = _read_vram_used()
    quiet_since = time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(0.05)
        cur = _read_vram_used()
        if abs(cur - last) > 16_000_000:
            last = cur
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= quiet_s:
            return


class TestVitW8A16ExternalVram(_GpuTestCase):
    def test_peak_vram_drop_measured_from_sysfs(self):
        if os.environ.get("VIT_MEASURE_VRAM", "").strip().lower() not in ("1", "true", "yes"):
            self.skipTest("set VIT_MEASURE_VRAM=1 to sample amdgpu sysfs VRAM")
        paths = _vram_used_paths()
        if not paths:
            self.skipTest("no amdgpu mem_info_vram_used/gtt_used sysfs files")
        baseline = _baseline_engine()
        if not baseline or not baseline.is_file():
            self.skipTest("baseline engine required for external VRAM comparison")
        baseline_spv = _baseline_spv(baseline)
        if not baseline_spv or not baseline_spv.is_dir():
            self.skipTest("baseline SPIR-V directory missing")
        engine = _engine_path()
        spv = _spv_path()
        mms = _available_mmprojs()
        if not mms:
            self.skipTest("mmproj file required")
        _, mmproj = mms[0]
        if not engine.is_file() or not spv.is_dir():
            self.skipTest("new engine/SPIR-V missing")

        sizes = [(1024, 1024)]
        if os.environ.get("VIT_TEST_2048", "").strip().lower() in ("1", "true", "yes"):
            sizes.append((2048, 2048))

        def sample(eng: Path, eng_spv: Path, w: int, h: int,
                   extra: dict[str, str]) -> tuple[int, str]:
            with tempfile.TemporaryDirectory(prefix="vit_w8a16_vram_") as td:
                td_path = Path(td)
                rgb = td_path / "image.rgb"
                out = td_path / "out.f32"
                rgb.write_bytes(_rgb_bytes(w, h, "photo"))
                _wait_vram_settle()
                before = _read_vram_used()
                cmd = [str(eng), "--spv", str(eng_spv), "--mmproj", str(mmproj),
                       "--probe-vision", str(rgb), str(w), str(h), str(out)]
                proc = subprocess.Popen(cmd, cwd=str(ROOT), env=_clean_env(extra),
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                peak = before
                deadline = time.monotonic() + 300
                while proc.poll() is None:
                    peak = max(peak, _read_vram_used())
                    if time.monotonic() > deadline:
                        proc.kill()
                        self.fail(f"probe timed out while sampling VRAM at {w}x{h}")
                    time.sleep(0.01)
                stdout, stderr = proc.communicate()
                if proc.returncode != 0:
                    self.fail(f"probe failed during VRAM sample at {w}x{h}:\n{stderr}\n{stdout}")
                return max(0, peak - before), stderr

        print("\nExternal VRAM+GTT samples (amdgpu sysfs VRAM + GTT):")
        for w, h in sizes:
            with self.subTest(size=f"{w}x{h}"):
                base_delta, base_log = sample(baseline, baseline_spv, w, h, {})
                new_delta, new_log = sample(
                    engine, spv, w, h,
                    {"LOAD_MMPROJ": "quant+w8a16", "SHAPE_MMPROJ": "1"})
                w_report = parse_weight_reports(new_log)[0]
                s = parse_scratch_reports(new_log)[0]
                shapes = parse_shape_reports(new_log)
                self.assertTrue(shapes, "SHAPE_MMPROJ=1 produced no tensor shape report")
                shape_names = {sh["name"] for sh in shapes}
                self.assertIn("v.blk.1.attn_qkv.weight", shape_names)
                self.assertIn("mm.0.weight", shape_names)
                print(f"  {w}x{h}: baseline peak delta {base_delta / 1e6:.1f} MB, "
                      f"new {new_delta / 1e6:.1f} MB, "
                      f"drop {(base_delta - new_delta) / 1e6:.1f} MB "
                      f"(net logged saving {s['net']:.1f} MB; "
                      f"{len(shapes)} shapes reported)")
                # On some APUs/firmware neither counter reflects driver allocations;
                # skip instead of reporting a misleading 0 MB comparison.
                if base_delta < 50_000_000 and new_delta < 50_000_000:
                    self.skipTest(
                        f"amdgpu sysfs VRAM+GTT deltas are not informative on this device "
                        f"({w}x{h}: baseline {base_delta / 1e6:.1f} MB, "
                        f"new {new_delta / 1e6:.1f} MB; logged net saving "
                        f"{s['net']:.1f} MB)")
                # Other processes can perturb sysfs; require a clear directional saving
                # and that the new peak stays within the logged budget plus slack.
                # W8A16 has no extra A8 scratch, so the net saving (~333.8 MB)
                # is the same at every size; keep the floor well below it.
                self.assertGreater(base_delta - new_delta, 250_000_000,
                                   f"{w}x{h}: new path did not reduce peak VRAM+GTT by >250 MB")
                logged_new = (w_report["arena"] + s["scratch"]) * 1e6
                self.assertLess(new_delta, logged_new + 300_000_000,
                                f"{w}x{h}: new peak VRAM exceeds logged arena+scratch by >300 MB")


# ---------------------------------------------------------------------------
# Optional performance comparison against the FP16 baseline


class TestVitW8A16Performance(_GpuTestCase):
    def test_encode_and_load_performance(self):
        if os.environ.get("VIT_PERF", "").strip().lower() not in ("1", "true", "yes"):
            self.skipTest("set VIT_PERF=1 to run performance comparison")
        baseline = _baseline_engine()
        if not baseline or not baseline.is_file():
            self.skipTest("baseline engine missing; run tools/build_vit_baseline.sh")
        baseline_spv = _baseline_spv(baseline)
        if not baseline_spv or not baseline_spv.is_dir():
            self.skipTest("baseline SPIR-V missing")
        baseline_tool = _baseline_tool(baseline)
        if not baseline_tool or not baseline_tool.is_file():
            self.skipTest("baseline test_vit_vision missing; rebuild baseline with "
                          "tools/build_vit_baseline.sh")
        tool = _test_bin("VIT_VISION_TOOL", "test_vit_vision")
        if not tool.is_file():
            self.skipTest("new test_vit_vision missing; run make")
        mmprojs = _available_mmprojs()
        if not mmprojs:
            self.skipTest("no mmproj file")
        _, mmproj = next(((k, p) for k, p in mmprojs if k == "F16"), mmprojs[0])

        raw_sizes = os.environ.get("VIT_PERF_SIZES", "512x512,1024x1024")
        sizes = _parse_sizes(raw_sizes)
        repeats = 6  # one warm-up + five measured warm encodes
        print("\nVision encode timing (warm, median of 5, single loaded model; ABBA order):")
        print("  size         baseline_ms   new_ms   ratio")
        ratios: list[tuple[int, int, float, float, float]] = []
        for w, h in sizes:
            specs = [f"{w}x{h}:perf"] * repeats
            # Run baseline/new in ABBA order so GPU clock or thermal drift
            # between processes affects both paths equally; pool warm samples.
            base_t: list[float] = []
            new_t: list[float] = []
            for label in ("base", "new", "new", "base"):
                if label == "base":
                    r = run_vision_tool(baseline_tool, baseline_spv, mmproj, specs, {})
                    base_t.extend(r.timings_ms[1:])
                else:
                    r = run_vision_tool(tool, _spv_path(), mmproj, specs, {})
                    new_t.extend(r.timings_ms[1:])
            bmed = float(np.median(base_t))
            nmed = float(np.median(new_t))
            ratio = nmed / bmed if bmed > 0 else float("inf")
            ratios.append((w, h, bmed, nmed, ratio))
            print(f"  {w:4d}x{h:<4d} {bmed:12.2f} {nmed:8.2f} {ratio:7.3f}x")
        failures = [
            f"{w}x{h}: encode regressed by {(ratio - 1) * 100:.1f}% "
            f"(baseline {bmed:.2f} ms, new {nmed:.2f} ms)"
            for w, h, bmed, nmed, ratio in ratios if ratio > 1.05]
        self.assertFalse(
            failures,
            "ViT encode exceeds the 1.05x baseline budget:\n  " + "\n  ".join(failures))

        # Record load overhead (process wall minus internal encode time) on a
        # tiny image; baseline loads FP16 directly, new path quantizes on CPU.
        print("\nLoad overhead (wall - encode, 32x32, includes engine startup):")
        for label, eng, eng_spv, extra in (
                ("baseline", baseline, baseline_spv, {}),
                ("new", _engine_path(), _spv_path(), {"LOAD_MMPROJ": "quant+w8a16"})):
            r = run_probe(eng, eng_spv, mmproj, 32, 32, "load", extra, cache=False)
            load_ms = r.wall_s * 1000.0 - (r.encode_ms or 0.0)
            print(f"  {label:8s} {load_ms:8.1f} ms (wall {r.wall_s * 1000:.1f} ms, "
                  f"encode {r.encode_ms or 0.0:.2f} ms)")


# ---------------------------------------------------------------------------
# Optional LLM regression and VLM end-to-end checks


class TestVitW8A16LlmRegression(_GpuTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine = _engine_path()
        cls.spv = _spv_path()
        cls.model = _model_path()
        cls.baseline = _baseline_engine()
        if not cls.engine.is_file():
            raise unittest.SkipTest(f"missing engine {cls.engine}")
        if cls.model is None or not cls.model.exists():
            raise unittest.SkipTest("set VIT_MODEL to a text checkpoint for LLM regression")
        if cls.baseline is None or not cls.baseline.is_file():
            raise unittest.SkipTest("baseline engine missing; run tools/build_vit_baseline.sh")
        cls.baseline_spv = _baseline_spv(cls.baseline)
        if cls.baseline_spv is None or not cls.baseline_spv.is_dir():
            raise unittest.SkipTest("baseline SPIR-V directory missing")

    def test_llm_greedy_decode_matches_baseline(self):
        ids = os.environ.get("VIT_LLM_IDS", "760,6511,314")
        gen = os.environ.get("VIT_LLM_GEN", "4")
        engram = _env_path("VIT_ENGRAM")
        if engram is not None and not engram.is_file():
            self.fail(f"VIT_ENGRAM does not point to an existing file: {engram}")
        with tempfile.TemporaryDirectory(prefix="vit_w8a16_llm_") as td:
            td_path = Path(td)
            outs = {}
            for label, eng, eng_spv in (
                    ("baseline", self.baseline, self.baseline_spv),
                    ("new", self.engine, self.spv)):
                logits_path = td_path / f"{label}.logits"
                cmd = [str(eng), "--spv", str(eng_spv), "--model", str(self.model),
                       "--capacity", str(_model_capacity()),
                       "--ids", ids, "--gen", gen, "--logits", str(logits_path)]
                engram = _env_path("VIT_ENGRAM")
                if engram:
                    cmd += ["--engram", str(engram)]
                cp = _run(cmd, env=_clean_env(), timeout=900)
                self.assertEqual(cp.returncode, 0,
                                 f"{label} LLM regression failed:\n{cp.stderr}\n{cp.stdout}")
                self.assertTrue(logits_path.exists(), f"{label}: missing logits file")
                logits = np.fromfile(logits_path, dtype="<f4")
                self.assertGreater(logits.size, 0)
                outs[label] = (cp.stdout.strip(), logits, cp.stderr)
            base_toks, base_lg, _ = outs["baseline"]
            new_toks, new_lg, new_log = outs["new"]
            self.assertEqual(new_toks, base_toks,
                             f"greedy token stream changed:\nbaseline: {base_toks}\nnew: {new_toks}")
            self.assertEqual(new_lg.shape, base_lg.shape)
            self.assertTrue(np.isfinite(new_lg).all())
            m = embedding_metrics(base_lg.reshape(1, -1), new_lg.reshape(1, -1))
            self.assertGreater(m["cosine"], 0.999999,
                               f"LLM logits changed (cos={m['cosine']:.6f}, "
                               f"max_abs={m['max_abs']:.4g})")
            np.testing.assert_allclose(new_lg, base_lg, rtol=1e-4, atol=1e-4)
            # The new text-only path should not print mmproj reports.
            self.assertEqual(parse_weight_reports(new_log), [])


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _png_data_url(rgb: np.ndarray) -> str:
    try:
        from PIL import Image  # type: ignore
    except Exception as e:  # pragma: no cover - environment dependent
        raise unittest.SkipTest(f"Pillow is required for the E2E image test: {e}")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class TestVitW8A16EndToEnd(_GpuTestCase):
    def test_vlm_chat_with_images_matches_baseline(self):
        if os.environ.get("VIT_E2E", "").strip().lower() not in ("1", "true", "yes"):
            self.skipTest("set VIT_E2E=1 to run the serve.py VLM HTTP end-to-end test")
        model = _model_path()
        if model is None or not model.exists():
            self.skipTest("set VIT_MODEL to a Qwen4 checkpoint directory/GGUF")
        engram = _env_path("VIT_ENGRAM")
        if engram is not None and not engram.is_file():
            self.fail(f"VIT_ENGRAM does not point to an existing file: {engram}")
        baseline = _baseline_engine()
        if not baseline or not baseline.is_file():
            self.skipTest("baseline engine missing; run tools/build_vit_baseline.sh")
        baseline_spv = _baseline_spv(baseline)
        if not baseline_spv or not baseline_spv.is_dir():
            self.skipTest("baseline SPIR-V missing")
        mmprojs = _available_mmprojs()
        if not mmprojs:
            self.skipTest("no mmproj file")
        _, mmproj = mmprojs[0]
        if not _engine_path().is_file() or not _spv_path().is_dir():
            self.skipTest("new engine/SPIR-V missing")
        try:
            import PIL  # noqa: F401
        except Exception:
            self.skipTest("Pillow is required for the E2E image test")

        images = [
            ("photo", "Describe the main colors and shapes in this image in one sentence."),
            ("text", "Read the text in the image. Reply with only the text."),
            ("grid", "Describe the grid layout and its dominant colors in one sentence."),
        ]
        # 384x384 becomes a 12x12 merged-token grid, too coarse for the 5x7
        # glyphs in the OCR card; 768x768 gives 24x24 tokens and legible OCR.
        payloads = []
        for tag, prompt in images:
            rgb = make_rgb(768, 768, tag)
            payloads.append((tag, prompt, rgb))

        def run_server(engine: Path, spv: Path, extra_env: dict[str, str]) -> dict[str, Any]:
            port = _free_port()
            base_url = f"http://127.0.0.1:{port}"
            log_fd, log_name = tempfile.mkstemp(prefix="vit_w8a16_server_", suffix=".log")
            os.close(log_fd)
            log_path = Path(log_name)
            log_f = open(log_path, "w", encoding="utf-8")
            cmd = [sys.executable, str(ROOT / "serve.py"),
                   "--model", str(model), "--mmproj", str(mmproj),
                   "--engine", str(engine), "--port", str(port),
                   "--host", "127.0.0.1", "--cache-dir", "",
                   "--capacity", str(_model_capacity()),
                   "--spec-k", "0", "--mtp-vocab", "0", "--no-thinking"]
            engram = _env_path("VIT_ENGRAM")
            if engram:
                cmd += ["--engram", str(engram)]
            env = _clean_env(extra_env)
            # serve.py launches the engine itself; point it at the matching
            # SPIR-V tree when the engine has a sibling spv/ directory.
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_f,
                                    stderr=subprocess.STDOUT, text=True,
                                    start_new_session=True)
            try:
                deadline = time.monotonic() + 300
                ready = False
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    try:
                        with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except (urllib.error.URLError, OSError):
                        time.sleep(0.5)
                if not ready:
                    log_f.flush()
                    tail = log_path.read_text(errors="replace")[-4000:]
                    self.fail(f"server did not become ready (rc={proc.poll()}):\n{tail}")

                results: dict[str, str] = {}
                for tag, prompt, rgb in payloads:
                    body = {
                        "model": "qwen4",
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": _png_data_url(rgb)}},
                        ]}],
                        "temperature": 0,
                        "max_tokens": 64,
                        "enable_thinking": False,
                        "stream": False,
                    }
                    req = urllib.request.Request(
                        base_url + "/v1/chat/completions",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    msg = data["choices"][0]["message"]
                    results[tag] = (msg.get("content") or "").strip()
                    self.assertTrue(results[tag], f"{tag}: empty response: {data}")
                log_f.flush()
                results["__log__"] = log_path.read_text(errors="replace")
                return results
            finally:
                pgid = proc.pid
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        pass
                    proc.wait(timeout=10)
                # serve.py spawns its engine worker in the same process group.
                # Wait for that worker to exit too so its GPU allocations are
                # released before later tests sample VRAM.
                deadline = time.monotonic() + 15
                while _process_group_alive(pgid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if _process_group_alive(pgid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        pass
                    kill_deadline = time.monotonic() + 5
                    while _process_group_alive(pgid) and time.monotonic() < kill_deadline:
                        time.sleep(0.05)
                log_f.close()
                try:
                    log_path.unlink()
                except OSError:
                    pass

        base = run_server(baseline, baseline_spv, {})
        new = run_server(_engine_path(), _spv_path(),
                         {"LOAD_MMPROJ": "quant+w8a16"})
        self.assertIn("mmproj [quant+w8a16]: weight arena", new["__log__"])
        self.assertEqual(parse_weight_reports(base["__log__"]), [])
        for label, res in (("baseline", base), ("new", new)):
            for line in res["__log__"].splitlines():
                if line.startswith("ple:") or "engram" in line.lower():
                    print(f"  {label} log: {line.strip()}")

        # Compare baseline and new answers. Exact equality is expected most of
        # the time, but the hard requirement is semantic equivalence; opt into
        # strict equality with VIT_E2E_STRICT=1.
        import difflib
        print("\nVLM end-to-end answers:")
        for tag, _, _ in payloads:
            ratio = difflib.SequenceMatcher(None, base[tag], new[tag]).ratio()
            print(f"  {tag:5s} base={base[tag]!r}\n        new ={new[tag]!r}\n        similarity={ratio:.3f}")
            if os.environ.get("VIT_E2E_STRICT", "").strip().lower() in ("1", "true", "yes"):
                self.assertEqual(new[tag], base[tag], f"{tag}: answer changed")

        ocr = new["text"].lower()
        self.assertIn("vision", ocr,
                      f"OCR answer missed 'VISION': new={new['text']!r} base={base['text']!r}")
        self.assertIn("42", ocr,
                      f"OCR answer missed '42': new={new['text']!r} base={base['text']!r}")


if __name__ == "__main__":
    unittest.main()

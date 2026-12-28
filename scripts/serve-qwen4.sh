#!/bin/sh
# Serve Qwen4-35B-A3B (SHI4 + external Q8_0 engram + built-in MTP) on http://127.0.0.1:8000/v1.
# Extra flags (e.g. --port 8001, --no-thinking) are forwarded to the server.
set -e
cd "$(dirname "$0")/.."
if [ -f models/qwen4/Qwen4-35B-A3B-SHI4-SQ6Head.gguf ]; then
  MODEL=models/qwen4/Qwen4-35B-A3B-SHI4-SQ6Head.gguf
else
  MODEL=models/qwen4/Qwen4-35B-A3B-SHI4.gguf
fi
ENGRAM=models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file
if [ ! -f "$MODEL" ]; then
  echo "error: $MODEL does not exist yet (still downloading/converting?)" >&2
  exit 1
fi
exec .venv/bin/shifter-serve \
  --model "$MODEL" \
  --engram "$ENGRAM" \
  --port "${PORT:-8000}" \
  "$@"

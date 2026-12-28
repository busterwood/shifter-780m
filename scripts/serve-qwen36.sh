#!/bin/sh
# Serve Qwen3.6-35B-A3B (SQ4 + built-in MTP) on http://127.0.0.1:8000/v1.
# Extra flags (e.g. --port 8001, --no-thinking) are forwarded to the server.
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/shifter-serve \
  --model models/Qwen3.6-35B-A3B-SQ4.gguf \
  --port "${PORT:-8000}" \
  "$@"

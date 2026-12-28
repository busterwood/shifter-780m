#!/bin/sh
# Serve Inkling-2-Mini (SHI4 + DSpark drafter) on http://127.0.0.1:8000/v1.
# Extra flags (e.g. --port 8001, --no-thinking) are forwarded to the server.
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/shifter-serve \
  --model models/inkling2/Inkling-2-Mini-SHI4.gguf \
  --draft models/inkling2/Inkling-2-Mini-DSpark.gguf \
  --port "${PORT:-8000}" \
  "$@"

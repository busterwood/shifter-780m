#!/bin/sh
# Serve Qwen4-35B-A3B (native EXL3 safetensors + built-in MTP) on http://127.0.0.1:8000/v1.
# Defaults to the 4.17bpw_h5_ng8 checkout; set MODEL models/qwen4-exl3-3.17bpw for the smaller one.
# The engram and mmproj-F16.gguf are auto-detected in models/qwen4/.
# Extra flags (e.g. --port 8001, --no-thinking) are forwarded to the server.
set -e
cd "$(dirname "$0")/.."
MODEL="${MODEL:-models/qwen4-exl3-4.17bpw}"
if [ ! -d "$MODEL" ]; then
  echo "error: $MODEL does not exist yet (download it with .venv/bin/hf, see README.md)" >&2
  exit 1
fi
exec .venv/bin/shifter-serve \
  --model "$MODEL" \
  --port "${PORT:-8000}" \
  "$@"

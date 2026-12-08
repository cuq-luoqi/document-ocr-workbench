#!/usr/bin/env bash
# Start the document workbench on Linux with a local Ollama service.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$repo_dir/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "Python environment missing: run python3 -m venv .venv and install requirements.txt" >&2
  exit 1
fi

export DOC_OCR_BACKEND="${DOC_OCR_BACKEND:-ollama}"
export DOC_OCR_MODEL="${DOC_OCR_MODEL:-longwayxu/xiaomi-ocr-0:bf16}"
export DOC_OCR_LOCAL_URL="${DOC_OCR_LOCAL_URL:-http://127.0.0.1:11434/v1}"
export DOC_OCR_LAYOUT_DEVICE="${DOC_OCR_LAYOUT_DEVICE:-cpu}"
export PADDLE_PDX_CACHE_HOME="${PADDLE_PDX_CACHE_HOME:-$repo_dir/.runtime_cache}"
export HF_HOME="${HF_HOME:-$repo_dir/.runtime_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$repo_dir/.runtime_cache}"
mkdir -p "$PADDLE_PDX_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR"

exec "$python_bin" "$repo_dir/demo/server.py" --host "${DOC_OCR_HOST:-127.0.0.1}" --port "${DOC_OCR_PORT:-8787}"

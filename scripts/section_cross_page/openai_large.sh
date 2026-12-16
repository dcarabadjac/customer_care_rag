#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python_bin="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" && -z "${PYTHON:-}" ]]; then
  python_bin=python
fi

"$python_bin" -m indexing \
  --input parsed/chunks-section.jsonl \
  --embedding-model text-embedding-3-large \
  --collection "chunks_section_cross_page_openai_3_large" \
  --qdrant-url http://127.0.0.1:6333

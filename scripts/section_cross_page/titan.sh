#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python_bin="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" && -z "${PYTHON:-}" ]]; then
  python_bin=python
fi

"$python_bin" -m indexing \
  --input parsed/chunks-section.jsonl \
  --embedding-model amazon.titan-embed-text-v2:0 \
  --aws-region eu-north-1 \
  --collection "chunks_section_cross_page_bedrock_titan_v2" \
  --qdrant-url http://127.0.0.1:6333

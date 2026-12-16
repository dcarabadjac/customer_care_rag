#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python_bin="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" && -z "${PYTHON:-}" ]]; then
  python_bin=python
fi

for dim in 256 512 1024; do
  "$python_bin" -m indexing \
    --input parsed/chunks-section.jsonl \
    --embedding-model eu.cohere.embed-v4:0 \
    --aws-region eu-north-1 \
    --dimensions "$dim" \
    --collection "chunks_section_cross_page_bedrock_cohere_v4_d${dim}" \
    --qdrant-url http://127.0.0.1:6333
done


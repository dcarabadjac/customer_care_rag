#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from chunking.semantic import MODEL, REVISION, DIRECTORY
snapshot_download(MODEL, revision=REVISION, local_dir=DIRECTORY,
                  allow_patterns=["config.json","model.safetensors","tokenizer.json",
                                  "tokenizer_config.json","special_tokens_map.json","sentencepiece.bpe.model"])
PY

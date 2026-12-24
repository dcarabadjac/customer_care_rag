#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
model = "Qwen/Qwen3-Reranker-0.6B"
revision = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
snapshot_download(model, revision=revision, local_dir="parsed/Qwen3-Reranker-0.6B",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
print("Downloaded", model, revision)
PY

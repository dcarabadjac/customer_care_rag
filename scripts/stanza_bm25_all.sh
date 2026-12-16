#!/usr/bin/env bash
(
  set -euo pipefail
  cd "$(dirname "$0")/.."
  .venv/bin/python -m indexing.stanza_bm25 --all "$@"
)

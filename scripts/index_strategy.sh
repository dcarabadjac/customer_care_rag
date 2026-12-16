#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" && -z "${PYTHON:-}" ]]; then
  python_bin=python
fi
url=http://127.0.0.1:6333
case "$1" in
  paragraph) stem=chunks; input=parsed/chunks.jsonl ;;
  section_with_parent|sliding_window) stem="chunks_$1"; input="parsed/chunks-$1.jsonl" ;;
  *) echo "Unknown strategy: $1" >&2; exit 2 ;;
esac

index_collection() {
  local name="${stem}_$1" status
  shift
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    status=$(curl -sS -o /dev/null -w '%{http_code}' "$url/collections/$name")
    case "$status" in
      200) echo "Already exists: $name"; return 0 ;;
      404) ;;
      *) echo "Qdrant HTTP $status: $name" >&2; exit 1 ;;
    esac
  else
    printf '%s ' "$python_bin" -m indexing --input "$input" --collection "$name" --qdrant-url "$url" "$@"
    printf '\n'
    return 0
  fi
  "$python_bin" -m indexing --input "$input" --collection "$name" --qdrant-url "$url" "$@"
}

case "$2" in
  openai_small|openai_large)
    size=${2#openai_}
    index_collection "openai_3_$size" --embedding-model "text-embedding-3-$size" ;;
  titan)
    index_collection bedrock_titan_v2 --embedding-model amazon.titan-embed-text-v2:0 --aws-region eu-north-1 ;;
  cohere)
    for dim in 256 512 1024 1536; do
      suffix="_d$dim"
      if [[ "$dim" == 1536 ]]; then suffix=""; fi
      index_collection "bedrock_cohere_v4$suffix" --embedding-model eu.cohere.embed-v4:0 \
        --aws-region eu-north-1 --dimensions "$dim"
    done ;;
  *) echo "Unknown model: $2" >&2; exit 2 ;;
esac

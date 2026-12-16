#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/../index_strategy.sh" paragraph openai_small

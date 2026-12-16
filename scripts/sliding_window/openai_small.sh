#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/../index_strategy.sh" sliding_window openai_small

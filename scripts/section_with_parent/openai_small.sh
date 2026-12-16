#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/../index_strategy.sh" section_with_parent openai_small

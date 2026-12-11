#!/usr/bin/env bash
# Интерактивный чат. Использование: ./run.sh [granite|olmoe]
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-granite}" in
  granite) MODEL="models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf" ;;
  olmoe)   MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf" ;;
  *)       MODEL="$1" ;;
esac

exec llama-cli -m "$MODEL" -c 4096 -ngl 99 -t 4 --temp 0.2
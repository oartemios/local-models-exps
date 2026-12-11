#!/usr/bin/env bash
# Замер скорости генерации. Использование: ./bench.sh <path-to-gguf> [extra flags...]
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${1:?usage: ./bench.sh <model.gguf> [llama-bench flags...]}"
shift || true

llama-bench -m "$MODEL" -p 512 -n 128 -r 3 -ngl 99 -t 4 "$@" -o md
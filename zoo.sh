#!/usr/bin/env bash
# Роутер всего зоопарка: один OpenAI-совместимый endpoint на 127.0.0.1:8085.
# Форк PrismML понимает и PQ2_0 (Bonsai), и обычные GGUF.
# Модель выбирается полем "model" в запросе; грузится/выгружается автоматически.
#   ./zoo.sh          # запуск
#   curl -s 127.0.0.1:8085/v1/models
set -euo pipefail
cd "$(dirname "$0")"

FORK="prism/kleidiai/llama-prism-b12232-f702476"

exec "$FORK/llama-server" \
  --models-dir models \
  --models-max 2 \
  -ngl 99 -t 4 -c 16384 -rea off \
  --host 127.0.0.1 --port 8085
#!/usr/bin/env bash
# Тернарные Ternary-Bonsai через форк PrismML.
#   ./bonsai.sh 2b chat     # 76-78 т/с (KleidiAI CPU) — единственный вариант >=70 т/с
#   ./bonsai.sh 9b chat     # 19-21 т/с, но качество 9B
#   ./bonsai.sh 2b serve    # сервер на 127.0.0.1:8080
#   ./bonsai.sh 2b serve 8081 16384   # для OpenCode (провайдер bonsai, контекст 16K)
#   ./bonsai.sh 2b serve 8081 16384 spec   # ngram-спекуляция (эксперимент; на новых
#                                          # документах выигрыша нет, см. README)
set -euo pipefail
cd "$(dirname "$0")"

SIZE="${1:-2b}"
MODE="${2:-chat}"
PORT="${3:-8080}"
CTX="${4:-4096}"
FORK="prism/kleidiai/llama-prism-b12232-f702476"
MODEL="models/bonsai2-${SIZE}-PQ2_0.gguf"

case "$SIZE" in
  2b) # CPU-ядра KleidiAI: на M1 быстрее Metal (78 против 68 т/с)
      BACKEND=(-ngl 0 -t 4) ;;
  9b) # Metal: префилл намного быстрее
      BACKEND=(-ngl 99 -t 4) ;;
  *)  echo "usage: ./bonsai.sh [2b|9b] [chat|serve] [port] [ctx]" >&2; exit 1 ;;
esac

if [ "$MODE" = serve ]; then
  SPEC=()
  if [[ "${5:-}" == "spec" ]]; then
    SPEC=(--spec-type ngram-mod --spec-draft-n-max 16)
  fi
  exec "$FORK/llama-server" -m "$MODEL" -c "$CTX" "${BACKEND[@]}" -rea off --host 127.0.0.1 --port "$PORT" ${SPEC[@]+"${SPEC[@]}"}
else
  exec "$FORK/llama-cli" -m "$MODEL" -c "$CTX" "${BACKEND[@]}" --temp 0.2
fi
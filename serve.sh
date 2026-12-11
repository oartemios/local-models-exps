#!/usr/bin/env bash
# OpenAI-совместимый сервер на http://127.0.0.1:8080
# Использование: ./serve.sh [granite|olmoe|qwen3] [spec]
#   spec — для qwen3: draft 0.6B (24-29 т/с на извлечении);
#          для остальных: ngram-mod (эксперимент, на новых документах бесполезен)
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-granite}" in
  granite) MODEL="models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf" ;;
  olmoe)   MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf" ;;
  qwen3)   MODEL="models/Qwen3-4B-Q4_K_M.gguf" ;;
  *)       MODEL="$1" ;;
esac

SPEC=()
if [[ "${2:-}" == "spec" ]]; then
  if [[ "$MODEL" == *Qwen3-4B* ]]; then
    # классический specdec: draft 0.6B, порог уверенности 0.75 (тюнинг в README)
    SPEC=(--spec-type draft-simple -md models/Qwen3-0.6B-Q4_K_M.gguf
          --spec-draft-n-max 8 --spec-draft-p-min 0.75 -ngld 99)
  else
    SPEC=(--spec-type ngram-mod --spec-draft-n-max 16)
  fi
fi

KV=()
if [[ "$MODEL" == *Qwen3-4B* ]]; then
  # q8 KV на Metal: +13% tg на длинном контексте, префилл не страдает
  KV=(-fa on -ctk q8_0 -ctv q8_0)
fi

exec llama-server -m "$MODEL" -c 16384 -ngl 99 -t 4 --host 127.0.0.1 --port 8080 ${SPEC[@]+"${SPEC[@]}"} ${KV[@]+"${KV[@]}"}
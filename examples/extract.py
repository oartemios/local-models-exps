#!/usr/bin/env python3
"""Структурированное извлечение из текста локальной моделью.

Схема передаётся как JSON Schema, сервер ограничивает генерацию грамматикой,
поэтому на выходе всегда валидный JSON (без парсинга «на глазок»).

  ./serve.sh olmoe                      # или ./bonsai.sh 2b serve
  python3 examples/extract.py examples/sample_ru.txt
"""

import json
import sys
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"

SCHEMA = {
    "type": "object",
    "properties": {
        "counterparty": {"type": "string"},
        "document_number": {"type": "string"},
        "date": {"type": "string"},
        "amount": {"type": "number"},
        "currency": {"type": "string"},
        "deadline": {"type": "string"},
    },
    "required": ["counterparty", "amount", "currency"],
    "additionalProperties": False,
}


def extract(text: str, url: str = URL) -> dict:
    payload = {
        "messages": [
            {"role": "system", "content": "Извлеки поля из документа. "
                                          "Если поля нет — пустая строка."},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
        "max_tokens": 300,
        # Qwen3.5-базовые модели (Ternary-Bonsai) иначе тратят токены на  reasoning
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "doc", "schema": SCHEMA, "strict": True},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.load(r)
    return json.loads(body["choices"][0]["message"]["content"])


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    text = open(path, encoding="utf-8").read() if path else sys.stdin.read()
    result = extract(text, sys.argv[2] if len(sys.argv) > 2 else URL)
    print(json.dumps(result, ensure_ascii=False, indent=2))
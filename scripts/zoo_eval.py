#!/usr/bin/env python3
"""Прогон зоопарка моделей по набору задач через роутер (zoo.sh, порт 8085).

Скорость + валидность JSON + сохранение ответов для сравнения качества.
  ./zoo.sh &
  python3 scripts/zoo_eval.py
"""

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8085/v1/chat/completions"
OUT = ROOT / "scripts/zoo_outputs"
OUT.mkdir(exist_ok=True)

MODELS = [
    "granite-3.1-1b-a400m-instruct-Q4_K_M",
    "olmoe-1b-7b-0924-instruct-q4_k_m",
    "bonsai2-2b-PQ2_0",
    "Qwen3-4B-Q4_K_M",
    "bonsai2-9b-PQ2_0",
]

import sys
sys.path.insert(0, str(ROOT / "scripts"))
import bench_spec as bs

RU_SHORT = (ROOT / "examples/sample_ru.txt").read_text()
EN_SHORT = (ROOT / "examples/sample_en.txt").read_text()

TICKET = ("Здравствуйте! Второй день не открывается приложение после обновления, "
          "пишет ошибку 500. Пробовал переустановить — не помогло. "
          "Очень срочно, работа стоит!")


def extract_task(doc, schema, sys_prompt, max_tokens=300):
    return {"messages": [{"role": "system", "content": sys_prompt},
                         {"role": "user", "content": doc}],
            "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "doc", "schema": schema, "strict": True}}}


CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string",
                     "enum": ["bug", "billing", "feature_request", "account", "other"]},
        "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["category", "urgency"],
    "additionalProperties": False,
}

TASKS = {
    "ru_extract_short": lambda: extract_task(
        RU_SHORT, bs.SHORT_SCHEMA, "Извлеки поля из документа. Если поля нет — пустая строка."),
    "en_extract_short": lambda: extract_task(
        EN_SHORT, bs.SHORT_SCHEMA, "Extract fields from the document. If a field is missing, use an empty string."),
    "ru_classify": lambda: {
        "messages": [{"role": "system",
                      "content": "Классифицируй тикет поддержки по категории и срочности."},
                     {"role": "user", "content": TICKET}],
        "temperature": 0, "max_tokens": 100,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "ticket", "schema": CLASSIFY_SCHEMA, "strict": True}}},
    "ru_summary": lambda: {
        "messages": [{"role": "user",
                      "content": "Суммируй документ одним предложением:\n\n" + RU_SHORT}],
        "temperature": 0, "max_tokens": 80,
        "chat_template_kwargs": {"enable_thinking": False}},
    "ru_chat": lambda: {
        "messages": [{"role": "user",
                      "content": "Напиши короткий рассказ (около 200 слов) о роботе-бухгалтере, "
                                 "который нашёл ошибку округления, спасшую его компанию."}],
        "temperature": 0, "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False}},
    "ru_extract_long": lambda: extract_task(
        bs.long_doc("ru"), bs.LONG_SCHEMA, "Извлеки поля из документа. Если поля нет — пустая строка.",
        max_tokens=2500),
}
LONG_MODELS = {"bonsai2-2b-PQ2_0", "Qwen3-4B-Q4_K_M", "bonsai2-9b-PQ2_0"}


def post(model, payload):
    payload = dict(payload, model=model)
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.load(r)
    return body, time.monotonic() - t0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="только эта задача")
    ap.add_argument("--models", help="через запятую")
    args = ap.parse_args()
    models = args.models.split(",") if args.models else MODELS
    tasks = {args.task: TASKS[args.task]} if args.task else TASKS

    res_path = ROOT / "scripts/zoo_eval_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    for model in models:  # model-major: минимум перезагрузок роутером
        print(f"\n=== {model} ===", flush=True)
        results.setdefault(model, {})
        for task, mk in tasks.items():
            if task == "ru_extract_long" and model not in LONG_MODELS:
                continue
            try:
                body, wall = post(model, mk())
                t = body.get("timings") or {}
                content = body["choices"][0]["message"]["content"]
                (OUT / f"{model}__{task}.txt").write_text(content)
                valid = ""
                if "response_format" in mk():
                    try:
                        json.loads(content)
                        valid = "json-ok"
                    except Exception:
                        valid = "JSON-BAD"
                row = {"tg": t.get("predicted_per_second"), "pp": t.get("prompt_per_second"),
                       "n": body["usage"]["completion_tokens"], "wall": wall, "valid": valid}
                results[model][task] = row
                print(f"  {task:18s} {row['tg'] or 0:6.1f} т/с | {row['n']:4d} ток | {wall:5.1f} с {valid}", flush=True)
            except Exception as e:
                print(f"  {task:18s} FAILED: {e}", flush=True)
                results[model][task] = {"error": str(e)}
    (ROOT / "scripts/zoo_eval_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved: scripts/zoo_eval_results.json, ответы: scripts/zoo_outputs/")


if __name__ == "__main__":
    main()
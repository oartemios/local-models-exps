#!/usr/bin/env python3
"""Гипотеза: английский системный промпт чинит русский у granite/OLMoE."""
import json
import time
import urllib.request
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_spec as bs

URL = "http://127.0.0.1:8085/v1/chat/completions"
GRANITE = "granite-3.1-1b-a400m-instruct-Q4_K_M"
OLMOE = "olmoe-1b-7b-0924-instruct-q4_k_m"
RU = (ROOT / "examples/sample_ru.txt").read_text()


def post(model, messages, schema=None, max_tokens=300):
    p = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
         "chat_template_kwargs": {"enable_thinking": False}}
    if schema:
        p["response_format"] = {"type": "json_schema",
                                "json_schema": {"name": "doc", "schema": schema, "strict": True}}
    req = urllib.request.Request(URL, data=json.dumps(p).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        b = json.load(r)
    return (b["choices"][0]["message"]["content"], time.monotonic() - t0,
            (b.get("timings") or {}).get("predicted_per_second"))


tests = [
    ("granite extract EN-prompt", GRANITE,
     [{"role": "system", "content": "Extract fields from the document. Answer in Russian. If a field is missing, use an empty string."},
      {"role": "user", "content": RU}], bs.SHORT_SCHEMA, 300),
    ("granite summary EN-prompt", GRANITE,
     [{"role": "system", "content": "Summarize the document in one sentence. Answer in Russian."},
      {"role": "user", "content": RU}], None, 80),
    ("granite chat EN-prompt", GRANITE,
     [{"role": "system", "content": "You are a helpful assistant. Answer in Russian."},
      {"role": "user", "content": "Напиши короткий рассказ (около 200 слов) о роботе-бухгалтере, "
                                  "который нашёл ошибку округления, спасшую его компанию."}], None, 300),
    ("olmoe extract EN-prompt", OLMOE,
     [{"role": "system", "content": "Extract fields from the document. Answer in Russian. If a field is missing, use an empty string."},
      {"role": "user", "content": RU}], bs.SHORT_SCHEMA, 300),
]

for name, model, msgs, schema, mt in tests:
    c, w, tg = post(model, msgs, schema, mt)
    print(f"== {name}: {w:.1f}s, {tg:.0f} t/s")
    print(c[:400], "\n", flush=True)
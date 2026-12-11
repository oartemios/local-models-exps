#!/usr/bin/env python3
"""Замер ngram-спекуляции и параллельных слотов на llama-server.

Сценарии: короткое извлечение, длинное извлечение (24 позиции, выход копирует
вход), свободный чат (контроль, копирования нет). Язык: en (OLMoE) / ru (Bonsai).

  python3 scripts/bench_spec.py                          # OLMoE, Metal, en
  python3 scripts/bench_spec.py --lang ru --np4          # + параллельные слоты
  python3 scripts/bench_spec.py --lang ru \
      --bin prism/kleidiai/llama-prism-b12232-f702476/llama-server \
      --model models/bonsai2-2b-PQ2_0.gguf \
      --backend "-ngl 0 -t 4 -rea off" --configs baseline,ngram-mod
"""

import argparse
import json
import shlex
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SHORT_SCHEMA = {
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

LONG_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "date": {"type": "string"},
        "vendor": {"type": "string"},
        "customer": {"type": "string"},
        "due_date": {"type": "string"},
        "currency": {"type": "string"},
        "grand_total": {"type": "number"},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "description": {"type": "string"},
                    "qty": {"type": "number"},
                    "unit_price": {"type": "number"},
                    "total": {"type": "number"},
                },
                "required": ["sku", "description", "qty", "unit_price", "total"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["invoice_number", "vendor", "grand_total", "line_items"],
    "additionalProperties": False,
}


def long_doc(lang):
    items = []
    for i in range(24):
        if lang == "ru":
            desc = ("редуктор в сборе" if i % 3 == 0 else
                    "серводвигатель" if i % 3 == 1 else "плата контроллера")
            items.append(
                f"{i+1}. Артикул-{7300+i*17} | {desc} модель "
                f"{'GX' if i%3==0 else 'SV' if i%3==1 else 'CB'}-{100+i*7}"
                f" | кол-во {2+i%5} | цена {149.50+i*23.25:.2f} EUR"
                f" | сумма {(2+i%5)*(149.50+i*23.25):.2f} EUR"
            )
        else:
            desc = ("gearbox assembly" if i % 3 == 0 else
                    "servo motor" if i % 3 == 1 else "controller board")
            items.append(
                f"{i+1}. SKU-{7300+i*17} | {desc}"
                f" model {'GX' if i%3==0 else 'SV' if i%3==1 else 'CB'}-{100+i*7}"
                f" | qty {2+i%5} | unit price {149.50+i*23.25:.2f} EUR"
                f" | total {(2+i%5)*(149.50+i*23.25):.2f} EUR"
            )
    if lang == "ru":
        return (
            "Счёт №B-9917 от 12 ноября 2026 года.\n"
            "Поставщик: ООО «Гелиос Автоматизация», ул. Промышленная 44, Москва.\n"
            "Покупатель: ООО «Ромашка», ул. Портовая 12, Санкт-Петербург.\n"
            "Условия оплаты: 30 дней, срок оплаты 12 декабря 2026, валюта EUR.\n"
            "Позиции:\n" + "\n".join(items) + "\n"
            "Итого: 21 876.00 EUR. Контакт: billing@gelios-automation.example.\n"
        )
    return (
        "Invoice #B-9917, issued 12 November 2026.\n"
        "Vendor: Helios Automation GmbH, Industriestrasse 44, 80939 Munich.\n"
        "Customer: Acme Robotics Ltd, 12 Harbour Road, Dublin.\n"
        "Payment terms: net 30, due 12 December 2026, currency EUR.\n"
        "Line items:\n" + "\n".join(items) + "\n"
        "Grand total: 21,876.00 EUR. Contact: billing@helios-automation.example.\n"
    )


def build_tasks(lang):
    short_doc = (ROOT / f"examples/sample_{lang}.txt").read_text()
    sys_prompt = ("Извлеки поля из документа. Если поля нет — пустая строка."
                  if lang == "ru" else
                  "Extract fields from the document. If a field is missing, use an empty string.")
    chat_prompt = ("Напиши короткий рассказ (около 200 слов) о роботе-бухгалтере, "
                   "который нашёл ошибку округления, спасшую его компанию."
                   if lang == "ru" else
                   "Write a short story (about 200 words) about a robot accountant "
                   "who discovers a rounding error that saves his company.")

    def extract(doc, schema, max_tokens):
        return {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": doc},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "doc", "schema": schema, "strict": True},
            },
        }

    return {
        "warmup": lambda: {"messages": [{"role": "user", "content": "Reply with OK"}],
                           "temperature": 0, "max_tokens": 8},
        "extract_short": lambda: extract(short_doc, SHORT_SCHEMA, 300),
        "extract_long": lambda: extract(long_doc(lang), LONG_SCHEMA, 1600),
        "chat": lambda: {"messages": [{"role": "user", "content": chat_prompt}],
                         "temperature": 0, "max_tokens": 300,
                         "chat_template_kwargs": {"enable_thinking": False}},
    }


CONFIGS = {
    "baseline": [],
    "ngram-simple": ["--spec-type", "ngram-simple", "--spec-draft-n-max", "16",
                     "--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "16"],
    "ngram-mod": ["--spec-type", "ngram-mod", "--spec-draft-n-max", "16"],
    "draft-mtp": ["--spec-type", "draft-mtp"],
}


class Bench:
    def __init__(self, args):
        self.bin = args.bin
        self.model = str(ROOT / args.model) if not Path(args.model).is_absolute() else args.model
        self.backend = shlex.split(args.backend)
        self.port = args.port
        self.url = f"http://127.0.0.1:{args.port}"
        self.tasks = build_tasks(args.lang)
        self.log_path = Path("/private/var/folders/qm/d8xdbm1j4w96y2_8n3z6kkjr0000gp/T/opencode/bench_spec_server.log")

    def post(self, payload):
        req = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=900) as r:
            body = json.load(r)
        return body, time.monotonic() - t0

    def start_server(self, extra, ctx=8192, np_=1):
        cmd = [self.bin, "-m", self.model, "-c", str(ctx),
               "--host", "127.0.0.1", "--port", str(self.port),
               "-np", str(np_)] + self.backend + extra
        log = open(self.log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(240):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return proc, log
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"server died, see {self.log_path}")
        proc.kill()
        raise RuntimeError("server startup timeout")

    @staticmethod
    def stop(proc, log):
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    def measure(self, task_name, runs=3):
        out = []
        for _ in range(runs):
            body, wall = self.post(self.tasks[task_name]())
            t = body.get("timings") or {}
            usage = body.get("usage") or {}
            out.append({
                "tg": t.get("predicted_per_second"),
                "pp": t.get("prompt_per_second"),
                "n": usage.get("completion_tokens"),
                "draft_n": t.get("draft_n"),
                "draft_acc": t.get("draft_n_accepted"),
                "wall": wall,
            })
        return out

    @staticmethod
    def fmt(rows):
        tg = [r["tg"] for r in rows if r["tg"]]
        avg = sum(tg) / len(tg) if tg else float("nan")
        n = rows[0]["n"]
        acc = ""
        if rows[0].get("draft_n"):
            a = sum(r["draft_acc"] or 0 for r in rows)
            d = sum(r["draft_n"] or 0 for r in rows)
            acc = f" | accept {a}/{d} ({100*a/max(d,1):.0f}%)"
        return f"{avg:6.1f} т/с | {n} ток{acc}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default="llama-server")
    ap.add_argument("--model", default="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf")
    ap.add_argument("--backend", default="-ngl 99 -t 4")
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--configs", default="baseline,ngram-simple,ngram-mod")
    ap.add_argument("--tasks", default="extract_short,extract_long,chat")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--np4", action="store_true", help="замерить 4 параллельных слота")
    ap.add_argument("--draft-model", help="draft-модель для классического specdec (конфиг 'draft')")
    ap.add_argument("--draft-n-max", type=int, default=16)
    ap.add_argument("--draft-p-min", type=float, help="--spec-draft-p-min (порог уверенности драфта)")
    ap.add_argument("--ngram-n-min", type=int, help="override --spec-ngram-mod-n-min (default 48)")
    ap.add_argument("--ngram-n-match", type=int, help="override --spec-ngram-mod-n-match (default 24)")
    ap.add_argument("--ngram-n-max", type=int, help="override --spec-ngram-mod-n-max (default 64)")
    ap.add_argument("--out", default="scripts/bench_spec_results.json")
    args = ap.parse_args()

    if args.ngram_n_min is not None:
        CONFIGS["ngram-mod"] += ["--spec-ngram-mod-n-min", str(args.ngram_n_min)]
    if args.ngram_n_match is not None:
        CONFIGS["ngram-mod"] += ["--spec-ngram-mod-n-match", str(args.ngram_n_match)]
    if args.ngram_n_max is not None:
        CONFIGS["ngram-mod"] += ["--spec-ngram-mod-n-max", str(args.ngram_n_max)]
    if args.draft_model:
        dm = args.draft_model if Path(args.draft_model).is_absolute() else str(ROOT / args.draft_model)
        draft = ["--spec-type", "draft-simple", "-md", dm,
                 "--spec-draft-n-max", str(args.draft_n_max), "-ngld", "99"]
        if args.draft_p_min is not None:
            draft += ["--spec-draft-p-min", str(args.draft_p_min)]
        CONFIGS["draft"] = draft

    b = Bench(args)
    results = {}
    tasks = args.tasks.split(",")

    for name in args.configs.split(","):
        print(f"\n=== {name} ({Path(args.model).name}, {args.backend}) ===", flush=True)
        proc, log = b.start_server(CONFIGS[name])
        try:
            b.post(b.tasks["warmup"]())  # прогрев (не засоряет ngram-кэш)
            results[name] = {}
            for task in tasks:
                rows = b.measure(task, runs=args.runs)
                results[name][task] = rows
                print(f"  {task:14s} {b.fmt(rows)}", flush=True)
        finally:
            b.stop(proc, log)

    if args.np4:
        print("\n=== np4 throughput (extract_long x4 concurrent) ===", flush=True)
        for name, extra in [("np4", []), ("np4+ngram-mod", CONFIGS["ngram-mod"])]:
            proc, log = b.start_server(extra, ctx=32768, np_=4)
            try:
                b.post(b.tasks["warmup"]())
                t0 = time.monotonic()
                with ThreadPoolExecutor(4) as ex:
                    bodies = list(ex.map(lambda _: b.post(b.tasks["extract_long"]()), range(4)))
                wall = time.monotonic() - t0
                total = sum(x["usage"]["completion_tokens"] for x, _ in bodies)
                per = [f"{x['timings']['predicted_per_second']:.1f}" for x, _ in bodies if x.get("timings")]
                print(f"  {name:14s} aggregate {total/wall:6.1f} т/с | {total} ток за {wall:.1f} с | per-slot {per}", flush=True)
                results[name] = {"aggregate": total / wall, "total": total, "wall": wall}
            except Exception as e:
                print(f"  {name:14s} FAILED: {e}", flush=True)
            finally:
                b.stop(proc, log)

    out = ROOT / args.out
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
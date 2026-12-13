"""Run from the repository root with python3 -m opbench."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import platform
import statistics
import time
import urllib.request
import uuid

from .cases import suite
from .check import check, replay

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["granite-3.1-1b-a400m-instruct-Q4_K_M", "bonsai2-2b-PQ2_0", "Qwen3-4B-Q4_K_M"]


def schedule(cases, models, order):
    pairs = [(m, c) for m in models for c in cases]
    if order == "alternate":
        pairs = [(m, c) for c in cases for m in models]
    return pairs


def post(url, payload, timeout):
    request = urllib.request.Request(url, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def measure(case, model, args, send=post):
    payload = case.payload(model, args.limit)
    row = dict(case=case.id, operation=case.operation, model=model, payload=payload,
               expected=case.expected, status="error")
    start = time.monotonic()
    try:
        body = send(args.url, payload, args.timeout)
        row["response"] = body
        choice = body["choices"][0]
        row["finish_reason"] = choice.get("finish_reason")
        row["status"], row["fields"] = check(case, choice["message"]["content"],
                                              row["finish_reason"])
    except (http.client.HTTPException, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        row["error"] = str(exc)
    row["seconds"] = round(time.monotonic() - start, 6)
    return row


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["operation"], row["model"]].append(row)
    accepted = sum(r["status"] == "ok" for r in rows)
    changes = sum(r["model_changed"] for r in rows)
    elapsed = sum(r["seconds"] for r in rows)
    lines = ["# Проверка операций", "",
             f"Принято {accepted} из {len(rows)}. Суммарное время запросов с проверкой {elapsed:.3f} с. "
             f"Смен модели в запросах {changes}.", "",
             "| Операция | Модель | Принято | Медиана успешных, с | Всего с / принято |",
             "|---|---|---:|---:|---:|"]
    for (op, model), group in sorted(groups.items()):
        ok = [r["seconds"] for r in group if r["status"] == "ok"]
        median = f"{statistics.median(ok):.3f}" if ok else "—"
        cost = f"{sum(r['seconds'] for r in group)/len(ok):.3f}" if ok else "—"
        lines.append(f"| {op} | {model} | {len(ok)}/{len(group)} | {median} | {cost} |")
    lines += ["", "## Отклонённые ответы и ошибки", ""]
    for r in rows:
        if r["status"] != "ok":
            fields = ", ".join(r.get("fields", []))
            lines.append(f"- {r['case']} · {r['model']} · {r['status']} {fields} {r.get('error', '')}".rstrip())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run", "replay", "report"])
    parser.add_argument("--url", default="http://127.0.0.1:8085/v1/chat/completions")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--order", choices=["grouped", "alternate"], default="grouped")
    parser.add_argument("--operation", choices=sorted({c.operation for c in suite()}))
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--profile", default="unspecified", help="Server build and launch flags")
    parser.add_argument("--out", type=Path, default=ROOT / "opbench/results")
    parser.add_argument("--input", type=Path, help="Existing JSONL for report")
    args = parser.parse_args()
    if args.action == "replay":
        data = list(replay(ROOT))
        if not data:
            parser.error("No archived invoices")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if args.action == "report":
        if not args.input:
            parser.error("--input required")
        print(report([json.loads(s) for s in args.input.read_text().splitlines() if s]))
        return
    if min(args.limit, args.timeout) < 1 or len(set(args.models)) != len(args.models):
        parser.error("Use positive limits and distinct models")
    cases = [c for c in suite() if args.operation in (None, c.operation)]
    pairs = schedule(cases, args.models, args.order)
    print(f"{len(cases)} заданий × {len(args.models)} моделей = {len(pairs)} запросов ({args.order})")
    if args.action == "plan":
        for model, case in pairs:
            print(model, case.id)
        return
    now = datetime.now(timezone.utc)
    folder = args.out / (now.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    metadata = dict(start=now.isoformat(), platform=platform.platform(), python=platform.python_version(),
                    args=vars(args), count=len(pairs),
                    code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob("*.py")})
    (folder / "run.json").write_text(json.dumps(metadata, default=str, indent=2))
    rows = []
    failures = 0
    with (folder / "rows.jsonl").open("x", encoding="utf-8") as log:
        for index, (model, case) in enumerate(pairs, 1):
            row = measure(case, model, args)
            row["model_changed"] = bool(rows and rows[-1]["model"] != model)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(index, model, case.id, row["status"], row["seconds"], flush=True)
            failures = failures + 1 if row["status"] == "error" else 0
            if failures >= 3:
                print("Три ошибки подряд. Прогон остановлен.")
                break
    (folder / "report.md").write_text(report(rows), encoding="utf-8")
    if any(r["status"] == "error" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Sequential router experiment. One private server process group per condition."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import platform
import re
import signal
import socket
import subprocess
import time
import urllib.request
import uuid

from .__main__ import MODELS, ROOT, measure, post, schedule
from .cases import suite

SERVER = ROOT / "prism/kleidiai/llama-prism-b12232-f702476/llama-server"
PAIR = MODELS[1:]
# label, models-max, preload, measured models
PLAN = [("C", 3, MODELS, MODELS), ("D", 2, PAIR, PAIR),
        ("E", 3, MODELS, PAIR), ("F", 3, PAIR, PAIR)]


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=3) as response:
        return json.load(response)


def snapshot(base):
    for path in ("/models", "/v1/models"):
        try:
            data = get(base, path)["data"]
            states = {}
            for entry in data:
                name = entry.get("id", "").removesuffix(".gguf")
                status = entry.get("status")
                if isinstance(status, dict):
                    status = status.get("value")
                if name in MODELS and isinstance(status, str):
                    states[name] = status.lower()
            if states:
                return states
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return {}


@contextmanager
def router(binary, cap, log, meta):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [str(binary), "--models-dir", "models", "--models-max", str(cap),
           "-ngl", "99", "-t", "4", "-c", "16384", "-rea", "off", "-np", "1",
           "--host", "127.0.0.1", "--port", str(port)]
    meta["argv"] = [binary.name, *cmd[1:]]
    with log.open("w") as stream:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Сервер завершился. Проверь {log}")
                try:
                    get(base, "/v1/models")
                    break
                except (ValueError, OSError):
                    time.sleep(.25)
            else:
                raise RuntimeError(f"Сервер не готов. Проверь {log}")
            yield base
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()


def summary(meta, rows):
    lines = ["# Резидентность моделей при -np 1", "",
             "| Серия | Принято | Время, с | Bonsai + Qwen, с | Кэш, токены | Granite до / после |",
             "|---|---:|---:|---:|---:|---|"]
    for name, info in meta["runs"].items():
        group = [r for r in rows if r["series"] == name]
        ok = sum(r["status"] == "ok" for r in group)
        pair = sum(r["seconds"] for r in group if r["model"] in PAIR)
        cache = [(r.get("response") or {}).get("timings", {}).get("cache_n") for r in group]
        cached = sum(cache) if all(isinstance(n, int) for n in cache) else "?"
        states = " / ".join(info.get(k, {}).get(MODELS[0], "?") for k in ("before", "after"))
        total = sum(r["seconds"] for r in group)
        lines.append(f"| {name} | {ok}/{len(group)} | {total:.3f} | {pair:.3f} | {cached} | {states} |")
    lines += ["", "C — три активные модели. D — две при лимите 2.",
              "E — две и прогретая Granite. F — две при лимите 3.",
              "Сравни E с F только при подтверждённых статусах Granite. "
              "Знак ? означает отсутствие телеметрии. Снимки фиксируют границы серии.",
              "Прогрев исключён. Каждый запрос выполняется последовательно."]
    if not meta["complete"]:
        lines += ["", "**Прогон неполный.**"]
    return "\n".join(lines) + "\n"


def run(binary, folder):
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    rows = []
    meta = dict(start=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                complete=False, runs={})
    try:
        with (folder / "rows.jsonl").open("x", encoding="utf-8") as out:
            for name, cap, warm, models in PLAN:
                pairs = schedule(list(suite()), models, "alternate")
                info = meta["runs"][name] = dict(warm=warm, models=models, count=len(pairs))
                log = folder / f"{name}.log"
                print(f"{name} · models-max={cap} · прогрев", flush=True)
                with router(binary, cap, log, info) as base:
                    args = argparse.Namespace(url=base + "/v1/chat/completions", timeout=120, limit=256)
                    for model in warm:
                        reply = post(args.url, {"model": model, "temperature": 0, "max_tokens": 4,
                            "messages": [{"role": "user", "content": "Reply OK"}]}, 180)
                        if not reply.get("choices"):
                            raise RuntimeError(f"Не удалось прогреть {model}. Проверь {log}")
                    info["before"] = snapshot(base)
                    for i, (model, case) in enumerate(pairs, 1):
                        row = measure(case, model, args)
                        row.update(series=name, model_changed=i > 1)
                        rows.append(row)
                        print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                        if row["status"] == "error":
                            raise RuntimeError(f"{row['error']} — проверь {log}")
                        if i % 10 == 0:
                            print(f"{name} · {i}/{len(pairs)}", flush=True)
                    info["after"] = snapshot(base)
                info["slot_counts_in_log"] = sorted(set(re.findall(
                    r"\bn_slots\s*=\s*(\d+)", log.read_text(errors="replace"))))
        meta["complete"] = True
    finally:
        (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        report = summary(meta, rows)
        (folder / "report.md").write_text(report, encoding="utf-8")
        print(report, folder)


if __name__ == "__main__":
    if not os.access(SERVER, os.X_OK):
        raise SystemExit(f"Не найден исполняемый файл {SERVER}")
    label = datetime.now(timezone.utc).strftime("slots-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
    run(SERVER, ROOT / "opbench/results" / label)

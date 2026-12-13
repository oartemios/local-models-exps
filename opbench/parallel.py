"""G–N: constant workload per model, fresh direct servers per trial."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import math
import platform
import re
import socket
import statistics
import subprocess
import threading
import time
from types import SimpleNamespace
import uuid

from .__main__ import ROOT, measure, post, schedule
from .cases import suite
from .residency import PAIR, SERVER, get

# slots per server, simultaneous clients per model (0 = serial across models)
PLAN = {"G": (1, 1), "H": (2, 1), "I": (4, 1), "J": (2, 2), "K": (4, 4),
        "L0": (1, 0), "L": (1, 1), "M0": (2, 0), "M": (2, 2),
        "N0": (1, 0), "N": (1, 1)}


def sample(pids):
    result = {"time": time.time()}
    if platform.system() != "Darwin":
        return result
    for key, command in [
        ("rss_kib", ["ps", "-o", "rss=", "-p", ",".join(map(str, pids))]),
        ("swap", ["sysctl", "-n", "vm.swapusage"]),
        ("thermal", ["pmset", "-g", "therm"]),
    ]:
        try:
            value = subprocess.check_output(command, timeout=2, text=True,
                                            stderr=subprocess.DEVNULL).strip()
            result[key] = sum(map(int, value.split())) if key == "rss_kib" else value
        except (OSError, ValueError, subprocess.SubprocessError):
            result[key] = None
    return result


@contextmanager
def server(binary, model, slots, layers, log, metadata):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [str(binary), "-m", f"models/{model}.gguf", "-ngl", str(layers),
           "-np", str(slots), "-c", "16384", "-t", "4", "-rea", "off",
           "--host", "127.0.0.1", "--port", str(port)]
    metadata["argv"] = [binary.name, *cmd[1:]]
    with log.open("w") as stream:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 150
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    get(base, "/health")
                    break
                except (OSError, ValueError):
                    time.sleep(.25)
            else:
                raise RuntimeError(f"Сервер не запустился. Проверь {log}")
            yield proc.pid, base + "/v1/chat/completions"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            data = log.read_text(errors="replace")
            metadata["slots_seen"] = sorted(set(map(int, re.findall(r"\bn_slots\s*=\s*(\d+)", data))))
            metadata["offload"] = re.findall(r"offloaded \d+/\d+ layers to GPU", data)[-1:]


def execute(label, clients, urls, output, cases, info):
    models = list(urls)
    lanes = [schedule(cases, models, "alternate")] if not clients else [
        [(model, c) for c in cases[i::clients]] for model in models for i in range(clients)]
    gate = threading.Barrier(len(lanes) + 1, timeout=30)
    lock = threading.Lock()
    stop = threading.Event()
    rows = []

    def worker(index, tasks):
        gate.wait()
        for model, case in tasks:
            if stop.is_set():
                return
            args = SimpleNamespace(limit=256, timeout=120, url=urls[model])
            started = time.monotonic() - start
            row = measure(case, model, args)
            row.update(series=label, lane=index, start_s=started, end_s=time.monotonic() - start)
            with lock:
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                if row["status"] == "error":
                    stop.set()
                    raise RuntimeError(row["error"])

    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        futures = [pool.submit(worker, i, tasks) for i, tasks in enumerate(lanes)]
        start = time.monotonic()
        try:
            gate.wait()
            for future in futures:
                future.result()
        finally:
            stop.set()
    wall = max(r["end_s"] for r in rows)
    times = sorted(r["seconds"] for r in rows)
    timings = [(r["response"].get("timings") or {}) for r in rows]
    tokens = [(r["response"].get("usage") or {}).get("completion_tokens") for r in rows]
    cache = [t.get("cache_n") for t in timings]
    prompt = [t.get("prompt_n") for t in timings]
    hits = total = None
    if all(isinstance(n, int) for n in cache + prompt):
        hits = sum(cache)
        total = hits + sum(prompt)
    info.update(wall=wall, count=len(rows), ok=sum(r["status"] == "ok" for r in rows),
                median=statistics.median(times), p95=times[math.ceil(.95*len(times))-1],
                tps=sum(tokens)/wall if all(isinstance(n, int) for n in tokens) else None,
                cache_pct=100*hits/total if total else None, lanes=len(lanes))


def trial(binary, folder, label, name, output, info):
    slots, clients = PLAN[name]
    models = PAIR if name[0] in "LMN" else PAIR[:1]
    info.update(servers={}, samples=[])
    urls, pids = {}, []
    with ExitStack() as stack:
        for i, model in enumerate(models):
            details = info["servers"][model] = {}
            layers = 0 if name.startswith("N") and i == 0 else 99
            pid, url = stack.enter_context(server(binary, model, slots, layers,
                                                  folder / f"{label}-{i}.log", details))
            pids.append(pid)
            urls[model] = url
        for model, url in urls.items():
            reply = post(url, {"model": model, "messages": [{"role": "user", "content": "Reply OK"}],
                               "temperature": 0, "max_tokens": 4}, 120)
            if not reply.get("choices"):
                raise RuntimeError(f"Ошибка прогрева {model}")
        done = threading.Event()

        def watch():
            while not done.wait(5):
                info["samples"].append(sample(pids))

        info["samples"].append(sample(pids))
        monitor = threading.Thread(target=watch, daemon=True)
        monitor.start()
        try:
            execute(label, clients, urls, output, list(suite()), info)
        finally:
            done.set()
            monitor.join()
            info["samples"].append(sample(pids))
    for details in info["servers"].values():
        if details["slots_seen"] and details["slots_seen"] != [slots]:
            raise RuntimeError(f"Число слотов отличается от заданного в {label}")


def report(meta):
    lines = ["# Параллельное исполнение G–N", "",
             "| Серия | Принято | Время, с | Ускорение | Успехов/с | Ток/с | p50, с | p95, с | Кэш, % | RSS, МиБ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, r in meta["runs"].items():
        if "wall" not in r:
            continue
        order, name = label.split("-")
        base = {"H":"G", "I":"G", "J":"H", "K":"I", "L":"L0", "M":"M0", "N":"N0"}.get(name)
        control = meta["runs"].get(f"{order}-{base}", {}).get("wall")
        speed = f"{control/r['wall']:.2f}×" if control else "—"
        rss = max((x.get("rss_kib") or 0 for x in r["samples"]), default=0)
        values = [r["ok"]/r["wall"], r["tps"], r["median"], r["p95"],
                  r["cache_pct"], rss/1024 if rss else None]
        stats = " | ".join("—" if v is None else f"{v:.2f}" for v in values)
        lines.append(f"| {label} | {r['ok']}/{r['count']} | {r['wall']:.2f} | {speed} | {stats} |")
    lines += ["", "H и I сравниваются с G, J с H, K с I. Для L, M, N контроль обозначен нулём.",
              "Ускорение рассчитано по времени всей серии. Сверяй качество и p95.",
              "RSS — максимум суммы RSS процессов по выборке. Прочерк означает отсутствие данных."]
    if not meta["complete"]:
        lines.append("**Прогон неполный.**")
    return "\n".join(lines) + "\n"


def run(binary, folder):
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(platform=platform.platform(), start=datetime.now(timezone.utc).isoformat(),
                complete=False, runs={})
    print(folder, flush=True)
    with (folder / "rows.jsonl").open("x", encoding="utf-8") as output:
        for order, names in enumerate((list(PLAN), list(reversed(PLAN))), 1):
            for name in names:
                label = f"{order}-{name}"
                info = meta["runs"][label] = {}
                print(f"Запуск {label}", flush=True)
                try:
                    trial(binary, folder, label, name, output, info)
                    print(f"{info['ok']}/{info['count']} за {info['wall']:.2f} с", flush=True)
                    meta["complete"] = order == 2 and name == "G"
                finally:
                    (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    (folder / "report.md").write_text(report(meta), encoding="utf-8")
    print(report(meta), folder)


if __name__ == "__main__":
    for path in [SERVER, *(ROOT / "models" / f"{m}.gguf" for m in PAIR)]:
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")
    label = datetime.now(timezone.utc).strftime("parallel-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
    run(SERVER, ROOT / "opbench/results" / label)

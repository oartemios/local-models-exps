"""Paired repeat measurements on Apple Silicon."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import io
import json
import platform
import shutil
from statistics import median
import subprocess
import time
import uuid

from . import context as ctx
from . import parallel as par
from .cases import suite

GROUPS = (("O", "P"), ("Q", "R"), ("S", "T"), ("U", "V"),
          ("H", "J"), ("L0", "L", "N"))
CONTROL = "Write consecutive integers from 1 through 200 separated by commas. Start at 1."


def plan(scope):
    groups = {"all": GROUPS, "context": GROUPS[:4], "parallel": GROUPS[4:]}[scope]
    order = [m for group in groups for m in group]
    # Rotate whole groups to avoid always starting with the same pair.
    shifted = [m for group in groups[1:] + groups[:1] for m in group]
    return [(i, m) for i, block in enumerate(
        (order, order[::-1], shifted[::-1], shifted), 1) for m in block]


def snapshot(pids):
    result = ctx.memory(pids)
    if shutil.which("apple-smi"):
        try:
            raw = subprocess.check_output(["apple-smi", "--json"], text=True, timeout=6,
                                          stderr=subprocess.DEVNULL)
            def clean(pairs):
                return {k: v for k, v in pairs if not any(
                    part in k.lower() for part in ("process", "pid", "serial", "username", "hostname"))}
            result["apple_smi"] = json.loads(raw, object_pairs_hook=clean)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            result["apple_smi_error"] = type(exc).__name__
    return result


def probe(url, model):
    start = time.monotonic()
    body = ctx.post(url, {"model": model, "messages": [{"role":"user", "content":CONTROL}],
                          "max_tokens": 48, "temperature": 0, "cache_prompt": False,
                          "chat_template_kwargs": {"enable_thinking": False}}, 180)
    elapsed = time.monotonic() - start
    timing = body.get("timings") or {}
    n = (body.get("usage") or {}).get("completion_tokens") or timing.get("predicted_n", 0)
    if n < 32 or not body.get("choices"):
        raise RuntimeError(f"Контроль {model} дал только {n} токенов, требуется минимум 32")
    return dict(n=n, seconds=elapsed, rate=n/elapsed, timings=timing)


def trial(binary, folder, tag, mode, sources, info):
    context = mode in ctx.MODES
    if context:
        slots = 1
        models = [ctx.GPU, ctx.CPU] if mode in "ST" else [ctx.GPU]
    else:
        slots, clients = par.PLAN[mode]
        models = par.PAIR[:1] if mode in ("H", "J") else par.PAIR
    urls, pids, flags = {}, [], []
    info.update(servers={}, flags=flags)
    with ExitStack() as stack:
        for i, model in enumerate(models):
            layers = 0 if model == ctx.CPU and mode in ("S", "T", "N") else 99
            config = info["servers"][model] = {}
            pid, url = stack.enter_context(par.server(binary, model, slots, layers,
                                                       folder / f"{tag}-{i}.log", config))
            urls[model] = url
            pids.append(pid)
        info["warm"] = {m: probe(urls[m], m) for m in models}
        info["before"] = snapshot(pids)
        info["pre"] = {m: probe(urls[m], m) for m in models}
        buffer = io.StringIO()
        if context:
            info.update(ctx.batch(mode, sources, urls, buffer))
        else:
            par.execute(tag, clients, urls, buffer, list(suite()), info)
        info["post"] = {m: probe(urls[m], m) for m in models}
        info["after"] = snapshot(pids)
    for m in models:
        before, after = info["pre"][m], info["post"][m]
        drift = after["rate"]/before["rate"] - 1
        after["drift_pct"] = drift * 100
        if abs(drift) > .10 or before["n"] != after["n"]:
            flags.append(f"{m} контроль {drift:+.1%}")
        observed = info["servers"][m]["slots_seen"]
        if observed and observed != [slots]:
            flags.append(f"{m} slots={observed}")
    rows = [json.loads(s) for s in buffer.getvalue().splitlines()]
    info["count"] = len(rows)
    for row in rows:
        row["series"] = tag
    if context:
        info["p95"] = max(row["latency"] for row in rows)
        if mode == "O" and info["cache"]:
            flags.append("O использует кэш")
        if mode == "P" and not info["cache"]:
            flags.append("P без подтверждения кэша")
    calls = rows + [r["selector"] for r in rows if r.get("selector")]
    rates = []
    for r in calls:
        t = r["response"].get("timings") or {}
        if max(t.get("prompt_ms") or 0, t.get("predicted_ms") or 0) > r["seconds"]*1000 + 1:
            flags.append("аномалия таймера")
        elif t.get("predicted_per_second"):
            rates.append(t["predicted_per_second"])
    info["decode_median"] = median(rates) if rates else None
    return rows


def report(meta):
    data = meta["runs"]
    lines = ["# Повторные замеры", "",
             "| Режим | Повторы | Принято | Медиана, с | Мин–макс, с | p95, с | С флагами |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode in dict.fromkeys(m for _, m in meta["plan"]):
        group = [r for tag, r in data.items() if tag.endswith("-"+mode) and r.get("done")]
        if not group:
            continue
        w = [r["wall"] for r in group]
        ok = sum(r["ok"] for r in group)
        n = sum(r["count"] for r in group)
        lines.append(f"| {mode} | {len(w)} | {ok}/{n} | {median(w):.2f} | "
                     f"{min(w):.2f}–{max(w):.2f} | {median(r['p95'] for r in group):.2f} | "
                     f"{sum(bool(r['flags']) for r in group)} |")
    lines += ["", "## Парное ускорение", "", "Значение выше 1 означает ускорение второго режима.",
              "Учитываются все законченные пары. Проверь качество и флаги.", ""]
    for a,b in [("O","P"),("Q","R"),("S","T"),("U","V"),("H","J"),("L0","L"),("L0","N"),("L","N")]:
        ratios = []
        for i in range(1,5):
            x,y = (data.get(f"{i}-{m}", {}) for m in (a,b))
            if x.get("done") and y.get("done"):
                ratios.append(x["wall"]/y["wall"])
        if ratios:
            lines.append(f"- {a} → {b} · {median(ratios):.2f}× · " +
                         ", ".join(f"{r:.2f}" for r in ratios))
    lines += ["", "## Проверка условий", ""]
    for tag, info in data.items():
        if info.get("flags"):
            lines.append(f"- {tag} · " + ", ".join(dict.fromkeys(info["flags"])))
    if not meta["complete"]:
        lines += ["", "**Прогон неполный.**"]
    return "\n".join(lines)+"\n"


def run(binary, folder, scope="all", pause=15, idle=120):
    sources = ctx.corpus()
    schedule = plan(scope)
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(start=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                plan=schedule, pause=pause, idle=idle, complete=False, runs={},
                apple_smi=bool(shutil.which("apple-smi")), control=CONTROL,
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ctx.ROOT/"opbench").glob("*.py")})
    print(folder, f"Серий {len(schedule)}. Пауза перед стартом {idle} с.",
          "apple-smi:", meta["apple_smi"], flush=True)
    time.sleep(idle)
    with (folder / "rows.jsonl").open("x", encoding="utf-8") as output:
        for index, (i, mode) in enumerate(schedule, 1):
            tag = f"{i}-{mode}"
            if index > 1:
                time.sleep(pause)
            info = meta["runs"][tag] = {}
            print(index, "/", len(schedule), tag, flush=True)
            try:
                rows = trial(binary, folder, tag, mode, sources, info)
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=output)
                output.flush()
                info["done"] = True
                meta["complete"] = index == len(schedule)
            finally:
                for name, value in [("run.json",json.dumps(meta, indent=2)),("report.md",report(meta))]:
                    tmp = folder / (name+".tmp")
                    tmp.write_text(value, encoding="utf-8")
                    tmp.replace(folder/name)
    print(report(meta), folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["all","context","parallel"], default="all")
    args = parser.parse_args()
    for path in [par.SERVER, *(ctx.ROOT/"models"/f"{m}.gguf" for m in par.PAIR)]:
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")
    label = datetime.now(timezone.utc).strftime("reliable-%Y%m%dT%H%M%SZ-")+uuid.uuid4().hex[:6]
    run(par.SERVER, ctx.ROOT/"opbench/results"/label, args.scope)

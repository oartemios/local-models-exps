"""O–V. Compare context strategies on a fixed, local subset of opbench."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import re
import time
import uuid

from .__main__ import ROOT, post
from .cases import Case
from .check import check
from .parallel import server, sample
from .residency import PAIR, SERVER

CPU, GPU = PAIR
FILES = ("__main__.py", "check.py", "residency.py")
# Query, file, enclosing function, exact evidence line. Only the query goes to retrieval.
TASKS = [
    ("Какой строкой задаётся CLI-параметр --limit с его значением по умолчанию?",
     FILES[0], "main", 'parser.add_argument("--limit", type=int, default=256)'),
    ("Где выбрасывается исключение при duplicate key в объекте JSON?",
     FILES[1], "unique", 'raise ValueError("duplicate key")'),
    ("Где при чтении списка моделей из id удаляется суффикс .gguf?",
     FILES[2], "snapshot", 'name = entry.get("id", "").removesuffix(".gguf")'),
    ("Как копируется finish_reason из choice в строку результата запроса?",
     FILES[0], "measure", 'row["finish_reason"] = choice.get("finish_reason")'),
    ("Какую строку выполняет проверка при finish == length для незавершённого ответа?",
     FILES[1], "check", 'return "truncated" if finish == "length" else "unfinished", []'),
    ("Где при остановке роутера отправляется сигнал SIGTERM группе процессов?",
     FILES[2], "router", "os.killpg(proc.pid, signal.SIGTERM)"),
]
MODES = "OPQRSTUV"


def corpus():
    files = {f: (Path(__file__).parent / f).read_text(encoding="utf-8") for f in FILES}
    functions = {}
    for name, source in files.items():
        lines = source.splitlines()
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                functions[name, node.name] = "\n".join(lines[node.lineno-1:node.end_lineno])
    for _, name, func, line in TASKS:
        if line not in map(str.strip, functions[name, func].splitlines()):
            raise ValueError(f"Изменился исходник {name} / {func}. Проверь эталон.")
    return files, functions


def rank(query, items):
    def tokens(s):
        return set(re.findall(r"--[a-z0-9-]+|[a-zA-Z_][a-zA-Z_0-9]*", s.lower()))
    terms = tokens(query)
    return max(items, key=lambda key: len(terms & tokens(items[key])))


def ask(url, model, case, cache):
    payload = case.payload(model, 160)
    payload["cache_prompt"] = cache
    start = time.monotonic()
    body = post(url, payload, 300)
    choice = body["choices"][0]
    content = choice["message"]["content"]
    status, fields = check(case, content, choice.get("finish_reason"))
    timing = body.get("timings") or {}
    seconds = time.monotonic() - start
    return dict(seconds=seconds, payload=payload, response=body, status=status,
                fields=fields, cache=timing.get("cache_n"), prompt=timing.get("prompt_n"),
                suspect_prompt_time=(timing.get("prompt_ms") or 0) > seconds * 1000 + 1)


def prepare(mode, index, sources, urls, epoch):
    start = time.monotonic()
    files, functions = sources
    query = TASKS[index][0]
    selector = None
    if mode in "OP":
        selected = files
    elif mode in "RUV":
        name, func = rank(query, functions)
        selected = {name: functions[name, func]}
    else:
        if mode in "ST":
            catalog = "\n".join(f + ": " + ", ".join(fn for n, fn in functions if n == f)
                                for f in FILES)
            task = Case("select-file", f"Выбери файл для вопроса.\n{catalog}\n{query}",
                        {"file": TASKS[index][1]}, {"file": list(FILES)})
            selector = ask(urls[CPU], CPU, task, True)
            if selector["status"] in ("ok", "wrong"):
                name = json.loads(selector["response"]["choices"][0]["message"]["content"])["file"]
            else:
                name = rank(query, files)
                selector["fallback"] = True
        else:
            name = rank(query, files)
        selected = {name: files[name]}
    text = "\n\n".join(f"### {f}\n{s}" for f, s in selected.items())
    return dict(context=text, selected=list(selected), selector=selector,
                prep_start=start-epoch, prep_end=time.monotonic()-epoch)


def answer(mode, index, prep, urls, epoch, history):
    query, name, func, line = TASKS[index]
    evidence = prep.pop("context")
    state = {"question": query, "sources": prep["selected"]}
    if mode in "UV":
        # Identical recorded tool history for U/V, independent of previous model errors.
        history.append(dict(state, source=evidence))
        evidence = json.dumps(history if mode == "U" else history[-1:], ensure_ascii=False)
    prompt = (evidence + "\n\nВопрос: " + query +
              "\nВерни file (имя файла), function (имя функции), line (одна точная строка "
              "исходника без внешних пробелов и номера строки).")
    expected = dict(file=name, function=func, line=line)
    case = Case(f"source-{index}", prompt, expected, {})
    started = time.monotonic()-epoch
    result = ask(urls[GPU], GPU, case, mode != "O")
    end = time.monotonic()-epoch
    return dict(series=mode, case=case.id, expected=expected, **prep, **result,
                answer_start=started, end=end, latency=end-prep["prep_start"])


def batch(mode, sources, urls, output):
    rows, history = [], []
    with ThreadPoolExecutor(max_workers=1) as pool:
        epoch = time.monotonic()
        future = None
        for i in range(len(TASKS)):
            prep = future.result() if future else prepare(mode, i, sources, urls, epoch)
            if mode == "T" and i+1 < len(TASKS):
                future = pool.submit(prepare, mode, i+1, sources, urls, epoch)
            row = answer(mode, i, prep, urls, epoch, history)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
            print(mode, row["case"], row["status"], round(row["latency"], 2), flush=True)
    wall = rows[-1]["end"]
    calls = rows + [r["selector"] for r in rows if r["selector"]]
    correct = sum(r["status"] == "ok" for r in rows)
    def total(key):
        return sum(r[key] for r in calls) if all(isinstance(r[key], int) for r in calls) else None
    return dict(wall=wall, ok=correct, calls=len(calls), prompt=total("prompt"),
                cache=total("cache"), cost=wall/correct if correct else None,
                outliers=sum(r["suspect_prompt_time"] for r in calls),
                overlaps=sum(r["prep_start"] < prev["end"] for prev, r in zip(rows, rows[1:])),
                selector_ok=sum(r["selector"]["status"] == "ok" for r in rows if r["selector"]))


def report(meta):
    lines = ["# Экономика контекста", "",
             "| Серия | Принято | Вызовы | Время, с | с / принято | Вход заново | Из кэша |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, info in meta["runs"].items():
        if "wall" in info:
            cost = f"{info['cost']:.2f}" if info['cost'] else "—"
            lines.append(f"| {mode} | {info['ok']}/{len(TASKS)} | {info['calls']} | "
                         f"{info['wall']:.2f} | {cost} | {info['prompt']} | {info['cache']} |")
    lines += ["", "O/P — весь код без/с запросом кэширования. Q/R — поиск файла/функции.",
              "S/T — выбор файла Bonsai последовательно/с перекрытием. U/V — история/внешнее состояние.",
              "Токены и время включают отбор Bonsai. None означает отсутствие метрики."]
    if not meta["complete"]:
        lines.append("**Неполный запуск.**")
    return "\n".join(lines) + "\n"


def memory(pids):
    data = sample(pids)
    if platform.system() == "Darwin":
        try:
            raw = subprocess.check_output(["vm_stat"], timeout=3, text=True)
            data["vm_pages"] = {key: int(count) for key, count in re.findall(
                r"^(Pageins|Pageouts|Swapins|Swapouts|Pages occupied by compressor):\s+(\d+)",
                raw, re.MULTILINE)}
        except (OSError, subprocess.SubprocessError):
            data["vm_pages"] = None
    return data


def run(binary, folder):
    sources = corpus()
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(complete=False, platform=platform.platform(), runs={},
                sources={k: hashlib.sha256(v.encode()).hexdigest() for k,v in sources[0].items()})
    print(folder, flush=True)
    with (folder / "rows.jsonl").open("x", encoding="utf-8") as output:
        for mode in MODES:
            info = meta["runs"][mode] = {"servers": {}}
            try:
                with ExitStack() as stack:
                    urls, pids = {}, []
                    for model in ([GPU, CPU] if mode in "ST" else [GPU]):
                        details = info["servers"][model] = {}
                        pid, url = stack.enter_context(server(binary, model, 1, 0 if model == CPU else 99,
                                                              folder / f"{mode}-{model}.log", details))
                        urls[model] = url
                        pids.append(pid)
                        warm = post(url, {"model": model, "messages": [{"role":"user","content":"Reply OK"}],
                                          "max_tokens": 4, "temperature": 0}, 180)
                        if not warm.get("choices"):
                            raise RuntimeError(f"Ошибка прогрева {model}")
                    info["before"] = memory(pids)
                    info.update(batch(mode, sources, urls, output))
                    info["after"] = memory(pids)
                meta["complete"] = mode == MODES[-1]
            finally:
                (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                (folder / "report.md").write_text(report(meta), encoding="utf-8")
    print(report(meta), folder)


if __name__ == "__main__":
    for path in [SERVER, *(ROOT / "models" / f"{m}.gguf" for m in PAIR)]:
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")
    label = datetime.now(timezone.utc).strftime("context-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
    run(SERVER, ROOT / "opbench/results" / label)

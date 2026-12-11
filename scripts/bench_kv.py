#!/usr/bin/env python3
"""Замер KV-кванта на длинном контексте (холодные прогоны).

tg измеряется ПОСЛЕ префилла длинного промпта — это реальный режим сервера,
в отличие от tg128 на пустом контексте. Все конфиги с -fa on.

  python3 scripts/bench_kv.py
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_spec as bs

ROOT = bs.ROOT
PORT = 8093
URL = f"http://127.0.0.1:{PORT}"
LOG = Path("/private/var/folders/qm/d8xdbm1j4w96y2_8n3z6kkjr0000gp/T/opencode/bench_kv_server.log")

MODELS = [
    # (имя, bin, model, backend, [(ctx, target_prompt_tokens)])
    ("bonsai2-2b-cpu", "prism/kleidiai/llama-prism-b12232-f702476/llama-server",
     "models/bonsai2-2b-PQ2_0.gguf", "-ngl 0 -t 4 -rea off",
     [(8192, 7400), (16384, 15400)]),
    ("qwen3-4b-metal", "llama-server",
     "models/Qwen3-4B-Q4_K_M.gguf", "-ngl 99 -t 4",
     [(8192, 7400)]),
]
KV_TYPES = ["f16", "q8_0", "q4_0"]


def post(path, payload):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def start(bin_, model, backend, ctx, kv):
    cmd = [bin_, "-m", str(ROOT / model), "-c", str(ctx), "-fa", "on",
           "-ctk", kv, "-ctv", kv,
           "--host", "127.0.0.1", "--port", str(PORT)] + backend.split()
    log = open(LOG, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(240):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc, log
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(f"server died, see {LOG}")
    proc.kill()
    raise RuntimeError("startup timeout")


def stop(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()


def make_prompt(target):
    unit = bs.long_doc("ru") + "\n\n"
    text = unit * max(1, target // 250)
    for _ in range(3):
        n = len(post("/tokenize", {"content": text})["tokens"])
        if abs(n - target) / target < 0.05:
            break
        text = text[:int(len(text) * target / n)]
    return text, n


def main():
    results = {}
    for name, bin_, model, backend, ctxs in MODELS:
        for ctx, target in ctxs:
            for kv in KV_TYPES:
                label = f"{name} ctx{ctx} kv={kv}"
                proc, log = start(bin_, model, backend, ctx, kv)
                try:
                    post("/v1/chat/completions", {"messages": [{"role": "user", "content": "ok"}],
                                                  "max_tokens": 4})
                    doc, n = make_prompt(target)
                    body = post("/v1/chat/completions", {
                        "messages": [{"role": "user",
                                      "content": doc + "\nСуммируй текст в трёх предложениях."}],
                        "temperature": 0, "max_tokens": 128,
                        "chat_template_kwargs": {"enable_thinking": False},
                    })
                    t = body.get("timings") or {}
                    row = {"prompt_n": n,
                           "tg": t.get("predicted_per_second"),
                           "pp": t.get("prompt_per_second")}
                    results[label] = row
                    print(f"{label:38s} prompt {n:6d} | tg {row['tg']:6.1f} | pp {row['pp']:7.1f}", flush=True)
                except Exception as e:
                    print(f"{label:38s} FAILED: {e}", flush=True)
                    results[label] = {"error": str(e)}
                finally:
                    stop(proc, log)
    out = ROOT / "scripts/bench_kv_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
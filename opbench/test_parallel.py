from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from .parallel import PLAN, run

FAKE = """#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys, json, time
args = sys.argv
print("n_slots =", args[args.index("-np")+1], flush=True)
class Handler(BaseHTTPRequestHandler):
    def send(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.send({"status":"ok"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] in args[args.index("-m")+1]
        time.sleep(.003)
        self.send({"choices":[{"finish_reason":"stop","message":{"content":"{}"}}],
                   "usage":{"completion_tokens":2},"timings":{"cache_n":3,"prompt_n":1}})
ThreadingHTTPServer(("127.0.0.1", int(args[-1])), Handler).serve_forever()
"""


class Parallel(unittest.TestCase):
    def test_matrix(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            binary = Path(tmp) / "fake"
            binary.write_text(FAKE)
            binary.chmod(0o755)
            folder = Path(tmp) / "results"
            run(binary, folder)
            meta = json.loads((folder / "run.json").read_text())
            self.assertTrue(meta["complete"])
            rows = [json.loads(s) for s in (folder / "rows.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1020)
            self.assertEqual(list(meta["runs"]), [f"{i}-{n}" for i, order in
                [(1, list(PLAN)), (2, list(reversed(PLAN)))] for n in order])
            for label, info in meta["runs"].items():
                name = label.split("-")[1]
                group = [r for r in rows if r["series"] == label]
                self.assertEqual(len(set((r["model"], r["case"]) for r in group)),
                                 60 if name[0] in "LMN" else 30)
                self.assertEqual(info["cache_pct"], 75)
                self.assertAlmostEqual(info["tps"] * info["wall"], len(group)*2)
                for model, config in info["servers"].items():
                    argv = config["argv"]
                    self.assertEqual(config["slots_seen"], [PLAN[name][0]])
                    self.assertEqual(argv[argv.index("-ngl")+1],
                                     "0" if name.startswith("N") and model.startswith("bonsai") else "99")
                if info["lanes"] == 1:
                    self.assertTrue(all(x["end_s"] <= y["start_s"] for x, y in zip(group, group[1:])))
                else:
                    self.assertGreater(sum(x["seconds"] for x in group), info["wall"])

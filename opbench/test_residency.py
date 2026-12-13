import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
import io

from .residency import MODELS, run

FAKE = """#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys, json
seen = set()
assert sys.argv[sys.argv.index("-np")+1] == "1"
cap = int(sys.argv[sys.argv.index("--models-max")+1])
class Handler(BaseHTTPRequestHandler):
    def send(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.send({"data": [{"id": m, "status": {"value":"loaded"}} for m in seen]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.add(body["model"])
        assert len(seen) <= cap
        self.send({"choices":[{"finish_reason":"stop","message":{"content":"{}"}}]})
print("n_slots = 1", flush=True)
HTTPServer(("127.0.0.1", int(sys.argv[-1])), Handler).serve_forever()
"""


class Experiment(unittest.TestCase):
    def test_matrix(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            binary = Path(tmp) / "fake"
            binary.write_text(FAKE)
            binary.chmod(0o755)
            folder = Path(tmp) / "output"
            run(binary, folder)
            meta = json.loads((folder / "run.json").read_text())
            self.assertTrue(meta["complete"])
            rows = [json.loads(s) for s in (folder / "rows.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 270)
            for name in "CDEF":
                info = meta["runs"][name]
                self.assertEqual(info["slot_counts_in_log"], ["1"])
                self.assertEqual(MODELS[0] in info["after"], name in "CE")
                self.assertEqual(sum(r["series"] == name for r in rows), info["count"])
                self.assertEqual(any(r["model"] == MODELS[0] and r["series"] == name
                                     for r in rows), name == "C")

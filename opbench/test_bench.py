import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest

from .__main__ import MODELS, ROOT, schedule
from .cases import suite
from .check import check, replay


class Tests(unittest.TestCase):
    def test_dataset(self):
        cases = list(suite())
        self.assertEqual(len({c.id for c in cases}), 30)
        for c in cases:
            self.assertEqual(check(c, json.dumps(c.expected), "stop"), ("ok", []))
        for order, changes in [("grouped", 2), ("alternate", 89)]:
            plan = schedule(cases, MODELS, order)
            self.assertEqual(len(plan), 90)
            self.assertEqual(sum(a[0] != b[0] for a, b in zip(plan, plan[1:])), changes)

    def test_rejections(self):
        case = next(c for c in suite() if c.id == "verify-0")
        for text, reason in [
            ("{", "invalid_json"), ('{"total":0,"total":1}', "invalid_json"),
            ('{"total":true,"status":"ok"}', "schema"), ("{}", "schema"),
            ('{"total":81725,"status":"bad"}', "schema"),
            ('{"total":1,"status":"ok"}', "wrong"),
        ]:
            self.assertEqual(check(case, text, "stop")[0], reason)
        self.assertEqual(check(case, json.dumps(case.expected), "length")[0], "truncated")
        self.assertEqual(check(case, "{}", None)[0], "unfinished")

    def test_edits(self):
        case = next(c for c in suite() if c.id == "edit-0")
        for line, expected in [("return (a+b)", "ok"), ("return a-b", "wrong"),
                               ("return (", "wrong"), ("return a+b; x=1", "wrong")]:
            self.assertEqual(check(case, json.dumps({"line": line}), "stop")[0], expected)

    def test_archive(self):
        rows = list(replay(ROOT))
        self.assertGreaterEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["correct_numeric_rows_and_sku"], 24)
            self.assertEqual(row["computed"], 39767.5)
            self.assertEqual(row["stated"], 21876)
            self.assertTrue(row["missing_due_date"])

    def test_http_run(self):
        answers = {c.task: c.expected for c in suite()}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                answer = answers[req["messages"][-1]["content"]]
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"finish_reason": "stop",
                    "message": {"content": json.dumps(answer)}}]}).encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cli = [sys.executable, "-m", "opbench"]
            try:
                subprocess.run(cli + ["run", "--order", "alternate", "--out", tmp,
                               "--url", f"http://127.0.0.1:{server.server_port}/v1/chat/completions"],
                               cwd=ROOT, timeout=30, check=True, stdout=subprocess.PIPE)
            finally:
                server.shutdown()
                thread.join()
            folder, = Path(tmp).iterdir()
            log = folder / "rows.jsonl"
            rows = [json.loads(s) for s in log.read_text().splitlines()]
            self.assertEqual(len(rows), 90)
            self.assertTrue(all(r["status"] == "ok" for r in rows))
            self.assertEqual(sum(r["model_changed"] for r in rows), 89)
            rebuilt = subprocess.check_output(cli + ["report", "--input", log], cwd=ROOT, text=True)
            self.assertEqual(rebuilt.strip(), (folder / "report.md").read_text().strip())

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import reliable as r
from .test_parallel import FAKE


class Repeats(unittest.TestCase):
    def test_order(self):
        for scope in ("all", "context", "parallel"):
            order = r.plan(scope)
            for group in r.GROUPS:
                if (1, group[0]) in order:
                    self.assertEqual(sum(order.index((i,group[0])) < order.index((i,group[-1]))
                                         for i in range(1,5)), 2)

    def test_probe(self):
        with patch.object(r.ctx,"post",return_value={"choices":[{}],"usage":{"completion_tokens":4}}):
            with self.assertRaises(RuntimeError):
                r.probe("local","model")

    def test_report(self):
        runs = {}
        for i,t in enumerate([1,1,1,20],1):
            for m in "OP":
                runs[f"{i}-{m}"] = dict(done=True,wall=t if m=="O" else .5,ok=1,count=1,p95=1,flags=[])
        result = r.report(dict(complete=True,plan=r.plan("context"),runs=runs))
        self.assertIn("O → P · 2.00×",result)
        self.assertIn("1.00–20.00",result)

    def test_http(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            binary = Path(tmp)/"fake"
            binary.write_text(FAKE.replace('"completion_tokens":2','"completion_tokens":48'))
            binary.chmod(0o755)
            out = Path(tmp)/"test"
            with patch.object(r,"plan",return_value=[(1,m) for m in ("O","T","J","N")]):
                r.run(binary,out,pause=0,idle=0)
            meta = json.loads((out/"run.json").read_text())
            self.assertTrue(meta["complete"])
            self.assertIn("O использует кэш",meta["runs"]["1-O"]["flags"])
            self.assertEqual(len((out/"rows.jsonl").read_text().splitlines()),102)
            self.assertEqual(len(meta["runs"]["1-N"]["post"]),2)

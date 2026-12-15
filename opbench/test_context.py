from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from .context import MODES, TASKS, corpus, rank, run
from .test_parallel import FAKE


class ContextTest(unittest.TestCase):
    def test_evidence(self):
        files, functions = corpus()
        for question, name, func, line in TASKS:
            self.assertEqual(rank(question, files), name)
            self.assertEqual(rank(question, functions), (name, func))
            self.assertIn(line, files[name])

    def test_experiment(self):
        script = FAKE.replace("class Handler", "tasks = " + repr(TASKS) + "\nclass Handler")
        script = script.replace("time.sleep(.003)", """
        question = body['messages'][-1]['content']
        answer = {}
        if 'response_format' in body:
            for q, name, func, line in tasks:
                if q in question.rsplit('Вопрос: ', 1)[-1]:
                    answer = {'file':name}
                    if 'bonsai' not in body['model']:
                        answer.update(function=func,line=line)
                    break
            if 'bonsai' not in body['model']:
                time.sleep(.025)
        """).replace('"content":"{}"', '"content":json.dumps(answer)')
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            binary = Path(tmp) / "fake"
            binary.write_text(script)
            binary.chmod(0o755)
            folder = Path(tmp) / "output"
            run(binary, folder)
            meta = json.loads((folder / "run.json").read_text())
            self.assertTrue(meta["complete"])
            rows = [json.loads(s) for s in (folder / "rows.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 48)
            self.assertEqual(sum(m["calls"] for m in meta["runs"].values()), 60)
            for mode in MODES:
                m = meta["runs"][mode]
                self.assertEqual(m["ok"], 6)
                self.assertEqual(m["overlaps"], 5 if mode == "T" else 0)
            for i in range(6):
                a, b = rows[i]["payload"], rows[6+i]["payload"]
                self.assertFalse(a.pop("cache_prompt"))
                self.assertTrue(b.pop("cache_prompt"))
                self.assertEqual(a, b)
                self.assertEqual(rows[24+i]["payload"], rows[30+i]["payload"])
            self.assertGreater(len(str(rows[41]["payload"])), len(str(rows[47]["payload"])))

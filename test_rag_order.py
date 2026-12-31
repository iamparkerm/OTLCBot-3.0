import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rag_order as r


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.data = r.m.fixture()
        notes, near = r.scale.corpus(self.data["sections"], 2000)
        text = "".join(f"## {t}\n{b}\n\n" for t, b in notes.items())
        results = [dict(id=c["id"], titles=(c["targets"] + list(near))[:3]) for c in self.data["cases"]]
        self.source = dict(arm="C", size=2000, fixture=r.m.BLOB, results=results,
                           corpus=r.sha256(text.encode()).hexdigest())

    def test_schedule(self):
        jobs = r.schedule(self.data, self.source)
        self.assertEqual(len(jobs), 36)
        for i in range(0, 36, 3):
            case = jobs[i][0]
            group = {arm: notes for _, arm, notes in jobs[i:i+3]}
            self.assertEqual(set(group["A"]), set(case["targets"]))
            self.assertEqual(group["B"], group["C"])
            n = len(group["A"])
            self.assertEqual(list(group["A"]), list(group["B"])[:n])
            self.assertEqual(list(group["A"]), list(group["C"])[-n:])
            self.assertEqual(list(group["B"])[n:], list(group["C"])[:-n])
        for i in range(3):
            self.assertCountEqual([a for _, a, _ in jobs[i::3]], "ABC"*4)

    def test_incomplete(self):
        self.source["results"][4]["titles"] = []
        with self.assertRaises(ValueError):
            r.schedule(self.data, self.source)

    def test_resume_and_blind_review(self):
        def answer(model, think, messages, offer, **kwargs):
            self.assertFalse(offer)
            self.assertEqual(messages[0]["content"], r.m.ANSWER)
            payload = json.loads(messages[1]["content"])
            self.assertEqual(set(payload), {"notes", "question"})
            if chat.call_count == 6:
                raise KeyboardInterrupt
            case = next(c for c in self.data["cases"] if c["question"] == payload["question"])
            obj = dict(answer="sample answer", citations=case["targets"])
            return dict(role="assistant", content=json.dumps(obj))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(r.m.h, "ROOT", Path(tmp)),
              patch.object(r.m, "fixture", return_value=self.data),
              patch.object(r.m.h, "installed", return_value={"qwen3.5:4b": "mock"}) as installed,
              patch.object(r.m, "chat", side_effect=answer) as chat,
              contextlib.redirect_stdout(io.StringIO()) as stream):
            folder = Path(tmp) / "rag-results"
            folder.mkdir()
            (folder/"hybrid-a8in801s.jsonl").write_text(json.dumps(self.source)+"\n", encoding="utf-8")
            with patch("sys.argv", ["test"]), self.assertRaises(KeyboardInterrupt):
                r.main()
            path = next(folder.glob("order-*.jsonl"))
            with patch("sys.argv", ["test", "--resume", str(path)]):
                r.main()
            self.assertEqual(stream.getvalue().count("sample answer"), 12)
            self.assertNotIn("passed=", stream.getvalue())
            with patch("sys.argv", ["test", "--review", str(path), "--reject", "1"]):
                r.main()
            self.assertEqual(stream.getvalue().count("passed=11"), 3)
            self.assertEqual(chat.call_count, 37)
            self.assertEqual(installed.call_count, 2)
            rows = list(map(json.loads, path.read_text().splitlines()))
            rows[0].pop("output")
            r.review(rows, r.schedule(self.data, self.source), "none")
            self.assertIn("answered=11", stream.getvalue())

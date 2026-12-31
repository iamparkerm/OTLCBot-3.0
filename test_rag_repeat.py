import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rag_repeat as r

m = r.m


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.data = m.fixture()

    def test_only_extraction_prompt_changes(self):
        original = m.EXTRACT
        for c in self.data["cases"]:
            args = (c, self.data["model_cost_GiB"], lambda q: self.data["sections"], "test", False)
            with patch.object(m, "chat", return_value=dict(role="assistant", content="{}")) as chat:
                m.trial(*args)
                r.trial(*args)
                first, second = chat.call_args_list
                self.assertEqual(first.kwargs, second.kwargs)
                self.assertEqual(first.args[:2], second.args[:2])
                self.assertEqual(first.args[3:], second.args[3:])
                self.assertEqual(first.args[2][1:], second.args[2][1:])
                if c["kind"] == "agent":
                    self.assertEqual(first.args[2][0]["content"], original)
                    self.assertEqual(second.args[2][0]["content"], r.SHORT)
                else:
                    self.assertEqual(first, second)
            self.assertEqual(original, m.EXTRACT)

    def test_resume_and_review(self):
        model, think = m.h.parse_model("qwen")
        tags = {model: "model", m.h.encoder.MODEL: "embed"}
        original = m.EXTRACT

        def answer(*args, **kwargs):
            if chat.call_count == 8:
                raise KeyboardInterrupt
            obj = (dict(models=["Reed", "Pine"], citations=["Trail bundle"])
                   if kwargs["schema"] == m.NAMES else dict(answer="test", citations=[]))
            return dict(role="assistant", content=json.dumps(obj))

        with (tempfile.TemporaryDirectory() as folder, patch.object(m.h, "ROOT", Path(folder)),
              patch.object(m, "fixture", return_value=self.data),
              patch.object(m.h, "installed", return_value=tags) as installed,
              patch.object(m.h, "index", return_value=lambda q: self.data["sections"]),
              patch.object(m, "chat", side_effect=answer) as chat,
              contextlib.redirect_stdout(io.StringIO()) as stream):
            directory = Path(folder) / "rag-results"
            directory.mkdir()
            baseline = directory / "managed-5zxa2dzc.jsonl"
            config = dict(blob=m.BLOB, digest="model", embedder="embed", runner="original")
            raw = "".join(json.dumps(dict(id=c["id"], config=config, model=model,
                think=think, actions=[], sections=[])) + "\n" for c in self.data["cases"])
            baseline.write_text(raw, encoding="utf-8")
            with patch("sys.argv", ["test"]), self.assertRaises(KeyboardInterrupt):
                r.main()
            self.assertEqual(m.EXTRACT, original)
            path = next(directory.glob("repeat-*.jsonl"))
            self.assertEqual(len(path.read_text().splitlines()), 7)
            with patch("sys.argv", ["test", "--resume", str(path)]):
                r.main()
            with patch("sys.argv", ["test", "--review", str(path), "--reject", "3"]):
                r.main()
            self.assertEqual(baseline.read_text(), raw)
            self.assertEqual(len(path.read_text().splitlines()), 20)
            self.assertEqual(chat.call_count, 21)
            self.assertEqual(installed.call_count, 2)
            self.assertIn("agent n 4 action_ok=4 coverage=4 answered=4 cited=4 substance=4 passed=4",
                          stream.getvalue())

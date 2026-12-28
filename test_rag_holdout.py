"""Offline tests. No holdout question is sent to a live model."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import rag_holdout as h
from test_rag_agent import SEARCH, RAM, MODELS, batch, call


def reply(**obj):
    return dict(role="assistant", content=json.dumps(obj))


class Holdout(unittest.TestCase):
    def setUp(self):
        self.data = h.load_fixture()
        self.cases = self.data["cases"]

    def test_plan(self):
        plan = [(c["id"], a) for c, a in h.schedule(self.cases)]
        self.assertEqual(len(set(plan)), 60)
        self.assertEqual(len(self.data["sections"]), 17)
        self.assertEqual(len(self.cases), 20)

    @patch("rag_holdout.encoder.embed")
    def test_shared_search(self, embed):
        embed.side_effect = [[[1,0],[0,1],[-1,0],[0,-1]], [[1,0]]]
        find = h.index(dict(a="one", b="two", c="three", d="four"))
        self.assertEqual(list(find("test")), ["a", "b", "d"])

    @patch("rag_holdout.chat")
    def test_isolation(self, chat):
        def inspect(model, think, messages, offer, **kwargs):
            self.assertEqual(len(messages), 2)
            self.assertTrue(offer)
            self.assertEqual(messages[-1]["content"], "Test question")
            self.assertNotIn("DO_NOT_SEND", json.dumps([messages, kwargs["tools"]]))
            return reply(answer="Guess", citations=[])
        chat.side_effect = inspect
        c = dict(id=123, kind="DO_NOT_SEND", question="Test question", key="DO_NOT_SEND",
                 fixture={"hidden":"DO_NOT_SEND"}, targets=["DO_NOT_SEND"])
        row = h.trial("test", False, c, "autonomous", self.data, Mock())
        self.assertTrue(row["answered"])
        self.assertFalse(row["eligible"])

    @patch("rag_holdout.chat")
    def test_capacity(self, chat):
        find = lambda q: {"Field kit": self.data["sections"]["Field kit"]}
        for c in self.cases[-4:]:
            models = ["Alder","Birch"]
            chat.side_effect = [reply(route="capacity"), reply(models=models, citations=["Field kit"])]
            row = h.trial("test", False, c, "orchestrated", self.data, find)
            self.assertTrue(row["eligible"])
            self.assertEqual(len(row["calls"]), 2)
            self.assertNotIn("available_GiB", str(chat.call_args.args[2]))
            self.assertEqual(row["actions"], [h.SEARCH, "memory", h.MODELS])

    @patch("rag_holdout.chat")
    def test_guided_wrong_selection(self, chat):
        chat.side_effect = [batch(SEARCH, RAM, MODELS),
                            reply(models=["Alder","Birch"], unloaded=["Alder"], citations=["Field kit"])]
        row = h.trial("test", False, self.cases[16], "guided", self.data, lambda q: {"Field kit":"text"})
        self.assertTrue(row["coverage"])
        self.assertFalse(row["ram_ok"])
        self.assertFalse(row["eligible"])

    @patch("rag_holdout.chat")
    def test_guard(self, chat):
        for calls in [(SEARCH,SEARCH), (SEARCH,call("other")), (SEARCH,)*5]:
            chat.return_value = batch(*calls)
            find = Mock()
            row = h.trial("test", False, self.cases[0], "autonomous", self.data, find)
            find.assert_not_called()
            self.assertFalse(row["actions"])
            self.assertFalse(row["eligible"])

    def test_citations(self):
        row = dict(output=dict(answer="example", citations=["Workshop"]),
                   actions=[h.SEARCH], sections=["Workshop","Shuttle"])
        h.grade(row, self.cases[12])
        self.assertTrue(row["coverage"])
        self.assertFalse(row["cited"])
        row["output"]["citations"] += ["Shuttle"]
        h.grade(row, self.cases[12])
        self.assertTrue(row["eligible"])

    @patch("rag_holdout.installed")
    @patch("rag_holdout.index")
    @patch("rag_holdout.chat")
    def test_batch_resume_review(self, chat, index, installed):
        installed.return_value = {h.encoder.MODEL:"embed", "gpt-oss:20b":"g", "qwen3.5:4b":"q"}
        def send(model, think, messages, offer, **kwargs):
            if messages[0]["content"] == h.ROUTE:
                return reply(route="solve")
            if model == "gpt-oss:20b" and offer:
                raise ValueError("fixture failure")
            return reply(answer="Mock answer", citations=[])
        chat.side_effect = send
        def cli(*args):
            out = io.StringIO()
            with patch("sys.argv", ["rag_holdout.py", *args]), redirect_stdout(out):
                h.main()
            return out.getvalue()
        with tempfile.TemporaryDirectory() as d, patch.object(h, "ROOT", Path(d)):
            cli()
            path, = (Path(d)/"rag-results").glob("holdout-*.jsonl")
            raw = path.read_text()
            self.assertEqual(len(raw.splitlines()), 120)
            chat.reset_mock()
            cli("--resume", str(path))
            chat.assert_not_called()
            installed.reset_mock()
            out = cli("--review", str(path))
            self.assertEqual(out.count("Mock answer"), 20)
            self.assertIn("passed=3", cli("--review", str(path), "--reject", "1"))
            installed.assert_not_called()
            self.assertEqual(raw, path.read_text())

"""Offline checks of 23B inputs, grading, and batch reporting."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rag_extract as e


def reply(name):
    return dict(role="assistant", content=json.dumps({"unloaded": name}))


class ExtractionTests(unittest.TestCase):
    def test_balanced(self):
        plan = list(e.schedule())
        self.assertEqual(len(plan), 28)
        for arm in e.ARMS:
            targets = []
            for label, case, reverse in plan:
                if arm != label:
                    continue
                records = e.fixture(label, case, reverse)[1]["benchmark_models"]
                self.assertEqual(len(records), 2)
                self.assertEqual(sum(r["loaded"] for r in records), 1)
                targets.extend((i, r["name"]) for i, r in enumerate(records) if not r["loaded"])
            self.assertEqual(len(targets), 4)
            self.assertEqual(len(set(targets)), 4)

    def test_controls(self):
        for case in ("B", "C"):
            for reverse in (True, False):
                arms = {a: e.fixture(a, case, reverse) for a in e.ARMS}
                for names in ("anon", "real"):
                    self.assertEqual(arms[names+"_false"][1], arms[names+"_word"][1])
                self.assertEqual(arms["full_data"][1], arms["full_goal"][1])
                self.assertEqual(arms["footprints"][1]["benchmark_models"],
                                 arms["full_data"][1]["benchmark_models"])
                self.assertNotIn("footprint_GiB", str(arms["real_word"][1]))
                self.assertNotIn("available_GiB", arms["footprints"][1])
            self.assertEqual(e.fixture("full_goal", case, False), (e.PROMPTS["python"], e.evidence(case)))

    @patch("rag_extract.chat")
    def test_order_and_names(self, chat):
        chat.return_value = reply(e.G)
        a, b, c = [e.trial(e.G, "low", "real_word", case, rev)
                   for case, rev in [("B", False), ("B", True), ("C", True)]]
        self.assertEqual([r["correct"] for r in [a,b,c]], [True, True, False])
        self.assertEqual([r["first"] for r in [a,b,c]], [False, True, True])
        self.assertTrue(all(r["own"] for r in [a,b,c]))

    @patch("rag_extract.chat")
    def test_rejections(self, chat):
        chat.side_effect = [reply("other"), dict(role="assistant", content="{}"),
                            ValueError("Incomplete model response")]
        for error in ("unknown_name", "format", "response"):
            row = e.trial(e.Q, False, "anon_word", "C", False)
            self.assertEqual(row["error"], error)
            self.assertNotIn("selected", row)

    @patch("rag_extract.installed", return_value={e.Q:"q",e.G:"g"})
    @patch("rag_extract.chat")
    def test_batch(self, chat, tags):
        def oracle(model, think, messages, offer, observe):
            self.assertFalse(offer)
            self.assertEqual(len(messages), 2)
            records = json.loads(messages[1]["content"])["benchmark_models"]
            return reply(next(r["name"] for r in records if not r["loaded"]))
        chat.side_effect = oracle
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, patch.object(e, "__file__", str(Path(d)/"run.py")), \
                patch("sys.argv", ["rag_extract.py"]), redirect_stdout(out):
            e.main()
            path, = (Path(d)/"rag-results").glob("extract-*.jsonl")
            rows = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual(len(rows), 56)
        self.assertTrue(all(r["correct"] for r in rows))
        self.assertEqual(out.getvalue().count("4/4"), 14)
        self.assertEqual(out.getvalue().count("BBAA"), 4)
        self.assertEqual(out.getvalue().count("GGQQ"), 10)

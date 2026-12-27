"""Offline checks for Experiment 24. No data or model service required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import rag_workflows as w
from test_rag_agent import SEARCH, RAM, MODELS, batch, call


def answer(obj):
    return dict(role="assistant", content=obj if isinstance(obj, str) else json.dumps(obj))


def explain(a, b, left, fits):
    relation = "meets" if fits else "does not meet"
    return (f"Loading the missing model uses {b} GiB of {a} GiB, leaving {left} GiB. "
            f"This {relation} the 2 GiB reserve.")


NAMES = {"models": ["Qwen3.5 4B", "GPT‑OSS 20B"]}
DOCS = [(1, w.SOURCE, "Qwen3.5 4B and GPT-OSS 20B")]


class Workflows(unittest.TestCase):
    def test_available_variant(self):
        for decision in w.KEY.values():
            text = explain(*decision).replace("GiB, leaving", "GiB available, leaving")
            row = dict(decision=decision, evidence=True, decision_ok=True, explain_text=text)
            w.score_explanation(row)
            self.assertFalse(row["parsed"])
            self.assertTrue(row["recognized"] and row["faithful"] and row["passed"])
            row["explain_text"] = text.replace("2 GiB reserve", "4 GiB reserve")
            w.score_explanation(row)
            self.assertFalse(row["passed"])
            self.assertIsNone(w.explanation(text + " Additional claim."))

    @patch("rag_workflows.installed")
    def test_replay(self, tags):
        row = dict(model=w.Q, stage="complete", arm="orchestrated", seconds=1, calls=[],
                   decision=w.KEY["F"], evidence=True, decision_ok=True, passed=False,
                   explain_text="Loading the missing model uses 13 GiB of 12 GiB available, "
                                "leaving -1 GiB. This does not meet the 2 GiB reserve.")
        raw = json.dumps(row)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "workflow.jsonl"
            path.write_text(raw, encoding="utf-8")
            with patch("sys.argv", ["rag_workflows.py", "--score", str(path)]), redirect_stdout(out):
                w.main()
            self.assertEqual(path.read_text(encoding="utf-8"), raw)
        tags.assert_not_called()
        self.assertIn("parsed=0 recognized=1 faithful=1 passed=1", out.getvalue())

    def test_key(self):
        for case, expected in w.KEY.items():
            data = w.evidence(case)
            self.assertEqual(w.compute(data["available_GiB"], data["benchmark_models"], [w.Q,w.G]),
                             expected)
        self.assertTrue(w.KEY["D"][-1])
        self.assertEqual(w.KEY["F"][2], -1)

    def test_order(self):
        schedule = list(w.schedule(w.CASES))
        self.assertEqual(len(set(schedule)), 18)
        for i in range(3):
            self.assertEqual(w.Counter(a for _,a in schedule[i::3]), dict.fromkeys(w.ARMS, 2))

    def test_render(self):
        for key in w.KEY.values():
            self.assertEqual(w.explanation(explain(*key)), (*key, 2))
        self.assertIsNone(w.explanation(explain(*w.KEY["A"])+" Extra assertion."))

    @patch("rag_workflows.chat")
    def test_signed_value(self, chat):
        chat.side_effect = [answer({"intent":"ram_fit"}), answer(NAMES),
                            answer(explain(12, 13, 1, False))]
        row = w.trial("test", False, "F", "orchestrated", lambda q: DOCS)
        self.assertTrue(row["decision_ok"])
        self.assertTrue(row["parsed"])
        self.assertFalse(row["passed"])
        self.assertNotIn("available_GiB", str(chat.call_args_list[1].args))
        self.assertTrue(all(not c.args[3] for c in chat.call_args_list))

    @patch("rag_workflows.chat")
    def test_guided_wrong_model(self, chat):
        chat.side_effect = [batch(SEARCH, RAM, MODELS), answer(dict(NAMES, unloaded=w.Q)),
                            answer(explain(16, 3, 13, True))]
        row = w.trial("test", False, "A", "guided", lambda q: DOCS)
        self.assertTrue(row["verdict_ok"] and row["faithful"])
        self.assertFalse(row["decision_ok"] or row["passed"])

    @patch("rag_workflows.chat")
    def test_lucky_guess(self, chat):
        chat.side_effect = [answer(dict(NAMES, available=16, additional=13, remaining=3, fits=True)),
                            answer(explain(*w.KEY["A"]))]
        row = w.trial("test", False, "A", "autonomous", Mock())
        self.assertTrue(row["decision_ok"])
        self.assertFalse(row["passed"])

    @patch("rag_workflows.chat")
    def test_invalid_batch(self, chat):
        for calls in [(SEARCH,call("bad")), (SEARCH,SEARCH), (SEARCH,)*5]:
            chat.return_value = batch(*calls)
            find = Mock()
            row = w.trial("test", False, "B", "guided", find)
            find.assert_not_called()
            self.assertEqual(row["stage"], "investigate")
            self.assertFalse(row["reads"])

    @patch("rag_workflows.chat")
    def test_route(self, chat):
        chat.return_value = answer({"intent":"other"})
        find = Mock()
        row = w.trial("test", False, "B", "orchestrated", find)
        find.assert_not_called()
        self.assertEqual(row["stage"], "intent")

    @patch("rag_workflows.local_index", return_value=(lambda q: DOCS, {}, ("embed","digest")))
    @patch("rag_workflows.installed", return_value={w.Q:"q", w.G:"g"})
    @patch("rag_workflows.chat")
    def test_all(self, chat, tags, index):
        replies = []
        for _ in range(2):
            for case, arm in w.schedule(w.CASES):
                a,b,left,fits = w.KEY[case]
                if arm == "orchestrated":
                    replies.extend([answer({"intent":"ram_fit"}), answer(NAMES)])
                else:
                    replies.append(batch(SEARCH, RAM, MODELS))
                    if arm == "guided":
                        replies.append(answer(dict(NAMES, unloaded=w.Q if b==3 else w.G)))
                    else:
                        replies.append(answer(dict(NAMES, available=a, additional=b,
                                                   remaining=left, fits=fits)))
                replies.append(answer(explain(a,b,left,fits)))
        chat.side_effect = replies
        with tempfile.TemporaryDirectory() as d, patch.object(w, "__file__", str(Path(d)/"run.py")), \
                patch("sys.argv", ["rag_workflows.py"]), redirect_stdout(io.StringIO()):
            w.main()
            path, = (Path(d)/"rag-results").glob("workflow-*.jsonl")
            rows = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual(len(rows), 36)
        self.assertTrue(all(r["passed"] for r in rows))
        self.assertTrue(all(len(r["calls"])==3 for r in rows))

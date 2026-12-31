import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rag_managed as m


class ManagedTests(unittest.TestCase):
    def setUp(self):
        self.data = m.h.load_fixture()
        self.cases = self.data["cases"]
        self.costs = self.data["model_cost_GiB"]
        self.names = dict(models=["Alder", "Birch"], citations=["Field kit"])

    def run_case(self, case, obj, notes=None):
        notes = notes if notes is not None else {"Field kit": "The field kit needs Alder and Birch."}
        with patch.object(m, "chat", return_value=dict(role="assistant", content=json.dumps(obj))) as call:
            row = m.trial(case, self.costs, lambda q: notes, "mock", False)
            self.assertEqual(call.call_count, 1)
            self.assertFalse(call.call_args.args[3])
            payload = json.loads(call.call_args.args[2][-1]["content"])
            self.assertEqual(payload, dict(question=case["question"], notes=notes))
        m.grade(row, case)
        return row

    def test_direct_extra_read(self):
        row = self.run_case(self.cases[2], dict(answer="75%", citations=[]))
        self.assertTrue(row["eligible"])
        self.assertFalse(row["action_ok"])
        self.assertEqual(row["extra"], [m.h.SEARCH])

    def test_title_miss_and_invented_citation(self):
        case = self.cases[4]
        row = self.run_case(case, dict(answer="Hall", citations=case["targets"]), {})
        self.assertFalse(row["coverage"])
        self.assertFalse(row["eligible"])
        row = self.run_case(case, dict(answer="Hall", citations=["Invented"]),
                            dict.fromkeys(case["targets"], "text"))
        self.assertTrue(row["coverage"])
        self.assertFalse(row["cited"])

    def test_decision(self):
        c = dict(self.cases[-1], question="Can both models fit with 2 GiB left?",
                 fixture={"available_GiB": 9, "loaded": ["Alder"]}, key=[True, 2])
        row = self.run_case(c, self.names)
        self.assertTrue(row["eligible"])
        self.assertEqual(row["output"]["remaining"], 2)
        c.update(fixture={"available_GiB": 2, "loaded": ["Birch"]}, key=[False, -1])
        self.assertTrue(self.run_case(c, self.names)["ram_ok"])

    def test_reject_bad_inputs(self):
        c = dict(self.cases[-1], question="Can both models fit with 2 GiB free?")
        for models in ([], ["Birch", "Birch"], ["unknown"]):
            self.assertFalse(self.run_case(c, dict(self.names, models=models))["answered"])
        for reserve in ("2.5 GiB", "2 GiB or 3 GiB", "some RAM"):
            self.assertFalse(self.run_case(dict(c, question="Can both fit with " + reserve + "?"),
                                           self.names)["answered"])

    def test_no_label_routing(self):
        case = dict(self.cases[-1], question="What does the handbook say?")
        row = self.run_case(case, dict(answer="Unknown", citations=[]))
        self.assertEqual(row["missed"], ["memory", "read_models"])
        self.assertFalse(row["eligible"])

    def test_resume_and_review(self):
        tags = {m.h.parse_model("qwen")[0]: "mock", m.h.encoder.MODEL: "fake"}
        reply = dict(role="assistant", content='{"answer":"ok","citations":[]}')
        with (tempfile.TemporaryDirectory() as folder, patch.object(m.h, "ROOT", Path(folder)),
              patch.object(m, "fixture", return_value=dict(self.data, cases=self.cases[:3])),
              patch.object(m.h, "installed", return_value=tags) as installed,
              patch.object(m.h, "index", return_value=lambda q: {}),
              patch.object(m, "chat", side_effect=[reply, KeyboardInterrupt, reply, reply]) as chat,
              contextlib.redirect_stdout(io.StringIO()) as stream):
            with patch("sys.argv", ["test"]), self.assertRaises(KeyboardInterrupt):
                m.main()
            path = next(Path(folder).glob("rag-results/*.jsonl"))
            with patch("sys.argv", ["test", "--resume", str(path)]):
                m.main()
            self.assertNotIn("passed=", stream.getvalue())
            with patch("sys.argv", ["test", "--review", str(path), "--reject", "2"]):
                m.main()
            self.assertEqual(installed.call_count, 2)
            self.assertEqual(chat.call_count, 4)
            self.assertIn("substance=2 passed=2", stream.getvalue())

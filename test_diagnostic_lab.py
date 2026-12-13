"""Mock Ollama for the follow-up experiment."""
import json
import unittest
from unittest.mock import patch
import diagnostic_lab as lab


def response(metric=None):
    msg = dict(role="assistant", content="Finished")
    if metric:
        msg["tool_calls"] = [{"id": "second", "function": {
            "name": "read_health", "arguments": {"metric": metric}}}]
    return dict(done=True, message=msg)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.api = self.enterContext(patch("diagnostic_lab.api"))
        self.enterContext(patch("builtins.print"))

    def test_same_history_only_tools_change(self):
        self.api.return_value = response()
        for arm in lab.ARMS:
            self.assertEqual(lab.trial("low", arm), "stopped")
        a, b = [dict(call.args[1]) for call in self.api.call_args_list]
        self.assertNotEqual(a.pop("tools"), b.pop("tools"))
        self.assertEqual(a, b)
        self.assertEqual(lab.offer("models"), lab.TOOL)

    def test_fixture_totals_and_budget(self):
        for case, (used, available, _) in lab.CASES.items():
            self.api.side_effect = [response("memory_consumers"), response()]
            self.assertEqual(lab.trial(case, "memory_consumers"), "memory_consumers")
            body = self.api.call_args.args[1]
            self.assertNotIn("tools", body)
            msg = body["messages"][-1]
            self.assertEqual(msg["tool_call_id"], "second")
            rows = json.loads(msg["content"])["processes"]
            self.assertAlmostEqual(sum(row["memory_gib"] for row in rows), float(used))
            self.assertAlmostEqual(float(used) + float(available), 30.6)

    def test_reject_wrong_metric(self):
        for metric in ("memory", "models", "disk"):
            self.api.return_value = response(metric)
            with self.assertRaises(ValueError):
                lab.trial("low", "memory_consumers")

    def test_reject_third_read(self):
        self.api.return_value = response("models")
        with self.assertRaises(ValueError):
            lab.trial("ample", "models")
        self.assertEqual(self.api.call_count, 2)

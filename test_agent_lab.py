"""Offline controls for the bounded investigation."""
import json
import unittest
from unittest.mock import Mock, patch

import agent_lab as lab


def reply(metric=None):
    message = {"role": "assistant", "content": "Finished."}
    if metric:
        message["tool_calls"] = [{"id": metric, "function": {
            "name": "read_health", "arguments": {"metric": metric}}}]
    return {"done": True, "message": message}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.api = self.enterContext(patch("agent_lab.api"))
        self.confirm = self.enterContext(patch("builtins.input", return_value="y"))
        self.enterContext(patch("builtins.print"))
        self.ram = Mock(return_value="5.5 of 30.6 GiB in use")
        self.models = Mock(return_value="online")
        self.enterContext(patch.dict(lab.READERS, memory=self.ram, models=self.models))

    def test_synthetic_history(self):
        self.api.side_effect = [reply("memory"), reply("models"), reply()]
        lab.run()
        self.ram.assert_not_called()
        self.models.assert_not_called()
        self.confirm.assert_not_called()
        body = self.api.call_args.args[1]
        self.assertNotIn("tools", body)
        history = body["messages"]
        self.assertEqual([m["role"] for m in history[2:]], ["assistant", "tool"] * 2)
        self.assertEqual(json.loads(history[3]["content"])["estimated_available_gib"], "1.0")

    def test_ordinary_answer_stops(self):
        self.api.side_effect = [reply("memory"), reply()]
        lab.run(True)
        self.assertEqual(self.api.call_count, 2)
        self.ram.assert_called_once_with()
        self.models.assert_not_called()

    def test_separate_approval(self):
        self.api.side_effect = [reply("memory"), reply("models")]
        self.confirm.side_effect = ["y", ""]
        lab.run(True)
        self.ram.assert_called_once_with()
        self.models.assert_not_called()

    def test_repeated_call(self):
        self.api.return_value = reply("memory")
        with self.assertRaises(ValueError):
            lab.run(True)
        self.ram.assert_called_once_with()
        self.confirm.assert_called_once()

    def test_unapproved(self):
        self.api.return_value = reply("storage")
        with self.assertRaises(ValueError):
            lab.run(True)
        self.confirm.assert_not_called()

    def test_no_evidence(self):
        self.api.return_value = reply()
        with self.assertRaises(ValueError):
            lab.run()

    def test_no_call_after_both(self):
        self.api.side_effect = [reply("memory"), reply("models"), reply("memory")]
        with self.assertRaises(ValueError):
            lab.run(True)
        self.assertEqual(self.confirm.call_count, 2)
        self.ram.assert_called_once_with()
        self.models.assert_called_once_with()

    def test_investigate_changes_only_goal(self):
        self.api.side_effect = [reply("memory"), reply(), reply("memory"), reply()]
        lab.run()
        lab.run(investigate=True)
        for i in (0, 1):
            original = self.api.call_args_list[i].args[1]
            revised = self.api.call_args_list[i + 2].args[1]
            self.assertEqual(original["messages"][1]["content"], lab.GOAL)
            messages = list(original["messages"])
            messages[1] = {"role": "user", "content": lab.INVESTIGATE}
            self.assertEqual(revised, dict(original, messages=messages))
        self.ram.assert_not_called()
        self.models.assert_not_called()

    def test_investigation_cannot_bypass_approval(self):
        self.api.side_effect = [reply("memory"), reply("models")]
        self.confirm.side_effect = ["y", "n"]
        lab.run(live=True, investigate=True)
        self.assertEqual(self.confirm.call_count, 2)
        self.models.assert_not_called()

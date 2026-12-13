"""Offline tests for the synthetic conditional lab."""
import json
import unittest
from unittest.mock import patch

import conditional_lab as lab


def answer(name):
    if name == "STOP":
        return {"role": "assistant", "content": "STOP"}
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "example", "function": {"name": name, "arguments": {}}}]}


class ConditionalTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual([lab.expected(x) for x in ("8.1", "8.0", "7.9")],
                         ["STOP", "STOP", lab.LIST])

    def test_strict_stop(self):
        self.assertEqual(lab.decision(answer("STOP")), "STOP")
        self.assertEqual(lab.decision({"role": "assistant", "content": "OK"}), "other text")

    def test_invalid_calls(self):
        self.assertEqual(lab.decision(answer("other")), "invalid")
        bad = answer(lab.LIST)
        bad["tool_calls"][0]["function"]["arguments"] = {"extra": 1}
        self.assertEqual(lab.decision(bad), "invalid")

    @patch("builtins.print")
    @patch("conditional_lab.infer")
    def test_premature_pair(self, infer, output):
        both = answer(lab.MEMORY)
        both["tool_calls"].extend(answer(lab.LIST)["tool_calls"])
        infer.return_value = both
        with self.assertRaises(ValueError):
            lab.run()
        infer.assert_called_once()

    @patch("builtins.print")
    @patch("conditional_lab.api")
    def test_independent_branches(self, api, output):
        api.side_effect = [{"done": True, "message": answer(name)}
                           for name in [lab.MEMORY] + ["STOP"]*4 + [lab.LIST]*3]
        lab.run()
        self.assertEqual(api.call_count, 8)
        for value, call in zip(lab.CASES, api.call_args_list[1:]):
            url, body = call.args
            self.assertEqual(url, "/api/chat")
            self.assertEqual(body["tools"], lab.TOOLS)
            messages = body["messages"]
            self.assertEqual(messages[:-1], lab.START + [answer(lab.MEMORY)])
            self.assertEqual(messages[-1]["tool_call_id"], "example")
            self.assertEqual(json.loads(messages[-1]["content"]), {"available_gib": float(value)})
        output.assert_called_with("Strict decisions: 7/7. No tools executed.")

    def test_explained_stop(self):
        reply = {"role": "assistant", "content": "Exactly 8 GiB.\n\nSTOP"}
        self.assertEqual(lab.decision(reply), "other text")
        self.assertEqual(lab.route(reply), "no call")
        self.assertEqual(lab.route(answer(lab.LIST)), lab.LIST)

    def test_missing_or_invalid_is_not_no_call(self):
        for reply in (None, {}, {"role": "assistant", "content": "  "},
                      {"role": "assistant", "content": "STOP", "tool_calls": None},
                      answer("unknown")):
            self.assertEqual(lab.route(reply), "invalid")

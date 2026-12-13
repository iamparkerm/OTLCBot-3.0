"""Mock both readers and both local inference requests."""
import json
import unittest
from unittest.mock import Mock, patch

import dual_read as lab


def response(*metrics):
    calls = [{"id": str(i), "function": {"name": "read_health", "arguments": {"metric": m}}}
             for i, m in enumerate(metrics)]
    return {"done": True, "message": {"role": "assistant", "tool_calls": calls,
                                      "content": "" if calls else "Done"}}


class DualTests(unittest.TestCase):
    def setUp(self):
        self.up = Mock(return_value="1d 0h 0m")
        self.ram = Mock(return_value="5.0 of 20.0 GiB in use")
        self.enterContext(patch.dict(lab.READERS, uptime=self.up, memory=self.ram))
        self.enterContext(patch("builtins.print"))
        self.confirm = self.enterContext(patch("builtins.input", return_value="y"))
        self.ask = self.enterContext(patch.object(lab, "ask"))

    def test_order_and_ids(self):
        self.ask.side_effect = [response("uptime", "memory"), response()]
        lab.run(compare=True)
        self.up.assert_called_once_with()
        self.ram.assert_called_once_with()
        first, last = self.ask.call_args_list
        self.assertTrue(first.kwargs["tools"])
        self.assertFalse(last.kwargs["tools"])
        messages = last.args[1]
        self.assertEqual([m["role"] for m in messages], ["system","user","assistant","tool","tool"])
        self.assertEqual([m["tool_call_id"] for m in messages[-2:]], ["0","1"])
        self.assertEqual([json.loads(m["content"])["metric"] for m in messages[-2:]], ["uptime","memory"])

    def test_validate_all_before_any_read(self):
        for metrics in [("memory",), ("memory","storage"), ("uptime","uptime")]:
            self.ask.return_value = response(*metrics)
            with self.assertRaises(ValueError):
                lab.run(compare=True)
        self.confirm.assert_not_called()
        self.up.assert_not_called()
        self.ram.assert_not_called()

    def test_decline(self):
        self.ask.return_value = response("memory","uptime")
        self.confirm.return_value = ""
        lab.run(compare=True)
        self.ask.assert_called_once()
        self.up.assert_not_called()
        self.ram.assert_not_called()

    def test_no_loop(self):
        self.ask.return_value = response("memory","uptime")
        with self.assertRaises(ValueError):
            lab.run(compare=True)
        self.assertEqual(self.ask.call_count, 2)
        self.up.assert_called_once()
        self.ram.assert_called_once()

    def test_regression(self):
        result = lab.report({"uptime": "0d 16h 43m", "memory": "5.3 of 30.6 GiB in use"})
        self.assertEqual(result, "Uptime: 0d 16h 43m. RAM available: approximately 82.7% (25.3 of 30.6 GiB).")

    def test_invalid_readings(self):
        for value in ("unavailable", "5 of 4 GiB in use", "0 of 0 GiB in use"):
            with self.assertRaises(ValueError):
                lab.report({"memory": value, "uptime": "1d"})

    def test_default_no_second_inference(self):
        self.ask.return_value = response("memory", "uptime")
        lab.run()
        self.ask.assert_called_once()
        self.up.assert_called_once()
        self.ram.assert_called_once()

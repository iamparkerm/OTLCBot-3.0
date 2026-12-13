"""Offline checks: no live inference or hardware reads."""
import unittest
from unittest.mock import Mock, patch

import tool_lab as lab


def request(args, name="read_health"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": name, "arguments": args}}]}


class ToolLabTests(unittest.TestCase):
    def test_reject(self):
        valid = request({"metric": "memory"})
        for bad in [request({}, "snapshot"), request({"metric": "memory"}, "other"),
                    request({}), request({"metric": "storage"}),
                    request({"metric": "memory", "path": "/"}),
                    request({"metric": []}), request('{"metric":"uptime"}'),
                    {"tool_calls": valid["tool_calls"] * 2}, {"tool_calls": None}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lab.requested_metric(bad)

    @patch("builtins.print")
    def test_no_execution(self, output):
        reader = Mock()
        with patch.dict(lab.READERS, memory=reader), patch("builtins.input", return_value="n") as ask:
            for reply, inspect in [({"content": "84"}, False),
                                   (request({"metric": "memory"}), True),
                                   (request({"metric": "memory"}), False)]:
                with patch.object(lab, "chat", return_value=reply) as chat:
                    lab.lesson("synthetic", inspect)
                    chat.assert_called_once()
            reader.assert_not_called()
            ask.assert_called_once()

    @patch("builtins.print")
    @patch("builtins.input", return_value="y")
    def test_round_trip(self, approve, output):
        first = request({"metric": "uptime"})
        reader = Mock(return_value="1d 2h 3m")
        with patch.dict(lab.READERS, uptime=reader), patch.object(
                lab, "chat", side_effect=[first, {"content": "One day and change."}]) as chat:
            lab.lesson("How long up?", False)
            reader.assert_called_once_with()
            self.assertEqual(chat.call_count, 2)
            messages = chat.call_args.args[0]
            self.assertEqual(messages[-2], first)
            self.assertEqual(messages[-1]["role"], "tool")
            self.assertIn("1d 2h 3m", messages[-1]["content"])
            self.assertFalse(chat.call_args.kwargs["offer_tool"])

    @patch("builtins.print")
    @patch("builtins.input", return_value="y")
    def test_no_loop(self, approve, output):
        reader = Mock(return_value="1d 2h 3m")
        with patch.dict(lab.READERS, uptime=reader), patch.object(
                lab, "chat", return_value=request({"metric": "uptime"})):
            with self.assertRaises(ValueError):
                lab.lesson("How long up?", False)
            reader.assert_called_once_with()

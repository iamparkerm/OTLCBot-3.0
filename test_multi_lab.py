"""Offline checks for the inspection-only tool comparison."""
import unittest
from unittest.mock import patch

import multi_lab as lab


def message(*pairs):
    return {"role": "assistant", "tool_calls": [
        {"function": {"name": name, "arguments": args}} for name, args in pairs]}


class MultiTests(unittest.TestCase):
    def test_equivalent_pairs(self):
        a = message(("read_health", {"metric": "uptime"}), ("read_health", {"metric": "memory"}))
        b = message(("get_memory_usage", {}), ("get_server_uptime", {}))
        self.assertEqual(lab.normalize(a, "parameter"), ("memory", "uptime"))
        self.assertEqual(lab.normalize(b, "separate"), ("memory", "uptime"))

    def test_duplicate_and_extra_calls(self):
        for n in (2, 3):
            with self.assertRaises(ValueError):
                lab.normalize(message(*[("get_memory_usage", {})] * n), "separate")

    def test_reject_unapproved_requests(self):
        for pair in [("get_memory_usage", {"extra": True}), ("get_storage", {}),
                     ("read_health", {"metric": "memory"}), ("get_server_uptime", None)]:
            with self.assertRaises(ValueError):
                lab.normalize(message(pair), "separate")
        with self.assertRaises(ValueError):
            lab.normalize(message(("read_health", {"metric": "storage"})), "parameter")

    def test_partial_and_direct(self):
        self.assertEqual(lab.normalize(message(("get_memory_usage", {})), "separate"), ("memory",))
        self.assertEqual(lab.normalize({"role": "assistant", "content": "84"}, "parameter"), ())

    @patch("multi_lab.api")
    def test_paired_requests(self, api):
        api.return_value = {"done": True, "message": {"role": "assistant", "content": "84"}}
        for design in lab.DESIGNS:
            lab.predict("12 times 7?", design)
        a, b = [dict(call.args[1]) for call in api.call_args_list]
        self.assertNotEqual(a.pop("tools"), b.pop("tools"))
        self.assertEqual(a, b)

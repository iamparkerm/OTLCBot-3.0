"""Verify the comparison without contacting Ollama."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import precision_lab as lab


class FormatTests(unittest.TestCase):
    @patch.object(lab, "api")
    def test_only_format_changes(self, api):
        api.return_value = {"done": True, "message": {"content": "{}"}}
        with redirect_stdout(StringIO()):
            lab.compare_formats()
        n = len(lab.READINGS)
        self.assertEqual(api.call_count, 2*n)
        for i in range(n):
            url, plain = api.call_args_list[i].args
            other_url, constrained = api.call_args_list[i+n].args
            self.assertEqual(url, other_url)
            self.assertNotIn("format", plain)
            self.assertEqual(constrained, dict(plain, format=lab.ANSWER_SCHEMA))

    @patch.object(lab, "READINGS", [("5.1", "30.6")])
    @patch.object(lab, "ask")
    def test_format_and_math_are_independent(self, ask):
        ask.side_effect = [
            {"done": True, "message": {"content": '```json\n{"pct":16.7,"remaining":25.5}\n```'}},
            {"done": True, "message": {"content": '{"pct":16.7,"remaining":25.4}'}},
        ]
        with redirect_stdout(StringIO()) as output:
            lab.compare_formats()
        self.assertIn("prompt: strict 0/1, arithmetic 1/1, both 0/1", output.getvalue())
        self.assertIn("schema: strict 1/1, arithmetic 0/1, both 0/1", output.getvalue())

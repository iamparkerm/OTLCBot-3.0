"""Offline scoring checks. No Ollama required."""
import unittest

from precision_lab import score_response


class PrecisionTests(unittest.TestCase):
    def test_same_numbers_different_format(self):
        raw = '{"pct": 16.7, "remaining": 25.5}'
        self.assertEqual(score_response(raw, "5.1", "30.6"), ("strict", "correct"))
        fenced = "```json\n" + raw + "\n```"
        self.assertEqual(score_response(fenced, "5.1", "30.6"), ("fenced", "correct"))

    def test_wrong_numbers_still_parse(self):
        raw = '{"pct": 16.7, "remaining": 25.4}'
        self.assertEqual(score_response(raw, "5.1", "30.6"), ("strict", "wrong"))

    def test_invalid_is_unscored(self):
        for raw in ('{"pct": 16.7}', '```json\nbroken\n```', 'Answer: {"pct":16.7,"remaining":25.5}'):
            self.assertEqual(score_response(raw, "5.1", "30.6"), ("invalid", "unscored"))

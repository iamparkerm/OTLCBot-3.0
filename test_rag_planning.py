"""Offline controls for the planning comparison."""
import unittest
from unittest.mock import patch
import rag_planning as plan
from test_rag_agent import SEARCH, RAM, MODELS, FINAL, batch, call


class PlanningTests(unittest.TestCase):
    def test_schedule(self):
        rows = list(plan.schedule())
        self.assertEqual(len(rows), 9)
        self.assertEqual(set(rows), {(c, a) for c in "ABC" for a in plan.GOALS})
        for i in range(3):
            self.assertEqual({a for _, a in rows[i::3]}, set(plan.GOALS))

    def test_only_descriptions_change(self):
        for old, new in zip(plan.agent.TOOLS, plan.TOOLS, strict=True):
            fn = old["function"]
            desc = plan.DESCRIPTIONS.get(fn["name"], fn["description"])
            self.assertEqual(new, dict(old, function=dict(fn, description=desc)))
        self.assertNotEqual(plan.agent.TOOLS, plan.TOOLS)
        self.assertTrue(plan.GOALS["checklist"].startswith(plan.agent.GOAL))
        self.assertTrue(plan.GOALS["explicit"].startswith(plan.GOALS["checklist"]))

    @patch("rag_agent.chat")
    def test_answer_independent_of_evidence(self, chat):
        chat.side_effect = [batch(SEARCH, RAM, MODELS), FINAL, FINAL]
        def find(query):
            return [(1, "experiments.md / Model selection", "example")]
        first = plan.trial("test", False, "B", "explicit", find)
        second = plan.trial("test", False, "A", "original", find)
        self.assertEqual(first["evidence"], "111")
        self.assertEqual(second["evidence"], "000")
        self.assertTrue(second["answered"])
        self.assertEqual(len(chat.call_args.args[2]), 2)
        self.assertEqual(chat.call_args.kwargs["tools"], plan.TOOLS)

    @patch("rag_agent.chat")
    def test_rejection_keeps_partial_evidence(self, chat):
        chat.side_effect = [batch(RAM), batch(MODELS, call("unknown"))]
        row = plan.trial("test", False, "C", "checklist")
        self.assertEqual(row["evidence"], "010")
        self.assertFalse(row["answered"])
        self.assertNotIn("unknown", str(row["events"]))

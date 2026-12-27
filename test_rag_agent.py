"""Offline simulated-agent tests."""
import contextlib
import io
import json
import unittest
from unittest.mock import Mock, patch

import rag_agent as agent


def call(name, **args):
    return dict(id=name, function=dict(name=name, arguments=args))


def batch(*calls):
    return dict(role="assistant", content="", tool_calls=list(calls))


SEARCH = call("search_knowledge", query="model selection")
RAM = call("read_health", metric="memory")
MODELS = call("read_models")
FINAL = dict(role="assistant", content="Insufficient evidence.")


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.find = Mock(return_value=[(.5, "experiments.md / Model selection", "Example")])
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_reference(self):
        self.assertEqual(agent.reference("A"), (True, 16, 13, 3))
        self.assertEqual(agent.reference("B"), (False, 14, 13, 1))
        self.assertEqual(agent.reference("C"), (True, 14, 3, 11))

    def test_multi_turn_and_batch(self):
        send = Mock(side_effect=[batch(SEARCH), batch(RAM, MODELS), FINAL])
        _, seen, sources = agent.investigate("B", send, self.find)
        self.assertEqual(len(seen), 3)
        self.assertIn("experiments.md / Model selection", sources)
        history, offered = send.call_args.args
        self.assertTrue(offered)
        self.assertEqual(history[-1]["tool_call_id"], "read_models")
        self.assertEqual(json.loads(history[-2]["content"])["available_GiB"], 14)
        self.assertNotIn("Python reference", str(history))

    def test_early_stop_and_no_history(self):
        send = Mock(side_effect=[FINAL, FINAL])
        for case in ("A", "C"):
            self.assertEqual(agent.investigate(case, send, self.find)[1], set())
            self.assertEqual(len(send.call_args.args[0]), 2)
        self.find.assert_not_called()

    def test_invalid_batch_no_lookup(self):
        for bad in (call("shell"), call("read_models", extra=1), call("read_health", metric="disk"),
                    call("search_knowledge", query=" "), SEARCH):
            with self.assertRaises(ValueError):
                agent.investigate("A", Mock(return_value=batch(SEARCH, bad)), self.find)
        self.find.assert_not_called()

    def test_no_repeat(self):
        with self.assertRaises(ValueError):
            agent.investigate("A", Mock(return_value=batch(SEARCH)), self.find)
        self.find.assert_called_once()

    def test_budget(self):
        send = Mock(side_effect=[batch(SEARCH, RAM, MODELS, call("read_health", metric="uptime")),
                                 batch(call("search_knowledge", query="extra"))])
        with self.assertRaises(ValueError):
            agent.investigate("C", send, self.find)
        self.assertFalse(send.call_args.args[1])
        self.find.assert_called_once()

    @patch("rag_tool.HTTPConnection")
    def test_tool_list(self, conn):
        client = conn.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(dict(done=True, done_reason="stop", message=FINAL))
        agent.chat("test", "low", [], True, tools=agent.TOOLS)
        self.assertEqual(json.loads(client.request.call_args.args[2])["tools"], agent.TOOLS)


if __name__ == "__main__":
    unittest.main()

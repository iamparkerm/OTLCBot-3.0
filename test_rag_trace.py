"""Offline Experiment 21 checks. No model, index, or network required."""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import rag_agent as agent


def call(name, args):
    return dict(function=dict(name=name, arguments=args))


def response(*calls, **fields):
    message = dict(role="assistant", tool_calls=calls, thinking="private",
                   content="private\nTRACE private")
    return dict(dict(done=True, done_reason="stop", message=message), **fields)


class TraceTests(unittest.TestCase):
    def run_cli(self, replies, *flags, status=0):
        benchmark = Mock()
        benchmark.parse_model.return_value = ("local", "low")
        benchmark.installed.return_value = ["local"]
        output = io.StringIO()
        with patch.dict(sys.modules, rag_benchmark=benchmark), \
                patch.object(sys, "argv", ["rag_agent.py", *flags]), \
                patch("rag_tool.HTTPConnection") as connection, \
                patch.object(agent, "reading", wraps=agent.reading) as reading, \
                redirect_stdout(output):
            client = connection.return_value
            reply = client.getresponse.return_value
            reply.status = 200
            reply.read.side_effect = [json.dumps(r) for r in replies]
            self.assertEqual(agent.main(), status)
        self.bodies = [json.loads(c.args[2]) for c in client.request.call_args_list]
        self.reading = reading
        if "--trace" not in flags:
            return output.getvalue()
        lines = [line[6:] for line in output.getvalue().splitlines() if line.startswith("TRACE ")]
        self.assertNotIn("private", str(lines))
        events = [json.loads(line) for line in lines]
        self.summary = events.pop()
        self.assertEqual(self.summary["event"], "summary")
        self.assertEqual(self.summary["status"], "stopped" if status else "success")
        return events

    def test_defaults(self):
        # A normal final answer (no injected TRACE prefix) produces no diagnostics.
        reply = response()
        reply["message"]["content"] = "OK"
        self.assertNotIn("TRACE ", self.run_cli([reply]))
        self.assertEqual(self.bodies[0]["messages"][1]["content"], agent.GOAL)

    def test_complete_turns(self):
        replies = [
            response(call("read_health", {"metric": "memory"}), prompt_eval_count=42, eval_count=9),
            response()]
        flags = ["--goal", "checklist", "--case", "C"]
        self.run_cli(replies, *flags)
        baseline = self.bodies
        events = self.run_cli(replies, "--trace", *flags)
        self.assertEqual(self.bodies[0]["messages"][1]["content"], agent.CHECKLIST)
        self.assertEqual(self.bodies, baseline)
        self.assertEqual([(e["turn"], e["event"]) for e in events],
                         [(1, "response"), (1, "proposed"), (1, "executed"), (2, "response")])
        self.assertEqual(events[0], dict(case="C", turn=1, event="response", done=True,
                                         done_reason="stop", prompt_eval_count=42, eval_count=9))
        self.assertIsNone(events[-1]["eval_count"])
        self.assertNotIn("memory", str(events))
        self.assertTrue(self.summary["memory"])
        self.assertFalse(self.summary["residency"])

    def test_partial_evidence(self):
        self.run_cli([response(call("read_health", {"metric": "uptime"}), call("read_models", {})),
                      response(call("private", {}))], "--trace", status=1)
        self.assertFalse(self.summary["model_selection"])
        self.assertFalse(self.summary["memory"])
        self.assertTrue(self.summary["residency"])

    def test_mixed_batch(self):
        events = self.run_cli([response(
            call("private", {"private": "private"}),
            call("read_health", {"metric": "private"}),
            call("search_knowledge", {"query": "private"}),
            call("read_models", "private"))], "--trace", status=1)
        self.reading.assert_not_called()
        self.assertEqual([e["error"] for e in events[1:-1]],
                         ["Unknown tool", "Invalid arguments", None, "Expected arguments object"])
        self.assertEqual([e["keys"] for e in events[1:-1]],
                         [["redacted"], ["metric"], ["query"], None])
        self.assertEqual(events[-1]["event"], "rejected")

    def test_incomplete(self):
        events = self.run_cli([response(call("read_models", {}), done=False,
                                        done_reason="length", eval_count=512)], "--trace", status=1)
        self.assertEqual([e["event"] for e in events], ["response", "proposed", "rejected"])
        self.assertFalse(events[0]["done"])
        self.assertEqual(events[0]["done_reason"], "length")
        self.assertEqual(events[0]["eval_count"], 512)
        self.reading.assert_not_called()

    def test_untrusted_metadata(self):
        events = self.run_cli([response(done_reason="private", prompt_eval_count="private")],
                              "--trace", status=1)
        self.assertEqual(events[0]["done_reason"], "other")
        self.assertIsNone(events[0]["prompt_eval_count"])

    def test_duplicate_and_over_budget(self):
        for size in (2, 5):
            events = self.run_cli([response(*([call("read_models", {})] * size))],
                                  "--trace", status=1)
            self.assertEqual(sum(e["event"] == "proposed" for e in events), size)
            self.assertEqual(events[-1]["event"], "rejected")
            self.reading.assert_not_called()


if __name__ == "__main__":
    unittest.main()

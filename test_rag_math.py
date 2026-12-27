import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import rag_math as m


def final(text):
    return dict(role="assistant", content=text)


def call(x, y):
    return dict(role="assistant", tool_calls=[dict(id="t", function=dict(
        name="subtract", arguments=dict(x=x, y=y)))])


class Tests(unittest.TestCase):
    def test_cases(self):
        self.assertEqual([m.reference(k)[2:] for k in m.CASES],
                         [(3, True), (1, False), (11, True), (2, True), (1, False), (-1, False)])
        self.assertEqual(len(set(m.schedule())), 24)

    def test_wrong_operands(self):
        row = dict(case="A", arm="unaided", answer='{"x":16,"y":16,"remaining":0,"fits":false}')
        m.grade(row)
        self.assertTrue(row["arithmetic"])
        self.assertFalse(row["operands"])
        self.assertFalse(row["correct"])

    def test_disagreement(self):
        row = dict(case="B", arm="first", answer='{"x":14,"y":13,"remaining":1,"fits":true}')
        m.grade(row)
        self.assertTrue(row["remaining_ok"])
        self.assertFalse(row["consistent"])
        self.assertTrue(row["calculation_first"])

    def test_selection(self):
        for tag, ok in [(m.Q, False), (m.G, True)]:
            row = dict(case="D", arm="python", answer=json.dumps(dict(unloaded=tag)))
            m.grade(row)
            self.assertEqual(row["correct"], ok)
            self.assertEqual(row["selected_correct"], ok)

    def test_format(self):
        for raw in ['{"x":true,"y":3,"remaining":1,"fits":false}', '{"x":1,"x":2}', 'yes']:
            with self.assertRaises(ValueError):
                m.grade(dict(case="A", arm="first", answer=raw))
        self.assertTrue(m.parse("```json\n{}\n```")[1])

    @patch("rag_math.chat")
    def test_optional(self, chat):
        answer = final('{"x":12,"y":13,"remaining":-1,"fits":false}')
        chat.side_effect = [call(12, 13), answer, answer]
        row = m.trial("test", False, "F", "optional")
        self.assertTrue(row["tool_ok"] and row["correct"])
        self.assertFalse(chat.call_args.args[3])
        self.assertEqual(chat.call_args.args[2][-1]["tool_call_id"], "t")
        self.assertNotIn("tool_args", m.trial("test", False, "F", "optional"))

    @patch("rag_math.chat")
    def test_invalid(self, chat):
        chat.side_effect = [call(True, 3), call(10, 3), call(10, 3), call(10, 3)]
        for arm in ("optional", "optional", "first"):
            self.assertEqual(m.trial("test", False, "B", arm)["error"], "tool")

    @patch("rag_math.installed", return_value={m.Q:"q",m.G:"g"})
    @patch("rag_math.chat", return_value=final("{}"))
    def test_batch(self, chat, tags):
        with tempfile.TemporaryDirectory() as d, patch.object(m, "__file__", str(Path(d)/"run.py")), \
                patch("sys.argv", ["rag_math.py"]), redirect_stdout(io.StringIO()):
            m.main()
            path, = (Path(d)/"rag-results").glob("math-*.jsonl")
            rows = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual(len(rows), 48)
        for case in m.CASES:
            self.assertEqual(len({json.dumps(r["evidence"]) for r in rows if r["case"]==case}), 1)
        self.assertTrue(all(r["error"]=="format" for r in rows))

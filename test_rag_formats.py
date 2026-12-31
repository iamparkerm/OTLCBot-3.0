"""Experiment 26 offline checks. No local inference or file library required."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rag_formats as f


def answer(text):
    return dict(role="assistant", content=text)


class Formats(unittest.TestCase):
    def setUp(self):
        self.data = f.h.load_fixture()
        self.case = self.data["cases"][0]

    def test_history(self):
        case = dict(self.data["cases"][-1], id=888, kind="private-kind",
                    key="secret-key", targets=["secret-target"])
        turns, titles = f.snapshot(case, self.data, lambda q: {"Test": "Passage"})
        self.assertEqual(titles, ["Test"])
        self.assertEqual(len(turns), 7)
        for marker in ("secret-key", "secret-target", "private-kind", "888"):
            self.assertNotIn(marker, str(turns))
        self.assertEqual(json.loads(turns[4]["content"])["available_GiB"], 7)
        self.assertIn("models", json.loads(turns[6]["content"]))

    @patch("rag_tool.HTTPConnection")
    def test_only_intended_differences(self, connection):
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(dict(done=True,done_reason="stop",message=answer("OK")))
        case = self.data["cases"][4]
        turns, titles = f.snapshot(case, self.data, lambda q: {"Test": "Passage"})
        for arm in f.ARMS:
            f.trial("local", False, case, arm, turns, titles)
        a,b,c,d = [json.loads(r.args[2]) for r in client.request.call_args_list]
        self.assertEqual(a.pop("tools"), b.pop("tools"))
        self.assertEqual(a,c)
        self.assertEqual(d.pop("format"), f.schema(False))
        self.assertEqual(c,d)
        self.assertNotIn("JSON", b["messages"][0]["content"])
        self.assertEqual(a["messages"][1:], b["messages"][1:])
        self.assertFalse(a["think"])

    def test_grading(self):
        for text, expected in [('{"answer":"Hi","citations":[]}', "json"),
                               ('```json\n{"answer":"Hi","citations":[]}\n```',"fenced"),
                               ('{"answer":"Hi","citations":false}',"wrong_fields"),
                               ('{"answer":1,"answer":2}',"non_json"),("plain text","non_json")]:
            row = dict(arm="A", titles=[])
            f.assess(row,self.case,answer(text))
            self.assertEqual(row["outcome"], expected)
            self.assertIn("review",row)
            self.assertEqual(row.get("strict",False), expected=="json")

    def test_format_and_value_separate(self):
        row = dict(arm="D", titles=["Field kit"])
        obj = dict(answer="No", citations=["Field kit"], fits=False, remaining=1)
        f.assess(row, self.data["cases"][16], answer(json.dumps(obj)))
        self.assertTrue(row["strict"] and row["cited"])
        self.assertFalse(row["ram_ok"])
        obj["remaining"] = True
        row = dict(arm="D", titles=[])
        f.assess(row, self.data["cases"][16], answer(json.dumps(obj)))
        self.assertEqual(row["outcome"],"wrong_fields")

    @patch("rag_formats.chat")
    def test_no_followup(self, send):
        send.return_value = dict(role="assistant",tool_calls=[{"function":{}}])
        row = f.trial("local",False,self.case,"A",[],[])
        self.assertEqual(send.call_count,1)
        self.assertEqual(row["outcome"],"extra_call")
        self.assertNotIn("review",row)

    @patch("rag_formats.h.installed", return_value={"qwen3.5:4b":"q","all-minilm:latest":"e"})
    @patch("rag_formats.h.index", return_value=lambda query: {"Test":"sample"})
    @patch("rag_formats.chat", return_value=answer("plain prose"))
    def test_replay(self, chat, index, installed):
        def cli(*args):
            out = io.StringIO()
            with patch("sys.argv",["runner", *args]), redirect_stdout(out):
                f.main()
            return out.getvalue()
        with TemporaryDirectory() as d, patch.object(f, "ROOT", Path(d)):
            cli()
            path, = (Path(d)/"rag-results").glob("formats-*.jsonl")
            raw = path.read_text()
            self.assertEqual(len(raw.splitlines()),80)
            self.assertEqual(chat.call_count,80)
            path.write_text("".join(raw.splitlines(keepends=True)[:79]))
            cli("--resume",str(path))
            self.assertEqual(chat.call_count,81)
            installed.reset_mock()
            index.reset_mock()
            before = path.read_bytes()
            out = cli("--review",str(path))
            self.assertEqual(out.count("plain prose"),20)
            self.assertEqual(cli("--review",str(path),"--reject","1").count("substance 19"),4)
            self.assertEqual(path.read_bytes(), before)
            installed.assert_not_called()
            index.assert_not_called()

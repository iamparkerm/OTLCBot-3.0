import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rag_names as n


class NamesTests(unittest.TestCase):
    def setUp(self):
        self.cases = list(n.cases())

    def test_pairs(self):
        self.assertEqual(len(self.cases), 12)
        for c in self.cases:
            a, b, d, e = [n.messages(c, arm) for arm in n.ARMS]
            self.assertEqual(a[0]["content"], n.m.EXTRACT)
            self.assertEqual(a[0], d[0])
            self.assertEqual(b[0], e[0])
            self.assertEqual(a[1], b[1])
            self.assertEqual(d[1], e[1])
            base = json.loads(a[1]["content"])
            self.assertEqual(set(base), {"question", "notes"})
            self.assertEqual(json.loads(d[1]["content"]), dict(base, inventory_names=c["inventory"]))
        for a, b in zip(self.cases[4:8], self.cases[8:]):
            self.assertEqual((a["question"], a["inventory"]), (b["question"], b["inventory"]))
            self.assertTrue(a["models"])
            self.assertFalse(b["models"])

    def test_balance(self):
        for order in (*n.ORDERS, *zip(*n.ORDERS)):
            self.assertCountEqual(order, n.ARMS)

    def test_exact(self):
        case = self.cases[0]
        def check(names, titles):
            return n.score(json.dumps(dict(models=names, citations=titles)), case)
        self.assertTrue(check(["Pine", "Reed"], ["Trail bundle"])["passed"])
        self.assertFalse(check(["Pine", "Reed", "Reed"], ["Trail bundle"])["passed"])
        self.assertFalse(check(["Pine", "Reed"], ["Canoe"])["passed"])
        self.assertTrue(check(["Unknown"], [])["unknown"])
        self.assertFalse(check([], [])["passed"])
        for raw in ("{}", '{"models":"Pine","citations":[]}'):
            with self.assertRaises(ValueError):
                n.score(raw, case)

    def test_abstain(self):
        case = self.cases[-1]
        self.assertTrue(n.score('{"models":[],"citations":[]}', case)["passed"])
        self.assertTrue(n.score('{"models":["Flint"],"citations":[]}', case)["guessed"])
        self.assertFalse(n.score('{"models":[],"citations":["Summit"]}', case)["passed"])

    def test_interruption(self):
        items = self.cases
        def answer(*args, **kwargs):
            self.assertIs(args[3], False)
            self.assertEqual(kwargs["schema"], n.m.NAMES)
            if chat.call_count == 14:
                raise KeyboardInterrupt
            return dict(role="assistant", content='{"models":[],"citations":[]}')
        with (tempfile.TemporaryDirectory() as folder, patch.object(n.m.h, "ROOT", Path(folder)),
              patch.object(n, "cases", return_value=items),
              patch.object(n.m.h, "installed", return_value={"qwen3.5:4b": "test"}) as installed,
              patch.object(n.m, "chat", side_effect=answer) as chat,
              contextlib.redirect_stdout(io.StringIO())):
            with patch("sys.argv", ["test"]), self.assertRaises(KeyboardInterrupt):
                n.main()
            path = next(Path(folder).glob("rag-results/names-*.jsonl"))
            self.assertEqual(len(path.read_text().splitlines()), 13)
            for flag in ("--resume", "--review"):
                with patch("sys.argv", ["test", flag, str(path)]):
                    n.main()
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual(len(set((r["id"], r["arm"]) for r in rows)), 48)
            self.assertEqual(sum(r["passed"] for r in rows), 16)
            self.assertEqual(chat.call_count, 49)
            self.assertEqual(installed.call_count, 2)

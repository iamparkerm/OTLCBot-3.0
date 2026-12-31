import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rag_hybrid as h


class HybridTests(unittest.TestCase):
    def test_keywords(self):
        rows = [("file", "Alpha", "stone rock", []),
                ("file", "Gamma", "stone stone rock", []),
                ("file", "Delta", "wood", [])]
        engine = h.BM25(rows)
        self.assertEqual(engine.rank("Which ALPHA?")[0][2], "stone rock")
        self.assertEqual(engine.rank("stone")[0][2], "stone stone rock")
        self.assertEqual(engine.rank("what about snow"), [])
        self.assertEqual(engine.rank("rock"), h.BM25(rows[::-1]).rank("rock"))
        self.assertEqual(engine.rank("rock"), engine.rank("rock rock"))

    def test_fusion(self):
        raw = [(1, "first", "x"), (.9, "second", "x"), (.8, "third", "y")]
        sem = h.unique(raw)
        self.assertEqual(len(sem), 2)
        mix = h.fuse(sem, [(10, "alternate", "y")])
        self.assertEqual(mix[0][1:], ("third", "y"))
        self.assertAlmostEqual(mix[0][0], 1/61 + 1/62)
        self.assertEqual(h.fuse(sem, [])[0][1], "first")

    def test_no_match(self):
        r = h.assess(dict(id=7, kind="lookup", targets=["X"]), [], {})
        self.assertFalse(r["first"])
        self.assertEqual(r["missing"], ["X"])

    def test_all_arms_and_baseline(self):
        data = h.scale.managed.fixture()
        with (patch.object(h.scale, "identity", return_value="mock"),
              patch.object(h.scale.encoder, "embed", side_effect=lambda ts: [[1., 0.] for _ in ts])):
            runs = h.benchmark(data, "mock")
        self.assertEqual(set(runs), set("ABC"))
        self.assertEqual(len({r["corpus"] for r in runs.values()}), 1)
        for run in runs.values():
            self.assertEqual(len(run["results"]), 20)
            self.assertEqual(run["size"], 2000)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "competition-example.jsonl"
            old = dict(runs["A"], arm="D")
            path.write_text(json.dumps(old) + "\n", encoding="utf-8")
            h.check_baseline(path, runs["A"])
            runs["A"]["results"][0]["titles"].reverse()
            with self.assertRaises(ValueError):
                h.check_baseline(path, runs["A"])

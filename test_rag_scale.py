import contextlib
import io
import unittest
from unittest.mock import patch

import rag_scale as s


class ScaleTests(unittest.TestCase):
    def test_nested(self):
        previous = {}
        data = s.managed.fixture()
        for size in s.SIZES:
            notes, near = s.corpus(data["sections"], size)
            self.assertEqual(len(notes), size)
            self.assertEqual(list(notes.items())[:len(previous)], list(previous.items()))
            self.assertTrue(set(near) <= set(notes) - set(data["sections"]))
            for c in data["cases"]:
                self.assertTrue(set(c["targets"]) <= set(notes))
            previous = notes

    def test_partial_and_decoys(self):
        def score(titles):
            hits = [(1, "file / " + t, "") for t in titles]
            return s.assess(dict(id=13, kind="combine", targets=["A", "B"]), hits, {"X": 13})
        r = score(["X", "A", "C"])
        self.assertEqual(r["found"], 1)
        self.assertEqual(r["missing"], ["B"])
        self.assertTrue(r["decoy_first"])
        self.assertTrue(r["ahead"])
        self.assertTrue(score(["A", "X", "B"])["ahead"])
        self.assertFalse(score(["A", "B", "X"])["ahead"])

    def test_shared_bundle(self):
        case = dict(id=20, kind="agent", targets=["Trail bundle"])
        r = s.assess(case, [(1, "file / Other", "")], {"Other": 17})
        self.assertTrue(r["decoy_first"])

    def test_real_index_with_mock_vectors(self):
        data = s.managed.fixture()
        with (patch.object(s, "identity", return_value="test"),
              patch.object(s.encoder, "embed", side_effect=lambda texts: [[1., 0.] for _ in texts])):
            for size in s.SIZES:
                run = s.benchmark(data, size, "test")
                self.assertEqual(len(run["results"]), 20)
                self.assertTrue(all(len(r["titles"]) == 3 for r in run["results"]))
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    s.summarize(run)
                self.assertIn("all_in_top3 6 / 16", out.getvalue())
                self.assertIn("distinct_targets_found_at_least_once 3 / 17", out.getvalue())
                self.assertIn("target_hits 6 / 20", out.getvalue())

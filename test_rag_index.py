"""Offline tests. Only temporary documents and a synthetic embedder."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock

from rag_index import search, sync


class IndexTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.file = self.folder / "history.md"
        self.file.write_text("# Lab\n## One\napple\n## Two\npear\n", encoding="utf-8")
        self.db = self.folder / "cache.sqlite3"
        self.identity = Mock(return_value=("test", "v1"))
        self.embed = Mock(side_effect=lambda texts: [
            [1., 0.] if "apple" in t else [0., 1.] for t in texts])

    def run_index(self, rebuild=False, extra=None):
        return sync(self.folder, self.db, self.identity, self.embed, extra or {}, rebuild)

    def test_warm_and_rebuilt_search(self):
        rows, stats, model = self.run_index()
        self.assertEqual(stats["embedded"], 2)
        self.embed.reset_mock()
        cached, stats, _ = self.run_index()
        self.embed.assert_not_called()
        self.assertEqual(stats["reused"], 2)
        rebuilt, stats, _ = self.run_index(True)
        self.assertEqual(stats["embedded"], 2)
        results = [search(data, "apple", model, self.identity, self.embed)
                   for data in (rows, cached, rebuilt)]
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])
        self.assertEqual(results[0][0][1], "history.md / One")

    def test_edit_and_delete(self):
        self.run_index()
        self.file.write_text("## One\napple\n## Two\nplum")
        self.assertEqual(self.run_index()[1]["embedded"], 1)
        self.embed.assert_called_with(["Two\nplum"])
        self.file.write_text("## One\napple")
        self.assertEqual(self.run_index()[1]["removed"], 1)
        self.file.unlink()
        rows, stats, _ = self.run_index()
        self.assertEqual((rows, stats["removed"]), ([], 1))

    def test_multiple_files_and_enrichment(self):
        self.run_index()
        (self.folder / "other.md").write_text("## One\napple")
        (self.folder / "ignore.txt").write_text("ignored")
        rows, stats, _ = self.run_index(extra={"One": "prefix "})
        self.assertEqual((stats["files"], stats["sections"]), (2, 3))
        self.embed.assert_called_with(["One\nprefix apple", "One\napple"])
        self.assertEqual(rows[0][2], "apple")

    def test_digest_change(self):
        rows, _, model = self.run_index()
        self.identity.return_value = ("test", "v2")
        with self.assertRaises(ValueError):
            search(rows, "apple", model, self.identity, self.embed)
        self.assertEqual(self.run_index()[1]["embedded"], 2)

    def test_failed_refresh_rolls_back(self):
        self.run_index()
        self.identity.side_effect = ["v2", "v3"]
        with self.assertRaises(ValueError):
            self.run_index()
        self.identity.side_effect = None
        self.assertEqual(self.run_index()[1]["reused"], 2)

    def test_duplicate_heading(self):
        self.file.write_text("## A\nfirst\n## A\nsecond")
        with self.assertRaises(ValueError):
            self.run_index()

    def test_bad_dimensions(self):
        self.embed.side_effect = lambda texts: [[1.], [0., 1.]]
        with self.assertRaises(ValueError):
            self.run_index()


if __name__ == "__main__":
    unittest.main()

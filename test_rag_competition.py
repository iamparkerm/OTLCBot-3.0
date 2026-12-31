import unittest
from unittest.mock import patch

import rag_competition as c


class CompetitionTests(unittest.TestCase):
    def test_fixed_slots(self):
        sections = c.scale.managed.fixture()["sections"]
        a, b, full = list(c.corpora(sections))
        self.assertEqual(full[1:], c.scale.corpus(sections, 2000))
        self.assertEqual([len(x[2]) for x in (a, b, full)], [0, 13, 248])
        self.assertCountEqual(b[2].values(), set(full[2].values()))
        for _, notes, near in (a, b, full):
            self.assertEqual(len(notes), 2000)
            self.assertTrue(sections.items() <= notes.items())
            self.assertTrue(near.keys() <= notes.keys())
        for left, right, count in ((a,b,13), (b,full,235)):
            self.assertEqual(sum(x != y for x, y in zip(left[1].items(), right[1].items())), count)

    def test_refill_and_keep_best(self):
        hits = [(1-i/10, str(i), body) for i, body in enumerate(("A", "A", "B", "B", "A", "C"))]
        self.assertEqual(c.distinct(hits), ([hits[0], hits[2], hits[5]], 6))
        self.assertEqual(c.distinct([hits[0], hits[2], hits[5]])[1], 3)

    def test_original_search_parity(self):
        rows = [("f", str(i), "body", v) for i, v in enumerate(
            ([0., 1.], [1., 0.], [1., 0.], [-1., 0.]))]
        query = [1., 0.]
        expected = c.scale.index.search(rows, "test", "x", lambda: "x", lambda q: [query])
        self.assertEqual(c.rank(rows, query)[:3], expected)

    def test_shared_ranking(self):
        data = c.scale.managed.fixture()
        def embed(texts):
            return [[1., 0.] if "morning market" in t or "\n" not in t else [0., 1.]
                    for t in texts]
        with (patch.object(c.scale, "identity", return_value="test"),
              patch.object(c.scale.encoder, "embed", side_effect=embed),
              patch.object(c, "rank", wraps=c.rank) as ranking):
            a, b, full, unique = c.benchmark(data, "test")
        self.assertEqual(ranking.call_count, 60)
        self.assertEqual(full["corpus"], unique["corpus"])
        self.assertEqual(len(full["results"]), 20)
        for x, y in zip(full["results"], unique["results"]):
            self.assertEqual(x["titles"][0], y["titles"][0])
            self.assertEqual(x["duplicate_slots"], 2)
            self.assertEqual(y["duplicate_slots"], 0)
            self.assertGreater(y["depth"], 3)
        self.assertTrue(c.covered(unique) - c.covered(full))

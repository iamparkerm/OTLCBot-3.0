import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rag_depth as d


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.data = d.m.fixture()

    def test_balance(self):
        jobs = d.schedule(self.data)
        self.assertEqual(len(jobs), 96)
        self.assertEqual([j[1:] for j in jobs[:48]], [j[1:] for j in jobs[48:]])
        for i in range(4):
            self.assertCountEqual([k for _, _, k in jobs[i:48:4]], list(d.DEPTHS)*3)

    def test_ranking_matches_original(self):
        def embed(texts):
            return [[1., 0.] for _ in texts]
        with (patch.object(d.scale, "identity", return_value="fake"),
              patch.object(d.scale.encoder, "embed", side_effect=embed)):
            source = d.hybrid.benchmark(self.data, "fake")["C"]
            ranked = d.rankings(self.data, source)
            self.assertTrue(all(len(v) == 5 for v in ranked.values()))
            source["results"][0]["titles"].reverse()
            with self.assertRaises(ValueError):
                d.rankings(self.data, source)

    def test_both_models_resume_review(self):
        calls = []
        def answer(model, think, messages, offer, **kwargs):
            if chat.call_count == 53:
                raise KeyboardInterrupt
            self.assertFalse(offer)
            calls.append((model, think, messages))
            notes = json.loads(messages[1]["content"])["notes"]
            return dict(role="assistant", content=json.dumps(dict(answer="sample", citations=list(notes))))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(d.m.h, "ROOT", Path(tmp)),
              patch.object(d.m, "fixture", return_value=self.data),
              patch.object(d.m.h, "installed", return_value={"qwen3.5:4b": "q", "gpt-oss:20b":"g"}) as tags,
              patch.object(d, "rankings", return_value={c["id"]: dict.fromkeys(c["targets"] +
                  ["x", "y", "z", "w"], "text") for c in self.data["cases"]}),
              patch.object(d.m, "chat", side_effect=answer) as chat,
              contextlib.redirect_stdout(io.StringIO()) as stream):
            folder = Path(tmp) / "rag-results"
            folder.mkdir()
            (folder/"hybrid-a8in801s.jsonl").write_text('{"arm":"C"}\n')
            with patch("sys.argv", ["test"]), self.assertRaises(KeyboardInterrupt):
                d.main()
            path = next(folder.glob("depth-*.jsonl"))
            with patch("sys.argv", ["test", "--resume", str(path)]):
                d.main()
            self.assertEqual(stream.getvalue().count('"sample"'), 12)
            self.assertNotIn("passed=", stream.getvalue())
            self.assertEqual(len(calls), 96)
            for q, g in zip(calls[:48], calls[48:]):
                self.assertEqual(q[2], g[2])
                self.assertEqual(q[:2], ("qwen3.5:4b", False))
                self.assertEqual(g[:2], ("gpt-oss:20b", "low"))
            with patch("sys.argv", ["test", "--review", str(path), "--reject", "none"]):
                d.main()
            self.assertEqual(tags.call_count, 2)
            self.assertIn("Qwen-selected depth 1", stream.getvalue())
            self.assertIn("GPT passed gained [] lost []", stream.getvalue())

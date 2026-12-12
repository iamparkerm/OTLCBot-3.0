import unittest
from unittest.mock import patch
import weekly_local as w


class Preview(unittest.TestCase):
    def test_window(self):
        db = w.fixture()
        self.addCleanup(db.close)
        for chat, days in [(1, 0), (1, 8), (2, 1)]:
            db.execute("INSERT INTO messages VALUES (?,99,'Wrong',NULL,?,'excluded')",
                       (chat, (w.END-w.timedelta(days=days)).isoformat()))
        stats, rows = w.weekly(db, 1, w.END)
        self.assertIn("6 messages", stats)
        self.assertNotIn("Wrong", stats)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0][0], "Ada")
        self.assertEqual(w.weekly(db, 3, w.END)[1], [])

    @patch("weekly_local.HTTPConnection")
    def test_local(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"ok"}}'
        for model, think in w.MODELS.items():
            self.assertEqual(w.recap([("Ada","hi")], model)[0], "ok")
            conn.assert_called_with("127.0.0.1", 11434, timeout=300)
            method, path, data, _ = conn.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/api/chat"))
            self.assertEqual(w.json.loads(data)["think"], think)

    @patch("weekly_local.HTTPConnection")
    def test_no_fallback(self, conn):
        w.recap([], "gpt-oss:20b")
        conn.assert_not_called()
        conn.return_value.getresponse.return_value.status = 302
        with self.assertRaises(ValueError):
            w.recap([("Ada","hi")], "gpt-oss:20b")
        self.assertEqual(conn.call_count, 1)

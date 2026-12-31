"""Offline pilot checks. No credentials, Telegram calls or real notes."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import owl_pilot as pilot
import private_notes as notes
import telegram_beta as bot
from test_private_notes import update


class PilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for module, key, value in [(pilot, "STATE", self.root / "start"),
                                    (notes, "GUIDE", self.root / "guide.md"),
                                    (notes, "LAB", self.root), (notes, "_INDEX", {})]:
            p = patch.object(module, key, value)
            p.start()
            self.addCleanup(p.stop)

    def test_expiry(self):
        now = datetime(2028, 1, 31, 18, tzinfo=timezone.utc)
        self.assertFalse(pilot.active(now))
        for bad in ("broken", "2028-01-31", "9999-12-01T00:00:00+00:00"):
            pilot.STATE.write_text(bad)
            self.assertFalse(pilot.active(now))
        pilot.STATE.write_text(now.isoformat())
        self.assertFalse(pilot.active(now.replace(day=30)))
        self.assertTrue(pilot.active(now))
        self.assertTrue(pilot.active(now.replace(day=29, month=2, hour=17)))
        self.assertFalse(pilot.active(now.replace(day=29, month=2)))
        self.assertEqual(pilot.expiry(now.replace(month=12)), now.replace(year=2029))

    def test_start_stop(self):
        with patch("builtins.print"):
            for command, enabled in [("start", True), ("status", True), ("stop", False)]:
                with patch("sys.argv", ["test", command]):
                    pilot.main()
                self.assertEqual(pilot.active(), enabled)

    def test_hybrid(self):
        hits = [(.95, "a / One", "lake"), (.91, "b / Two", "lake"),
                (.85, "c / Three", "forest"), (.78, "d / Four", "pond"),
                (.75, "e / Five", "mountain")]
        ranked = pilot.select("mountain", hits)
        self.assertEqual([x[2] for x in ranked], ["mountain", "lake", "forest"])
        self.assertEqual([x[2] for x in pilot.select("unknown", hits)], ["lake", "forest", "pond"])
        self.assertEqual(pilot.select("mountain", []), [])

    @patch("private_notes.passages")
    @patch("owl_pilot.active", return_value=True)
    def test_thresholds_and_fallback(self, active, search):
        search.return_value = [(.1, "a / place", "mountain"), (.5, "b / room", "office")]
        self.assertEqual(notes.context("mountain", "owl"), [])
        search.side_effect = ValueError("unavailable")
        self.assertEqual(notes.context("mountain", "owl"), [])
        search.assert_called_with("mountain", scope="owl", full=True)

    @patch("telegram_beta.local_chat", return_value=("ok", {}))
    @patch("private_notes.embed", side_effect=lambda texts: [[1., 0.] for _ in texts])
    def test_handler_and_scope(self, embed, chat):
        root = self.root / "knowledge"
        for name in ("shared", "owl-town", "personal"):
            (root / name).mkdir(parents=True)
        (root / "personal/p.md").write_text("PRIVATE_CANARY")
        (root / "history.md").write_text("ROOT_CANARY")
        (root / "shared/t.md").write_text("## One\nlake\n## Two\nlake")
        (root / "owl-town/t.md").write_text("## Three\nriver\n## Four\nmountain")
        api = Mock()
        group = bot.GroupQuestions(-10, "norm")
        bot.owner_answer("DM_ONLY")
        chat.reset_mock()
        embed.reset_mock()
        with patch.object(pilot, "active", return_value=True):
            for message in (update("hello", gid=-10), update("/ask mountain", gid=-20),
                            update("/notes mountain", gid=-10), update("/ask mountain", gid=-10, forward_date=1)):
                bot.handle(api, message, 42, None, group=group)
            chat.assert_not_called()
            api.call.assert_not_called()
            for uid in (42, 43):
                bot.handle(api, update("/ask mountain", gid=-10, uid=uid,
                           reply_to_message={"text": "QUOTE_CANARY"}), 42, None, group=group)
                request = chat.call_args.args[0]
                self.assertEqual(request["model"], "qwen3.5:4b")
                payload = json.loads(request["messages"][1]["content"])
                self.assertEqual([s["text"] for s in payload["reference_excerpts"]],
                                 ["mountain", "lake", "river"])
                for value in ("PRIVATE_CANARY", "ROOT_CANARY", "QUOTE_CANARY", "DM_ONLY"):
                    self.assertNotIn(value, str(request) + str(embed.call_args_list))
            self.assertEqual(len(notes.context("mountain", "owner")), 2)
            chat.side_effect = TimeoutError("sensitive")
            bot.handle(api, update("/ask mountain", gid=-10), 42, None, group=group)
            self.assertNotIn("sensitive", str(api.call.call_args))
            self.assertIn("No complete answer", api.call.call_args.kwargs["text"])
        self.assertEqual(len(notes.context("mountain", "owl")), 2)

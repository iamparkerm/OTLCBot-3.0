"""Offline pilot checks. No credentials, Telegram calls or real notes."""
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

    def test_manual_only(self):
        self.assertFalse(pilot.active())
        for bad in ("", "off", "2028-01-31T00:00:00+00:00"):
            pilot.STATE.write_text(bad)
            self.assertFalse(pilot.active())
        pilot.STATE.write_bytes(b"on")
        import os
        os.utime(pilot.STATE, (1000000000, 1000000000))
        self.assertTrue(pilot.active())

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

    @patch("private_notes.context", return_value=[])
    @patch("telegram_beta.local_chat", return_value=("ok", {}))
    def test_guide_scope_and_switch(self, chat, lookup):
        guide = pilot.STATE.with_name("owl-town.md")
        guide.write_text("GROUP_ONLY" + "x" * 1500 + "END_GUIDE")
        bot.answer_question("hello", scope="owl")
        pilot.STATE.write_bytes(b"on")
        bot.owner_answer("hello")
        bot.answer_question("hello")
        for call in chat.call_args_list:
            self.assertNotIn("GROUP_ONLY", str(call))
        api = Mock()
        bot.handle(api, update("/ask who?", gid=-10, reply_to_message={"text": "HISTORY_CANARY"}), 42, None,
                   group=bot.GroupQuestions(-10, "norm"))
        messages = chat.call_args.args[0]["messages"]
        self.assertNotIn("HISTORY_CANARY", str(messages))
        self.assertTrue(messages[0]["content"].startswith(bot.ASK_PROMPT))
        self.assertIn("Never infer a surname", messages[0]["content"])
        self.assertEqual(json.loads(messages[1]["content"])["reference_excerpts"][0]["text"],
                         guide.read_text())

    def test_invalid_guide(self):
        path = pilot.STATE.with_name("owl-town.md")
        for data in (b" ", b"x" * 2401, b"\xff"):
            path.write_bytes(data)
            self.assertEqual(pilot.group_guide(), "")

    @patch("private_notes.context", return_value=[])
    @patch("telegram_beta.local_chat", return_value=("ok", {}))
    def test_roster_answers_without_model(self, chat, lookup):
        pilot.STATE.write_bytes(b"on")
        pilot.STATE.with_name("owl-town.md").write_text(
            "| Ada | Green Fox | @Ada_Example |\nAnnual trip to Lake City.")
        for question, expected in [
                ("Who is Green Fox?", "Ada."),
                ("What's @Ada_Example's name?", "Ada."),
                ("Where does Ada live?", "Not stated."),
                ("What does Green Fox do for work?", "Not stated.")]:
            self.assertEqual(bot.answer_question(question, scope="owl"), expected)
        chat.assert_not_called()
        for q in ("Where does a fox live?", "Where is the annual trip?", "Who is Ada Lovelace?"):
            self.assertEqual(bot.answer_question(q, scope="owl"), "ok")
        self.assertEqual(bot.owner_answer("Who is Green Fox?"), "ok")

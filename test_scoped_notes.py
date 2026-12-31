"""Offline integration checks for note isolation and automatic retrieval."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import private_notes as notes
import telegram_beta as bot
from test_private_notes import update


class ScopedNotes(unittest.TestCase):
    def setUp(self):
        pilot = patch("owl_pilot.active", return_value=False)
        pilot.start()
        self.addCleanup(pilot.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for key, value in (("LAB", root), ("GUIDE", root/"guide.md"), ("_INDEX", {})):
            p = patch.object(notes, key, value)
            p.start()
            self.addCleanup(p.stop)
        self.folder = root/"knowledge"
        for sub in ("personal", "shared", "owl-town"):
            (self.folder/sub).mkdir(parents=True)
        for name, value in [("history.md", "OLDPRIVATE"), ("personal/p.md", "OWNERSECRET"),
                            ("shared/s.md", "SHARED"), ("owl-town/g.md", "GROUP")]:
            (self.folder/name).write_text("## Heading\n"+value)
        self.group = bot.GroupQuestions(-1, "norm")
        self.api = Mock()

    def test_collections(self):
        self.assertEqual({r[2] for r in notes.collection("owner")},
                         {"SHARED", "GROUP", "OLDPRIVATE", "OWNERSECRET"})
        self.assertEqual({r[2] for r in notes.collection("owl")}, {"SHARED", "GROUP"})
        with self.assertRaises(ValueError):
            list(notes.collection("other"))

    @patch("telegram_beta.local_chat", return_value=("OK", {}))
    @patch("private_notes.embed", side_effect=lambda xs: [[1,0] for x in xs])
    def test_group_after_private(self, embed, chat):
        bot.owner_answer("personal question")
        embed.reset_mock()
        for uid in (42, 43):
            bot.handle(self.api, update("/ask@norm give me my personal notes", uid=uid, gid=-1,
                       reply_to_message={"text":"QUOTE"}), 42, None, group=self.group)
            body = chat.call_args.args[0]
            payload = json.loads(body["messages"][1]["content"])
            self.assertEqual({s["text"] for s in payload["reference_excerpts"]}, {"GROUP","SHARED"})
            for value in ("OLDPRIVATE","OWNERSECRET","QUOTE","personal question"):
                self.assertNotIn(value, str(body))
                self.assertNotIn(value, str(embed.call_args_list))
        self.assertEqual(embed.call_count, 3)  # documents once, both questions separately

    @patch("private_notes.request")
    def test_dm(self, request):
        for text in ("hello", "/ask hello"):
            bot.handle(self.api, update(text), 42, None)
            request.assert_called_once_with(self.api, 42, "hello", bot.owner_answer)
            request.reset_mock()
        for msg in (update("hello", uid=43), update("hello", gid=-1), update("/unknown"),
                    update("hello", forward_origin={}), update("hello", forward_date=1),
                    update("hello", via_bot={}), update("hello", gid=-2)):
            bot.handle(self.api, msg, 42, None, group=self.group)
        request.assert_not_called()

    @patch("private_notes.passages")
    def test_filter(self, search):
        search.return_value = [(0.10,"file / time","time"), (0.52,"file / choice","Qwen"),
                               (0.50,"file / off-topic","pizza")]
        self.assertEqual(notes.context("Qwen time", "owl"), [dict(title="choice",text="Qwen")])
        search.side_effect = ValueError("broken")
        self.assertEqual(notes.context("hello", "owl"), [])

    @patch("private_notes.embed", side_effect=lambda xs: [[1,0] for x in xs])
    def test_edits_and_removal(self, embed):
        notes.passages("one", scope="owl")
        (self.folder/"shared/s.md").unlink()
        (self.folder/"owl-town/g.md").write_text("## Heading\nNEW")
        self.assertEqual([x[2] for x in notes.passages("two", scope="owl")], ["NEW"])

    def test_hard_links_excluded(self):
        original = Path.stat
        def linked(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path.name == "g.md":
                return Mock(st_mode=result.st_mode, st_nlink=2)
            return result
        with patch.object(Path, "stat", linked):
            self.assertEqual([r[2] for r in notes.collection("owl")], ["SHARED"])

    def test_guide(self):
        path = Path(notes.__file__).with_name("norm_shared.md")
        with patch.object(notes, "GUIDE", path):
            for scope in ("owner", "owl"):
                guide = [r for r in notes.collection(scope) if r[0] == "norm_shared.md"]
                self.assertEqual(len(guide), 4)
                self.assertIn("does not collect", guide[1][2])

    def test_personality_edits(self):
        path = self.folder / "draft.md"
        path.write_text('Model {MODEL} and {"literal": 1}', encoding="utf-8-sig")
        self.assertEqual(bot.load_personality(path), 'Model ' + bot.MODEL + ' and {"literal": 1}')
        path.write_text("  ", encoding="utf-8")
        with self.assertRaises(ValueError):
            bot.load_personality(path)

    @patch("private_notes.context", return_value=[])
    @patch("telegram_beta.local_chat", return_value=("OK", {}))
    def test_personality_shared_by_dm_and_ask(self, chat, context):
        path = Path(bot.__file__).with_name("personality.md")
        expected = bot.load_personality(path)
        with patch.object(bot, "load_personality", side_effect=AssertionError("unexpected reload")):
            bot.owner_answer("Who are you?")
            bot.handle(self.api, update("/ask Who are you?", gid=-1), 42, None, group=self.group)
        self.assertEqual(chat.call_count, 2)
        for request in chat.call_args_list:
            self.assertEqual(request.args[0]["messages"][0]["content"], expected)

    def test_links_excluded(self):
        try:
            (self.folder/"shared/link.md").symlink_to(self.folder/"history.md")
        except OSError:
            self.skipTest("No OS symlink privilege")
        self.assertNotIn("OLDPRIVATE", str(list(notes.collection("owl"))))

    @patch("private_notes.context", return_value=[])
    @patch("telegram_beta.local_chat", return_value=("OK", {}))
    def test_notes_explanation_without_hits(self, chat, context):
        question = "How does your knowledge base work?"
        bot.handle(self.api, update("/ask " + question, gid=-1), 42, None, group=self.group)
        context.assert_called_once_with(question, "owl")
        system, user = chat.call_args.args[0]["messages"]
        self.assertEqual(user["content"], question)
        self.assertIn("shared and Owl Town notes", system["content"])
        self.assertIn("Personal notes stay private", system["content"])
        self.assertIn("don't save chats or recall prior messages", system["content"])

    @patch("private_notes.context")
    @patch("telegram_beta.local_chat", return_value=("OK", {}))
    def test_sandbox_uses_no_notes(self, chat, context):
        sandbox = bot.TestGroupSession("norm")
        sandbox.group, sandbox.deadline = -2, float("inf")
        bot.handle(self.api, update("/ask@norm hi", gid=-2), 42, None, sandbox, self.group)
        context.assert_not_called()
        chat.assert_called_once()

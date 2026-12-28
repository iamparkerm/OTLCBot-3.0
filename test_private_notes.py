"""Offline owner routing, local retrieval, and private delivery checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import private_notes as notes
import telegram_beta as bot


def update(text="/notes question", uid=42, gid=None, **extra):
    return {"message": {"chat": {"type": "private" if gid is None else "supergroup",
                                 "id": uid if gid is None else gid},
                        "from": {"id": uid, "is_bot": False}, "text": text, **extra}}


class PrivateNotes(unittest.TestCase):
    @patch("private_notes.request")
    def test_private_only(self, request):
        api = Mock()
        sandbox = bot.TestGroupSession("norm")
        sandbox.group, sandbox.deadline = -2, float("inf")
        group = bot.GroupQuestions(-1, "norm")
        for u in (update(uid=43), update(gid=-1), update(gid=-2), update(gid=-3),
                  update("/notes@norm question", gid=-2), update(forward_date=1),
                  update(forward_origin={}), update(via_bot={}), update(sender_chat={}),
                  update("/notesmore"), update(is_automatic_forward=True)):
            bot.handle(api, u, 42, None, sandbox, group)
        bot.handle(api, update(), None, None)
        api.call.assert_not_called()
        request.assert_not_called()
        bot.handle(api, update(reply_to_message={"text":"unrelated"}), 42, None, sandbox, group)
        request.assert_called_once_with(api, 42, "question")

    @patch("private_notes.request")
    @patch("telegram_beta.answer_question", return_value="unchanged")
    def test_ask_unchanged(self, ask, request):
        api = Mock()
        bot.handle(api, update("/ask /notes secret", gid=-1), 42, None,
                   group=bot.GroupQuestions(-1, "norm"))
        ask.assert_called_once_with("/notes secret", scope="owl")
        request.assert_not_called()

    @patch("private_notes.Thread")
    def test_help_limit_and_busy(self, thread):
        api = Mock()
        bot.handle(api, update("/notes"), 42, None)
        self.assertIn("/notes", api.call.call_args.kwargs["text"])
        notes.request(api, 42, "x"*601)
        with notes.BUSY:
            notes.request(api, 42, "question")
        thread.assert_not_called()
        self.assertEqual(api.call.call_count, 3)

    @patch("private_notes.answer", return_value="Answer [1]")
    def test_delivery(self, answer):
        api = Mock()
        def immediate(target, args, daemon):
            return Mock(start=lambda: target(*args))
        with patch.object(notes, "Thread", immediate):
            bot.handle(api, update(), 42, None)
        answer.assert_called_once_with("question")
        api.call.assert_called_once_with("sendMessage", chat_id=42, text="Answer [1]",
                                         protect_content=True, link_preview_options={"is_disabled":True})
        self.assertFalse(notes.BUSY.locked())

    @patch("private_notes.answer", side_effect=ValueError("private detail"))
    def test_no_exception_leak(self, answer):
        api = Mock()
        notes.BUSY.acquire()
        notes.worker(api, 42, "private question")
        self.assertEqual(api.call.call_args.kwargs["text"], notes.UNAVAILABLE)
        api.call.side_effect = RuntimeError("failed")
        notes.BUSY.acquire()
        notes.worker(api, 42, "private question")
        self.assertFalse(notes.BUSY.locked())

    @patch("private_notes.local_chat", return_value=("Answer [1]", {}))
    @patch("private_notes.embed", side_effect=lambda texts: [[1,0] for t in texts])
    def test_read_only_refresh(self, embed, chat):
        with tempfile.TemporaryDirectory() as d, patch.object(notes, "LAB", Path(d)):
            guide = patch.object(notes, "GUIDE", Path(d)/"absent.md")
            guide.start()
            self.addCleanup(guide.stop)
            folder = Path(d)/"knowledge"
            folder.mkdir()
            (folder/".hidden.md").write_text("hidden")
            (folder/"exclusion.txt").write_text("excluded")
            self.assertIn("No notes", notes.answer("test"))
            chat.assert_not_called()
            file = folder/"example.md"
            for word in ("first", "second"):
                file.write_text("## Example\n"+word)
                reply = notes.answer("question")
                self.assertIn("[1] example.md / Example", reply)
                body = chat.call_args.args[0]
                self.assertNotIn("tools", body)
                self.assertFalse(body["think"])
                self.assertEqual(len(body["messages"]), 2)
                data = json.loads(body["messages"][1]["content"])
                self.assertEqual([p["text"] for p in data["excerpts"]], [word])
            self.assertEqual(list(Path(d).iterdir()), [folder])

    @patch("private_notes.passages", return_value=[(1,"file / section","excerpt")])
    @patch("private_notes.local_chat")
    def test_limits(self, chat, passages):
        chat.return_value = ("Oops [9]", {})
        self.assertIn("out of range", notes.answer("question"))
        chat.return_value = ("x"*4100, {})
        self.assertIn("too long", notes.answer("question"))

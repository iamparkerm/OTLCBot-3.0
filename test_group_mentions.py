import unittest
from unittest.mock import Mock, patch

import telegram_beta as bot
from test_private_notes import update


def tagged(text, gid=-10, **kwargs):
    prefix = text.split("@NormBot")[0]
    entity = {"type": "mention", "length": 8, "offset": len(prefix.encode("utf-16-le")) // 2}
    return update(text, gid=gid, entities=[entity], **kwargs)["message"]


class Mentions(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.group = bot.GroupQuestions((-10, -20), "NormBot")
        mock = patch.object(bot, "answer_question", return_value="Answer")
        self.ask = mock.start()
        self.addCleanup(mock.stop)

    def send(self, msg, guest=False):
        event = {"guest_message" if guest else "message": msg}
        bot.handle(self.api, event, 42, None, group=self.group)

    def test_guest_and_duplicate(self):
        msg = tagged("🦉 Who is Fox? @NormBot", message_id=14, guest_query_id="abc",
                     reply_to_message={"text": "SECRET"}, quote={"text": "SECRET"})
        self.send(msg, True)
        self.ask.assert_called_once_with("🦉 Who is Fox?", scope="owl")
        args = self.api.call.call_args
        self.assertEqual(args.args, ("answerGuestQuery",))
        self.assertEqual(args.kwargs["guest_query_id"], "abc")
        self.assertEqual(args.kwargs["result"]["input_message_content"]["message_text"], "Answer")
        msg.pop("guest_query_id")
        self.send(msg)
        self.assertEqual(self.api.call.call_count, 1)
        self.assertEqual(self.ask.call_count, 1)

    def test_member_mention_and_reply(self):
        self.send(tagged("@NormBot, hello", -20))
        self.ask.assert_called_once_with("hello", scope="owl")
        self.assertEqual(self.api.call.call_args.kwargs["chat_id"], -20)
        parent = {"from": {"username": "NORMbot", "is_bot": True}, "text": "SECRET"}
        self.send(update("New question", gid=-10, reply_to_message=parent)["message"])
        self.ask.assert_called_with("New question", scope="owl")
        self.send(update("More", gid=-10, reply_to_message=parent, guest_query_id="x")["message"], True)
        self.assertEqual(self.api.call.call_args.args[0], "answerGuestQuery")

    def test_ignored(self):
        for gid in (-30, None):
            self.send(tagged("@NormBot hello", gid, guest_query_id="x"), True)
        for kwargs in ({"forward_origin": {}}, {"via_bot": {}}, {"sender_chat": {}}):
            self.send(tagged("@NormBot hello", **kwargs))
        self.send(tagged("@NormBot"))
        self.send(tagged("/status @NormBot"))
        self.send(tagged("@NormBot hello"), True)
        self.send(update("email@NormBot hello", gid=-10)["message"])
        for who in ({"username": "NormBot", "is_bot": False}, {"username": "Another", "is_bot": True}):
            self.send(update("hello", gid=-10, reply_to_message={"from": who})["message"])
        self.ask.assert_not_called()
        self.api.call.assert_not_called()

    def test_guest_expiry(self):
        self.api.call.side_effect = RuntimeError("expired")
        self.send(tagged("@NormBot hello", guest_query_id="x"), True)
        self.assertEqual(self.api.call.call_count, 1)
        self.assertEqual(self.api.call.call_args.args[0], "answerGuestQuery")

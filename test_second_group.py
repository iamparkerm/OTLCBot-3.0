import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import telegram_beta as bot
from test_private_notes import update


class SecondGroupTests(unittest.TestCase):
    @patch("telegram_beta.answer_question", return_value="ok")
    def test_two_groups_only(self, answer):
        api = Mock()
        group = bot.GroupQuestions((-10, -20), "Norm")
        for gid in (-10, -20):
            for text in ("hi", "/notes test", "/status", "/ask@other test"):
                bot.handle(api, update(text, gid=gid), 42, None, group=group)
            bot.handle(api, update("/ask hi", gid=gid, forward_date=1), 42, None, group=group)
        bot.handle(api, update("/ask hi", gid=-30), 42, None, group=group)
        answer.assert_not_called()
        api.call.assert_not_called()
        for gid in (-10, -20):
            bot.handle(api, update("/ask@Norm hi", uid=43, gid=gid), 42, None, group=group)
            answer.assert_called_with("hi", scope="owl")
            self.assertEqual(api.call.call_args.kwargs["chat_id"], gid)
        self.assertEqual(answer.call_count, 2)

    def test_pair_second(self):
        api = Mock()
        def event(uid, gid):
            return dict(update("/authorizehere@norm abc", uid=uid, gid=gid), update_id=7)
        api.call.side_effect = [[], [event(99, -30), event(42, -20)]]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(bot, "GROUP_CONFIG", Path(d) / "group.json"),
            patch.object(bot, "private_path", side_effect=lambda p, **kw: p.stat()),
            patch.object(bot, "load_owner", return_value=(api, "norm", 42)),
            patch.object(bot, "check_bot", return_value="norm"),
            patch.object(bot.sys.stdin, "isatty", return_value=True),
            patch.object(bot.sys, "platform", "linux"),
            patch.object(bot.os, "getuid", return_value=1000, create=True),
            patch.object(bot.secrets, "token_hex", return_value="abc"),
            patch("builtins.input", return_value="YES"),
            patch("builtins.print")
        ):
            bot.GROUP_CONFIG.write_text(json.dumps({"group_id": -10}))
            self.assertEqual(bot.load_groups(), (-10,))
            bot.authorize_group(second=True)
            self.assertEqual(bot.load_groups(), (-10, -20))
            with self.assertRaises(SystemExit):
                bot.authorize_group(second=True)
            self.assertEqual(bot.load_group(), -10)
            second = Path(d) / "second-group.json"
            second.write_text('{"group_id": true}')
            with self.assertRaises(ValueError):
                bot.load_groups()
            second.unlink()
            self.assertEqual(bot.load_groups(), (-10,))

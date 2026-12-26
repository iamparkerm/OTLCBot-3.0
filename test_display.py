import unittest
from unittest.mock import Mock, patch
from http.client import HTTPConnection
from norm_display import Display
import telegram_beta as bot


class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.board = Display("127.0.0.1", 0)
        self.addCleanup(self.board.server_close)
        self.api = Mock()

    def send(self, text, uid=9, kind="private", **extra):
        msg = {"chat": {"id": uid, "type": kind}, "from": {"id": uid, "is_bot": False},
               "text": text, **extra}
        with patch.object(bot, "display_server", self.board):
            bot.handle(self.api, {"message": msg}, 9, None)

    def test_owner_to_panel(self):
        self.send("/display Dinner at 6!")
        self.board.start()
        self.addCleanup(self.board.shutdown)
        for verb, path, code in [("GET", "/", 404), ("POST", "/message.txt", 501),
                                ("GET", "/message.txt", 200)]:
            conn = HTTPConnection(*self.board.server_address, timeout=3)
            self.addCleanup(conn.close)
            conn.request(verb, path)
            response = conn.getresponse()
            self.assertEqual(response.status, code)
            if code == 200:
                self.assertEqual(int(response.getheader("Content-Length")), 12)
                self.assertEqual(response.read(), b"Dinner at 6!")

    def test_isolation(self):
        self.send("/display no", uid=10)
        self.send("/display no", kind="supergroup")
        self.send("/display no", forward_origin={"type": "user"})
        self.api.call.assert_not_called()
        self.assertEqual(self.board.banner, b"NORM IS ONLINE.")

    def test_bad_input_preserves_previous(self):
        self.send("/display " + "A"*128)
        for msg in ("", "x"*129, "two\nlines", "emoji 🎄"):
            self.send("/display " + msg)
            self.assertEqual(self.board.banner, b"A"*128)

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
        self.assertTrue(self.board.frame().startswith(b"C "))

    def test_bad_input_preserves_previous(self):
        self.send("/display " + "A"*128)
        for msg in ("", "x"*129, "two\nlines", "emoji 🎄"):
            self.send("/display " + msg)
            self.assertEqual(self.board.frame(), b"M " + b"A"*128)

    @patch("norm_display.monotonic")
    def test_expiry(self, tick):
        for spec, duration in (("10s", 10), ("5m", 300), ("1h", 3600)):
            tick.return_value = 100
            self.send("/display " + spec + " Dinner!")
            tick.return_value = 99 + duration
            self.assertEqual(self.board.frame(), b"M Dinner!")
            tick.return_value += 1
            self.assertTrue(self.board.frame().startswith(b"C "))

    def test_clock_owner_only(self):
        self.send("/display 1m Hi")
        self.send("/clock", uid=10)
        self.send("/clock", kind="group")
        for spec in ("0m Hi", "25h Hi", "5m", "-1m Hi"):
            self.send("/display " + spec)
        self.assertEqual(self.board.frame(), b"M Hi")
        self.send("/clock")
        self.assertTrue(self.board.frame().startswith(b"C "))

    def test_clock_http(self):
        self.board.start()
        self.addCleanup(self.board.shutdown)
        conn = HTTPConnection(*self.board.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request("GET", "/panel")
        self.assertRegex(conn.getresponse().read(), rb"^C [0-9]{1,2}:[0-9]{2} [AP]M$")

    @patch("norm_display.monotonic")
    def test_replacement_cancels_timer(self, tick):
        tick.return_value = 1
        self.send("/display 10s Old")
        self.send("/display New")
        tick.return_value = 999
        self.assertEqual(self.board.frame(), b"M New")

    def test_new_york_time(self):
        from datetime import datetime, timezone
        from norm_display import clock_text
        for month, expected in ((1, b"7:00 AM"), (7, b"8:00 AM")):
            utc = datetime(2026, month, 1, 12, tzinfo=timezone.utc)
            with patch("norm_display.datetime") as dt:
                dt.now.side_effect = utc.astimezone
                self.assertEqual(clock_text(), expected)

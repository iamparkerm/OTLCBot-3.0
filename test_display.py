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

    def panel(self, hour, minute=0, day=28, second=0):
        from datetime import datetime
        return self.board.panel(datetime(2026, 12, day, hour, minute, second))

    def test_lighting(self):
        self.assertEqual(self.panel(22), b"000 X off")
        self.assertEqual(self.panel(6, 29), b"000 X off")
        self.assertTrue(self.panel(6, 30).startswith(b"040 C "))
        self.assertTrue(self.panel(12).startswith(b"100 C "))
        self.send("/brightness 35")
        self.send("/brightness 101")
        self.assertTrue(self.panel(12).startswith(b"035 C "))
        self.send("/night off")
        self.assertTrue(self.panel(23).startswith(b"035 C "))
        self.send("/off")
        self.assertEqual(self.panel(12), b"000 X off")
        self.send("/on")
        self.assertTrue(self.panel(12).startswith(b"035 C "))

    def test_school(self):
        self.send("/school 08:00")
        self.assertIn(b"Leave in 5 min", self.panel(7, 55))
        self.assertIn(b" C ", self.panel(7, 55, second=30))
        self.assertIn(b" C ", self.panel(7, 55, day=27))
        self.send("/display Hello")
        self.assertEqual(self.panel(7, 55), b"040 M Hello")

    def test_weather(self):
        from datetime import date
        self.send("/weather 07:00")
        self.board.weather_cache = date(2026, 12, 28), "Forecast"
        self.assertEqual(self.panel(7), b"040 M Forecast")
        self.assertIn(b" C ", self.panel(7, 3))

    @patch("norm_display.monotonic")
    def test_animation(self, tick):
        tick.return_value = 0
        self.send("/art owl 1m")
        self.assertEqual(self.panel(12), b"100 A owl")
        tick.return_value = 60
        self.assertIn(b" C ", self.panel(12))
        self.send("/art rocket")
        self.send("/display Text")
        self.assertEqual(self.panel(12), b"100 M Text")

    @patch.object(bot, "local_chat")
    def test_ai_scope(self, chat):
        self.send("/norm hi", uid=12)
        self.send("/norm hi", kind="group")
        self.send("/norm hi", forward_origin={"type":"user"})
        chat.assert_not_called()
        chat.return_value = ('{"action":"art","value":"ocean","seconds":30}', {})
        self.send("/norm Show a whale")
        self.assertEqual(self.panel(12), b"100 A ocean")
        chat.return_value = ('{"action":"night","value":"off","seconds":30}', {})
        self.send("/norm invalid")
        self.assertEqual(self.panel(23), b"000 X off")
        chat.return_value = ('{"action":"display","value":"Dinner!","seconds":60}', {})
        self.send("/norm call everyone")
        self.assertEqual(self.panel(12), b"100 M Dinner!")

    def test_settings(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            path = Path(folder) / "panel.json"
            self.board.path = path
            self.send("/display Secret")
            self.send("/school 07:55")
            self.assertNotIn("Secret", path.read_text())
            with Display("127.0.0.1", 0, path) as other:
                self.assertEqual(other.prefs["school"], "07:55")

    def test_v2(self):
        self.board.start()
        self.addCleanup(self.board.shutdown)
        self.send("/night off")
        self.send("/brightness 50")
        self.send("/art rocket 2m")
        conn = HTTPConnection(*self.board.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request("GET", "/v2")
        self.assertEqual(conn.getresponse().read(), b"050 A rocket")

    def test_remote_scene(self):
        self.board.start()
        self.addCleanup(self.board.shutdown)
        self.send("/night off")
        self.send("/brightness 50")
        self.send("/art skyline 1m")
        for path in ("/v2", "/v3"):
            conn = HTTPConnection(*self.board.server_address, timeout=3)
            self.addCleanup(conn.close)
            conn.request("GET", path)
            reply = conn.getresponse()
            data = reply.read()
            self.assertEqual(int(reply.getheader("Content-Length")), len(data))
            if path == "/v2":
                self.assertEqual(data, b"050 A skyline")
            else:
                self.assertTrue(data.startswith(b"050 P "))
                self.assertTrue(34 < len(data) <= 1152)

    def test_packet_roundtrip(self):
        from remote_graphics import packet, render
        from panel_features import ART
        for state in (b"000 X off", b"100 C 1:00 PM", b"040 M Hi"):
            self.assertEqual(packet(state), state)
        for name in ART:
            with patch("remote_graphics.monotonic", return_value=0):
                data = packet(b"100 A " + name.encode())
            pos = 33
            n = 0
            while pos < len(data):
                rows = [bytearray(64) for _ in range(32)]
                while data[pos]:
                    code, low, width = data[pos:pos+3]
                    y, x = divmod(256*(code%16)+low, 64)
                    rows[y][x:x+width] = bytes([code//16])*width
                    pos += 3
                pos += 1
                self.assertEqual(rows, render(name, n).rows)
                n += 1
            self.assertTrue(1 <= n <= 24)

    def test_small_animation_batches(self):
        from remote_graphics import packet
        from panel_features import ART
        for name in ART:
            for tick in (0, 7, 21, 44, 61, 83, 119, 221):
                with patch("remote_graphics.monotonic", return_value=tick / 10):
                    data = packet(b"100 A " + name.encode())
                self.assertTrue(34 < len(data) <= 1152)
                self.assertEqual(data[-1], 0)

    def test_http_expiry_and_status(self):
        self.send("/night off")
        self.send("/brightness 50")
        self.board.start()
        self.addCleanup(self.board.shutdown)
        with patch("norm_display.monotonic") as tick:
            tick.return_value = 100
            self.send("/art skyline 1m")
            for t in (100, 159, 160, 163):
                tick.return_value = t
                conn = HTTPConnection(*self.board.server_address, timeout=3)
                self.addCleanup(conn.close)
                conn.request("GET", "/v3")
                reply = conn.getresponse()
                data = reply.read()
                self.assertEqual(reply.status, 200)
                self.assertEqual(len(data), int(reply.getheader("Content-Length")))
                self.assertTrue(data.startswith(b"050 P " if t < 160 else b"050 C "))
        self.send("/board")
        self.assertIn("sent: clock", self.api.call.call_args.kwargs["text"])

    def test_round_moons_and_skyline_budget(self):
        from remote_graphics import render, MAX_BATCH
        for t in range(120):
            for name in ("owl", "skyline"):
                frame = render(name, t)
                self.assertEqual([row[46:57].count(4) for row in frame.rows[2:11]],
                                 [3,7,7,9,9,9,7,7,3])
                if name == "skyline":
                    self.assertLessEqual(33 + 4*len(frame.encode()), MAX_BATCH)

    def test_cached_animation_and_clock(self):
        from remote_graphics import clip
        from contextlib import closing
        self.send("/night off")
        self.send("/brightness 50")
        self.board.start()
        self.addCleanup(self.board.shutdown)

        def read(path):
            with closing(HTTPConnection(*self.board.server_address, timeout=3)) as conn:
                conn.request("GET", path)
                reply = conn.getresponse()
                self.assertEqual(reply.status, 200)
                return reply.read()

        for name in ("owl", "skyline", "ocean", "rocket"):
            self.send("/art " + name + " 1m")
            mode, action, scene, version, length = read("/v4").split()
            self.assertEqual((mode, action, scene), (b"050", b"A", name.encode()))
            pieces = [read(f"/clip/{name}/{n}") for n in range((int(length)+1023)//1024)]
            self.assertTrue(all(0 < len(p) <= 1024 for p in pieces))
            self.assertEqual(b"".join(pieces), clip(name))
            self.send("/clock")
            self.assertTrue(read("/v4").startswith(b"050 C "))

    @patch.object(bot, "local_chat")
    def test_indirect_owner_controls(self, chat):
        self.send("/night off")
        self.send("/brightness 90")
        self.send("/norm It's getting dark in here. Dim the board considerably.")
        self.assertEqual(self.board.prefs["brightness"], "30")
        with patch("norm_display.monotonic", return_value=100):
            self.send("/norm Owen wants to see something from outer space for a minute.")
            self.assertEqual(self.panel(12), b"030 A rocket")
            self.assertEqual(self.board.deadline, 160)
            self.send("/norm Put things back to the way they were so I can see the time.")
            self.assertIn(b" C ", self.panel(12))
        self.send("/norm Restore automatic brightness")
        self.assertEqual(self.board.prefs["brightness"], "auto")
        chat.assert_not_called()

    @patch.object(bot, "local_chat")
    def test_creative_request_and_metadata(self, chat):
        chat.return_value = ('{"action":"display","value":"Rocket ready!","seconds":60}', {})
        self.send("/norm Write a joke about going to outer space for a minute.")
        chat.assert_called_once()
        self.assertEqual(self.board.frame(), b"M Rocket ready!")
        chat.return_value = ('{"action":"display","value":"Rocket art, message: Hi, brightness: auto, duration: 60","seconds":60}', {})
        self.send("/norm Something fun please")
        self.assertEqual(self.board.frame(), b"M Rocket ready!")

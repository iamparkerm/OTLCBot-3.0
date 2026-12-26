"""Read-only MatrixPortal endpoint. Only the latest banner lives in memory."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread, RLock
from panel_features import Features
from remote_graphics import packet, manifest, clip, CHUNK, LOOPS
from datetime import datetime
from zoneinfo import ZoneInfo
from time import monotonic
import re


def clock_text():
    now = datetime.now(ZoneInfo("America/New_York"))
    return now.strftime("%I:%M %p").lstrip("0").encode("ascii")


class Banner(BaseHTTPRequestHandler):
    # Flush headers and payload together at the end of each request.
    wbufsize = 4096

    def log_message(self, *args):
        pass

    def do_GET(self):
        chunk = re.fullmatch(r"/clip/([a-z]+)/([0-9]{1,2})", self.path)
        if chunk and chunk[1] in LOOPS:
            start = CHUNK * int(chunk[2])
            data = clip(chunk[1])[start:start+CHUNK]
            if not data:
                self.send_error(404)
                return
        elif self.path == "/v4":
            data = manifest(self.server.panel())
        elif self.path not in ("/message.txt", "/panel", "/v2", "/v3"):
            self.send_error(404)
            return
        elif self.path == "/v3":
            data = packet(self.server.panel())
        else:
            data = self.server.panel() if self.path == "/v2" else self.server.frame()
        if self.path == "/message.txt":
            data = data[2:]
        self.send_response(200)
        mime = "application/octet-stream" if chunk or self.path == "/v3" else "text/plain"
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
        if self.path in ("/v3", "/v4"):
            self.wfile.flush()
            self.server.last_v3 = (monotonic(), data[4:5], len(data), self.path)


class Display(Features, HTTPServer):

    def __init__(self, host, port=8765, path=None):
        self.last_v3 = None
        self.lock = RLock()
        self.init_features(path)
        self.message = None
        self.deadline = None
        super().__init__((host, port), Banner)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(4)
        return sock, addr

    def start(self):
        Thread(target=self.serve_forever, daemon=True).start()

    def set_duration(self, seconds):
        self.deadline = monotonic() + seconds if seconds else None

    def expire(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            self.art = self.message = self.deadline = None

    def frame(self):
        with self.lock:
            self.expire()
            if self.message is not None:
                return b"M " + self.message
        return b"C " + clock_text()

    def publish(self, command):
        if command.strip() == "/clock":
            with self.lock:
                self.art = self.message = self.deadline = None
            return "New York clock selected."
        message = command[len("/display"):].strip()
        seconds = None
        parts = message.split(maxsplit=1)
        if parts and re.fullmatch(r"[+-]?[0-9]+[smh]", parts[0], re.I):
            token = parts[0].lower()
            if len(token) > 6 or not token[0].isdigit():
                return "Use 10s to 24h, for example /display 5m Dinner!"
            seconds = int(token[:-1]) * {"s": 1, "m": 60, "h": 3600}[token[-1]]
            if not 10 <= seconds <= 86400:
                return "Use 10s to 24h, for example /display 5m Dinner!"
            message = parts[1] if len(parts) == 2 else ""
        if not (1 <= len(message) <= 128 and message.isascii() and message.isprintable()):
            return "Use /display followed by 1-128 plain ASCII characters on one line."
        with self.lock:
            self.art = None
            self.message = message.encode("ascii")
            self.set_duration(seconds)
        if seconds:
            return f"Message set for {token}, then back to the clock."
        return "Message ready for the board's next poll."

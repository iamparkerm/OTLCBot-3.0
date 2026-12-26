"""Read-only MatrixPortal endpoint. Only the latest banner lives in memory."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


class Banner(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/message.txt":
            self.send_error(404)
            return
        data = self.server.banner
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


class Display(HTTPServer):
    banner = b"NORM IS ONLINE."

    def __init__(self, host, port=8765):
        super().__init__((host, port), Banner)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(4)
        return sock, addr

    def start(self):
        Thread(target=self.serve_forever, daemon=True).start()

    def publish(self, command):
        message = command[len("/display"):].strip()
        if not (1 <= len(message) <= 128 and message.isascii() and message.isprintable()):
            return "Use /display followed by 1-128 plain ASCII characters on one line."
        self.banner = message.encode("ascii")
        return "Message ready for the board's next poll."

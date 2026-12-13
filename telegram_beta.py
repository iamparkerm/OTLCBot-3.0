"""Single-owner synthetic beta. Optional one-time setup and systemd mode."""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import time
from http.client import HTTPSConnection, HTTPException

from server_health import snapshot
from select_clips import checked_clip, format_broadcast, records, select, write_item

MODEL = "qwen3.5:4b"
CONFIG = Path.home() / ".config" / "otlc-beta" / "owner.json"


class Telegram:
    def __init__(self, token):
        if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
            raise ValueError("Invalid token format")
        self.token = token

    def call(self, method, **params):
        conn = HTTPSConnection("api.telegram.org", timeout=45)
        try:
            conn.request("POST", f"/bot{self.token}/{method}", json.dumps(params),
                         {"Content-Type": "application/json"})
            reply = conn.getresponse()
            if reply.status != 200:
                raise RuntimeError(f"Telegram HTTP {reply.status}")
            result = json.load(reply)
            if not result.get("ok"):
                raise RuntimeError("Telegram request failed")
            return result["result"]
        finally:
            conn.close()


def private_command(update):
    msg = update.get("message") or {}
    chat, sender = msg.get("chat") or {}, msg.get("from") or {}
    uid = sender.get("id")
    if (chat.get("type") != "private" or sender.get("is_bot") is not False
            or type(uid) is not int or uid <= 0 or type(chat.get("id")) is not int
            or chat["id"] != uid or "sender_chat" in msg or "forward_origin" in msg
            or "via_bot" in msg):
        return None, ""
    return uid, msg.get("text", "")


def generate():
    data, items, used = records(), [], set()
    for span in select(MODEL, data):
        try:
            rows = checked_clip(span, data, used)
        except ValueError:
            continue
        used.update(row["id"] for row in rows)
        try:
            line = write_item(MODEL, rows)
        except (OSError, HTTPException, ValueError, KeyError, TypeError):
            line = None
        items.append((rows, line))
    return format_broadcast(data, items, MODEL)


def handle(api, update, owner, code):
    uid, text = private_command(update)
    if uid is None:
        return owner
    if owner is None:
        if code and text == "/pair " + code:
            api.call("sendMessage", chat_id=uid, text="Paired for this session. Try /status, /health or /update.")
            return uid
        return None
    if uid != owner:
        return owner
    if text == "/status":
        api.call("sendMessage", chat_id=owner,
                 text="Weekend Update beta online. Synthetic week only. No chat logging.")
    elif text == "/health":
        api.call("sendMessage", chat_id=owner, text=snapshot(),
                 link_preview_options={"is_disabled": True})
    elif text == "/update":
        api.call("sendMessage", chat_id=owner, text="Preparing a fictional Weekend Update on the EliteBook.")
        try:
            report = generate()
        except (OSError, HTTPException, ValueError, TypeError, KeyError):
            report = "Draft unavailable. Check the local Ollama service."
        if len(report.encode("utf-16-le")) > 8000:
            report = "Draft too long for this preview."
        api.call("sendMessage", chat_id=owner, text=report,
                 link_preview_options={"is_disabled": True})
    return owner


def private_path(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != (0o700 if directory else 0o600)):
        raise ValueError("Unsafe file permissions")


def save_owner(token, username, owner):
    CONFIG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_path(CONFIG.parent, directory=True)
    fd = os.open(CONFIG, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump(dict(token=token, username=username, owner=owner), out)
    private_path(CONFIG)


def load_owner():
    private_path(CONFIG.parent, directory=True)
    private_path(CONFIG)
    settings = json.loads(CONFIG.read_text())
    owner = settings["owner"]
    if type(owner) is not int or owner <= 0 or not settings["username"]:
        raise ValueError("Invalid owner configuration")
    return Telegram(settings["token"]), settings["username"], owner


def check_bot(api, expected):
    account = api.call("getMe")
    if not expected or account.get("username", "").lower() != expected.lower():
        raise SystemExit("Username mismatch. Stopping before polling.")
    if api.call("getWebhookInfo").get("url"):
        raise SystemExit("This bot has a webhook. Use a separate new beta bot.")
    return account["username"]


def service():
    try:
        api, expected, owner = load_owner()
    except (OSError, ValueError, TypeError, KeyError):
        print("Missing or unsafe beta configuration. Check --configure.", file=sys.stderr)
        raise SystemExit(78)
    check_bot(api, expected)
    # Skip stale commands after downtime, including an interrupted /update.
    pending = api.call("getUpdates", offset=-1, timeout=0, allowed_updates=["message"])
    offset = pending[-1]["update_id"] + 1 if pending else 0
    print("Private beta ready. Synthetic inputs only.", file=sys.stderr)
    while True:
        for update in api.call("getUpdates", offset=offset, timeout=25, allowed_updates=["message"]):
            offset = update["update_id"] + 1
            handle(api, update, owner, None)


def main(configure=False):
    if not sys.stdin.isatty():
        raise SystemExit("Run interactively in an SSH terminal.")
    if configure and (sys.platform != "linux" or os.getuid() == 0 or CONFIG.exists()):
        raise SystemExit("Configure once as the Ubuntu user, without sudo. Existing settings are preserved.")
    expected = input("Beta username (without @): ").strip().lstrip("@")
    token = getpass.getpass("Beta bot token (hidden): ").strip()
    api = Telegram(token)
    username = check_bot(api, expected)
    code = secrets.token_hex(8)
    print(f"Send this privately to @{username} within five minutes: /pair {code}")
    deadline = time.monotonic() + 300
    owner, offset = None, 0
    while True:
        updates = api.call("getUpdates", offset=offset, timeout=25, allowed_updates=["message"])
        for update in updates:
            offset = update["update_id"] + 1
            if owner is None and time.monotonic() >= deadline:
                raise SystemExit("Pairing expired. Restart to try again.")
            if configure:
                uid, text = private_command(update)
                if uid and text == "/pair " + code:
                    save_owner(token, username, uid)
                    print("Saved private beta configuration. Ready for systemd.")
                    return
                continue
            owner = handle(api, update, owner, code)
            if owner is not None and code:
                code = None
                print("Private session paired. Ctrl+C stops the beta.")
        if owner is None and time.monotonic() >= deadline:
            raise SystemExit("Pairing expired. Restart to try again.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--configure", action="store_true", help="Pair once and save credentials on Ubuntu")
    modes.add_argument("--service", action="store_true", help="Run with the saved owner, without pairing")
    args = parser.parse_args()
    try:
        if args.service:
            service()
        else:
            main(args.configure)
    except KeyboardInterrupt:
        print("Beta stopped.")
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Beta stopped ({type(exc).__name__}). Check token and connection.") from None

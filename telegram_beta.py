"""Foreground, single-owner Telegram beta. Synthetic inputs only, no saved secrets."""
import getpass
import json
import re
import secrets
import sys
import time
from http.client import HTTPSConnection, HTTPException

from select_clips import checked_clip, format_broadcast, records, select, write_item

MODEL = "qwen3.5:4b"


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
            api.call("sendMessage", chat_id=uid, text="Paired for this session. Try /status or /update.")
            return uid
        return None
    if uid != owner:
        return owner
    if text == "/status":
        api.call("sendMessage", chat_id=owner,
                 text="Weekend Update beta online. Synthetic week only. No chat logging.")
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


def main():
    if not sys.stdin.isatty():
        raise SystemExit("Run interactively in an SSH terminal.")
    expected = input("New beta username (without @): ").strip().lstrip("@")
    api = Telegram(getpass.getpass("New beta bot token (hidden): ").strip())
    account = api.call("getMe")
    if not expected or account.get("username", "").lower() != expected.lower():
        raise SystemExit("Username mismatch. Stopping before polling.")
    if api.call("getWebhookInfo").get("url"):
        raise SystemExit("This bot has a webhook. Use a separate new beta bot.")
    code = secrets.token_hex(8)
    print(f"Send this privately to @{account['username']} within five minutes: /pair {code}")
    deadline = time.monotonic() + 300
    owner, offset = None, 0
    while True:
        updates = api.call("getUpdates", offset=offset, timeout=25, allowed_updates=["message"])
        for update in updates:
            offset = update["update_id"] + 1
            if owner is None and time.monotonic() >= deadline:
                raise SystemExit("Pairing expired. Restart to try again.")
            owner = handle(api, update, owner, code)
            if owner is not None and code:
                code = None
                print("Private session paired. Ctrl+C stops the beta.")
        if owner is None and time.monotonic() >= deadline:
            raise SystemExit("Pairing expired. Restart to try again.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Beta stopped.")
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Beta stopped ({type(exc).__name__}). Check token and connection.") from None

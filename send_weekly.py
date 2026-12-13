"""Single private synthetic delivery. Never poll or change Telegram settings."""
import sys

from telegram_beta import check_bot, generate, load_owner


def deliver():
    api, username, owner = load_owner()
    check_bot(api, username)
    report = generate()
    if not report.startswith("Weekend Update\n") or "Synthetic preview" not in report:
        raise ValueError("No synthetic broadcast available")
    if len(report.encode("utf-16-le")) > 8000:
        raise ValueError("Preview too long")
    api.call("sendMessage", chat_id=owner, text=report,
             link_preview_options={"is_disabled": True})


if __name__ == "__main__":
    try:
        deliver()
    except Exception as exc:
        raise SystemExit(f"Weekly delivery failed ({type(exc).__name__}).") from None
    print("Synthetic Weekend Update delivered.", file=sys.stderr)

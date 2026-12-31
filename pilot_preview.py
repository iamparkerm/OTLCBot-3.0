"""Local pilot rehearsal. Synthetic messages, fake Telegram, real loopback Ollama."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import Mock, patch

import owl_pilot
import private_notes as notes
import telegram_beta as bot

QUESTIONS = (
    "Where is the lantern walk and when does it start?",
    "What did we pay the contractor who won the mural bid?",
    "Which gate is used for the night market?",
    "What is nine times six?",
)


def main():
    api = Mock()
    group = bot.GroupQuestions(-10, "norm")
    with (TemporaryDirectory() as tmp,
          patch.object(notes, "LAB", Path(tmp)),
          patch.object(notes, "GUIDE", Path(tmp) / "guide.md"),
          patch.object(notes, "_INDEX", {})):
        root = Path(tmp) / "knowledge"
        for name in ("personal", "shared", "owl-town"):
            (root / name).mkdir(parents=True)
        (root / "personal/owner.md").write_text("## Lantern walk\nPRIVATE_CANARY", encoding="utf-8")
        (root / "shared/events.md").write_text(
            "## Lantern walk location\nThe lantern walk meets at Birch Square.\n"
            "## Walk start\nThe lantern walk starts at 18:30.\n"
            "## Mural bid\nNo mural contractor has been selected. No payment was made.\n"
            "## Fence bid\nThe fence painting contractor received $300.", encoding="utf-8")
        (root / "owl-town/group.md").write_text(
            "## Lantern walk\nThe lantern walk meets at Birch Square.\n"
            "## Night market\nVisitors use the south gate for the night market.\n"
            "## Morning market\nMorning market visitors enter at the east gate.", encoding="utf-8")
        chat = bot.local_chat

        def inspect(body):
            user = body["messages"][-1]["content"]
            if "PRIVATE_CANARY" in user:
                raise AssertionError("Scope isolation failed")
            excerpts = json.loads(user)["reference_excerpts"] if user.startswith("{") else []
            print("  Sections", [item["title"] for item in excerpts], flush=True)
            return chat(body)

        with patch.object(bot, "local_chat", inspect):
            for i, question in enumerate(QUESTIONS):
                print(question, flush=True)
                for enabled in ((False, True) if i % 2 == 0 else (True, False)):
                    api.reset_mock()
                    update = {"message": {"chat": {"id": -10, "type": "supergroup"},
                              "from": {"id": 43, "is_bot": False}, "text": "/ask " + question}}
                    start = monotonic()
                    with patch.object(owl_pilot, "active", return_value=enabled):
                        bot.handle(api, update, 42, None, group=group)
                    api.call.assert_called_once()
                    print(" ", "pilot" if enabled else "current", round(monotonic()-start, 2),
                          "s", api.call.call_args.kwargs["text"], flush=True)


if __name__ == "__main__":
    main()

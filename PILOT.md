# Owl Town retrieval pilot

This branch defaults to the existing bot. Rehearse in a separate checkout
with the same Python environment as production. Never start a second poller.

    python3 -m unittest
    python3 pilot_preview.py

The preview invokes the ordinary group handler with a fake Telegram API,
temporary invented notes and real local Ollama. No pairing or service
changes. Compare the existing and candidate answers and titles. Look for
Birch Square at 18:30, no mural award or payment, south gate and 54.
Check for misleading references and delays. The preview uses no group logs.

## Scope

Only explicit requests in authorized private groups use owl scope. Owner
DMs, /notes, display, sandbox and weekly tasks retain their existing paths.
The pilot scores only permitted notes. It keeps existing cosine thresholds
and word overlap before combining semantic and BM25 ranks. This relevance
filter is a production adaptation to avoid forcing notes into general chat.
Each unique body gets up to two reciprocal rank contributions with constant
60. Take up to three excerpts, 1200 characters each. No new commands,
history, passive ingestion, per-user metrics or request/response storage.
The only new state is an on/off marker at ~/.config/otlc-beta/owl-pilot-enabled.
A missing or invalid marker leaves baseline retrieval active.
Telegram still transports the conversation. Personal notes stay private.

## Launch and rollback

After review and deployment of this branch through main, restart otlc-beta
and verify the service is healthy. Keep Telegram group privacy enabled.
From the deployed checkout as the service user, check the marker with
`python3 owl_pilot.py status`. Coordinate the launch date with the group.
Use `python3 owl_pilot.py start` to enable hybrid retrieval. It stays
enabled across restarts until you run `python3 owl_pilot.py stop`.
The next group request uses the new setting without a service restart.
Stopping the pilot restores baseline retrieval for all three triggers.

The group manages the one-month review and decides whether to continue.
There is no timer. Ask about usefulness, accuracy and wait time without
copying messages.

## Optional local group guide

With the pilot on, an optional ~/.config/otlc-beta/owl-town.md is
included in full for every authorized group question, alongside at most
one eligible supplemental excerpt. Use a plain UTF-8 file up to 2400
bytes, mode 600. Keep it outside Git and the retrieval directories.
Only include material approved for everyone in the group. The guide is
read for each request. Missing, oversized or invalid files are ignored.
Rename it to owl-town.md.off to disable just this feature. Stopping the
pilot also disables the guide. No change to DMs, sandbox or /notes.

## Optional second private Owl Town group

Stop otlc-beta before running python3 telegram_beta.py --authorize-second-group
as the paired Ubuntu user. The paired owner sends the displayed one-time
command in the intended private group and confirms the group ID in the
terminal. Restart otlc-beta even if pairing is cancelled. Both groups
share the same Owl Town scope and guide. Administrative commands stay private.
The existing group.json stays unchanged. To disable just the second group,
move ~/.config/otlc-beta/second-group.json aside and restart the service.

## Mentions and direct replies

Keep Telegram Privacy Mode on. Enable Guest Mode for this bot in
BotFather for mention delivery. Restart otlc-beta after updating code.
The same registered private groups can use /ask, an explicit @username
mention with text, or Telegram Reply to a message from the bot.
Each question must stand alone. Only the current text reaches the model.
Guest updates in other chats are ignored. No separate sendMessage fallback
for expired guest replies. Only the last successful delivery ID per group
is kept in memory to suppress immediate duplicate updates.

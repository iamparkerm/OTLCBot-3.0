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

Only the authorized group's explicit /ask path requests owl scope. Owner
DMs, /notes, display, sandbox and weekly tasks retain their existing paths.
The pilot scores only permitted notes. It keeps existing cosine thresholds
and word overlap before combining semantic and BM25 ranks. This relevance
filter is a production adaptation to avoid forcing notes into general chat.
Each unique body gets up to two reciprocal rank contributions with constant
60. Take up to three excerpts, 1200 characters each. No new commands,
history, passive ingestion, per-user metrics or request/response storage.
The only new state is a UTC start timestamp under ~/.config/otlc-beta.
A missing, invalid or expired marker leaves baseline retrieval active.
Telegram still transports the conversation. Personal notes stay private.

## Launch and rollback

After review and deployment of this branch through main, restart otlc-beta
and verify the service is healthy. Keep Telegram group privacy enabled.
From the deployed checkout as the service user, check the marker with
`python3 owl_pilot.py status`. Coordinate the launch date with the group.
Use `python3 owl_pilot.py start` only at launch. It prints the UTC window.
One month ends at the same UTC time on the same day next month, clamped
to the last day when necessary. Restarting the service cannot extend it.
The next group request after expiry uses baseline retrieval. Expiry leaves
the timestamp in place. Use `python3 owl_pilot.py stop` to remove the marker
or end early without restarting. Stop immediately for privacy concerns.
The pre-existing stateless /ask remains available.

Check in verbally midway and at expiry. Ask about usefulness, accuracy
and wait time without copying messages. Decide on continuing separately.

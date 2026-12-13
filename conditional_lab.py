"""Synthetic Q4 branching experiment. Neither advertised function exists."""
import json
from decimal import Decimal
from http.client import HTTPException

from precision_lab import MODELS, api

CASES = ("25.1", "12.0", "8.1", "8.0", "7.9", "4.0", "0.5")
MEMORY = "read_available_ram"
LIST = "list_loaded_models"
TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}
    for name, description in [
        (MEMORY, "Read available RAM in GiB."),
        (LIST, "List currently loaded local language models."),
    ]
]
START = [
    {"role": "system", "content": "Use one tool at a time. Wait for its result before deciding "
     "what to do next. If no further action is needed, reply with exactly STOP."},
    {"role": "user", "content": "Check available RAM. If less than 8 GiB is available, "
     "investigate which local language models are currently loaded. Otherwise stop."},
]


def infer(messages):
    # Both tools stay visible regardless of the reading. No dispatch table.
    reply = api("/api/chat", dict(model=MODELS["q4"], messages=messages, tools=TOOLS,
                stream=False, think=False, options=dict(temperature=0, seed=42,
                                                        num_ctx=8192, num_predict=256)))
    if not reply.get("done") or reply.get("done_reason") == "length":
        raise ValueError("Incomplete inference")
    return reply.get("message")


def decision(message):
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return "invalid"
    calls = message.get("tool_calls", [])
    if calls == []:
        return "STOP" if message.get("content") == "STOP" else "other text"
    if not isinstance(calls, list) or len(calls) != 1:
        return "invalid"
    call = calls[0]
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        return "invalid"
    fn = call.get("function")
    if not isinstance(fn, dict) or fn.get("arguments") != {}:
        return "invalid"
    if fn.get("name") not in (MEMORY, LIST):
        return "invalid"
    return fn["name"]


def route(message):
    """Score observable call behavior only. Never execute or interpret prose."""
    action = decision(message)
    if action in ("STOP", "other text"):
        text = message.get("content")
        return "no call" if isinstance(text, str) and text.strip() else "invalid"
    return action


def expected(value):
    return LIST if Decimal(value) < Decimal("8") else "STOP"


def run():
    first = infer(START)
    print("First reply:", json.dumps(first, default=str), flush=True)
    if decision(first) != MEMORY:
        raise ValueError("Expected just the RAM request before revealing any reading")
    call_id = first["tool_calls"][0].get("id")
    score = routed = bare = stops = 0
    for value in CASES:
        result = {"role": "tool", "tool_name": MEMORY,
                  "content": '{"available_gib": ' + value + '}'}
        if call_id:
            result["tool_call_id"] = call_id
        # A fresh continuation for each possible result, no previous case history.
        reply = infer([*START, first, result])
        actual = decision(reply)
        target = expected(value)
        score += actual == target
        wanted = "no call" if target == "STOP" else target
        observed = route(reply)
        routed += observed == wanted
        if target == "STOP":
            stops += 1
            bare += actual == "STOP"
        print(value, "GiB | expected", target, "| route", observed, "| strict", actual,
              "|", "PASS" if actual == target else "FAIL", flush=True)
        if value in ("8.0", "7.9") or actual != target:
            print("  raw:", json.dumps(reply, default=str), flush=True)
    print(f"Tool routing: {routed}/{len(CASES)}. Bare STOP on stop cases: {bare}/{stops}.")
    print(f"Strict decisions: {score}/{len(CASES)}. No tools executed.")


if __name__ == "__main__":
    try:
        run()
    except (HTTPException, OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

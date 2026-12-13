"""Synthetic follow-up experiment. No live mode or hardware dispatch."""
import json
from copy import deepcopy
from http.client import HTTPException

from agent_lab import TOOL, SYSTEM, INVESTIGATE, FIXTURES
from precision_lab import api, MODELS

CASES = {"low": ("29.6", "1.0", [18.4, 6.2, 1.8, 3.2]),
         "ample": ("5.7", "24.9", [2.6, 0.8, 0.7, 1.6])}
ARMS = ("models", "memory_consumers")


def offer(arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    tool = deepcopy(TOOL)
    if arm == "memory_consumers":
        fn = tool["function"]
        fn["description"] = fn["description"].split("models:")[0] + "memory_consumers: Process names and RAM use in GiB."
        fn["parameters"]["properties"]["metric"]["enum"] = ["memory", arm]
    return tool


def tool_reply(call, result):
    msg = dict(role="tool", tool_name="read_health", content=json.dumps(result))
    if call.get("id"):
        msg["tool_call_id"] = call["id"]
    return msg


def infer(messages, tool=None):
    body = dict(model=MODELS["q4"], stream=False, think=False, messages=messages,
                options=dict(temperature=0, seed=42, num_ctx=8192, num_predict=512))
    if tool:
        body["tools"] = [tool]
    data = api("/api/chat", body)
    msg = data.get("message")
    if not data.get("done") or data.get("done_reason") == "length" or not isinstance(msg, dict):
        raise ValueError("Incomplete reply")
    if msg.get("role") != "assistant":
        raise ValueError("Invalid role")
    return msg


def trial(case, arm):
    used, available, sizes = CASES[case]
    first = {"id": "call_fixture", "function": {"index": 0, "name": "read_health",
                                                "arguments": {"metric": "memory"}}}
    history = [dict(role="system", content=SYSTEM), dict(role="user", content=INVESTIGATE),
               dict(role="assistant", content="", tool_calls=[first]),
               tool_reply(first, dict(metric="memory", used_gib=used, total_gib="30.6",
                                      estimated_available_gib=available))]
    reply = infer(history, offer(arm))
    calls = reply.get("tool_calls", [])
    if calls != []:
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ValueError("Expected one follow-up")
        call = calls[0]
        fn = call.get("function")
        if (call.get("type", "function") != "function" or not isinstance(fn, dict)
                or fn.get("name") != "read_health" or fn.get("arguments") != {"metric": arm}):
            raise ValueError("Repeated or unsupported request")
        result = dict(metric=arm, reading=FIXTURES["models"])
        if arm == "memory_consumers":
            result = dict(metric=arm, processes=[
                dict(name=n, memory_gib=s) for n, s in zip(["ollama", "python", "webui", "other"], sizes)])
        print("Requested:", arm, "Synthetic result:", json.dumps(result), flush=True)
        reply = infer(history + [reply, tool_reply(call, result)])
    text = reply.get("content")
    if reply.get("tool_calls", []) != [] or not isinstance(text, str) or not text.strip():
        raise ValueError("Missing final answer or extra request")
    print("Answer:", json.dumps(text), flush=True)
    return arm if calls else "stopped"


def run():
    print("Synthetic only. First memory request replayed.")
    rows = []
    for case in CASES:
        for arm in ARMS:
            print("\nAvailable GiB:", CASES[case][1], "| offered:", arm, flush=True)
            try:
                outcome = trial(case, arm)
            except ValueError as exc:
                outcome = f"invalid: {exc}"
            rows.append((case, arm, outcome))
    print("\nRAM | offered | follow-up")
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    try:
        run()
    except (HTTPException, OSError, RuntimeError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

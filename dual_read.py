"""One fixed question, two approved local reads, one final answer."""
import json
from http.client import HTTPException

from multi_lab import DUAL, SYSTEM, normalize
from precision_lab import MODELS, ask
from tool_lab import READERS


def infer(messages, tools):
    data = ask(MODELS["q4"], list(messages), tools=tools)
    if not data.get("done") or data.get("done_reason") == "length":
        raise ValueError("Incomplete reply")
    return data.get("message")


def run():
    print(DUAL[0])
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": DUAL[0]}]
    first = infer(messages, tools=True)
    print("First reply:", json.dumps(first, indent=2, default=str))
    # This exercise has a known answer set. Never infer permission from a valid name.
    if normalize(first, "parameter") != ("memory", "uptime"):
        raise ValueError("Expected exactly memory and uptime")
    calls = first["tool_calls"]
    ids = [call.get("id") for call in calls]
    if any(i is not None for i in ids):
        if not all(isinstance(i, str) and i for i in ids) or ids[0] == ids[1]:
            raise ValueError("Ambiguous call IDs")
    if input("Read uptime and RAM once each and return both to local Qwen? [y/N] ").strip().lower() != "y":
        print("No readings taken.")
        return

    messages.append(first)
    # Preserve request order. Each result names its metric even without an ID.
    for call in calls:
        metric = call["function"]["arguments"]["metric"]
        result = {"metric": metric, "reading": READERS[metric]()}
        reply = {"role": "tool", "tool_name": "read_health", "content": json.dumps(result)}
        if call.get("id"):
            reply["tool_call_id"] = call["id"]
        print("Returning:", json.dumps(reply))
        messages.append(reply)

    final = infer(messages, tools=False)
    if normalize(final, "parameter"):
        raise ValueError("No further calls allowed")
    print("Final answer:", json.dumps(final["content"]))


if __name__ == "__main__":
    try:
        run()
    except (EOFError, HTTPException, OSError, ValueError, RuntimeError, KeyError,
            IndexError, TypeError, OverflowError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

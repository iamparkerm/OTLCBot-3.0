"""One fixed question, two approved local reads, one final answer."""
import argparse
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from http.client import HTTPException

from multi_lab import DUAL, SYSTEM, normalize
from precision_lab import MODELS, ask
from tool_lab import READERS


def infer(messages, tools):
    data = ask(MODELS["q4"], list(messages), tools=tools)
    if not data.get("done") or data.get("done_reason") == "length":
        raise ValueError("Incomplete reply")
    return data.get("message")


def report(readings):
    """Compute from the displayed GiB readings. Never guess an unknown format."""
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?) of ([0-9]+(?:\.[0-9]+)?) GiB in use",
                         readings["memory"])
    if not match:
        raise ValueError("Unexpected memory reading")
    used, total = map(Decimal, match.groups())
    if total <= 0 or used > total:
        raise ValueError("Invalid RAM totals")
    available = total - used
    pct = (100 * available / total).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return (f"Uptime: {readings['uptime']}. RAM available: approximately "
            f"{pct}% ({available} of {total} GiB).")


def run(compare=False):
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
    action = " and return both to local Qwen" if compare else ""
    if input(f"Read uptime and RAM once each{action}? [y/N] ").strip().lower() != "y":
        print("No readings taken.")
        return

    messages.append(first)
    # Preserve request order. Each result names its metric even without an ID.
    readings = {}
    for call in calls:
        metric = call["function"]["arguments"]["metric"]
        result = {"metric": metric, "reading": READERS[metric]()}
        readings[metric] = result["reading"]
        reply = {"role": "tool", "tool_name": "read_health", "content": json.dumps(result)}
        if call.get("id"):
            reply["tool_call_id"] = call["id"]
        print("Tool result:", json.dumps(reply))
        messages.append(reply)

    print("Python report:", report(readings))
    if not compare:
        return
    final = infer(messages, tools=False)
    if normalize(final, "parameter"):
        raise ValueError("No further calls allowed")
    print("Unverified Qwen comparison:", json.dumps(final["content"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="fixed example, no Ollama or reads")
    mode.add_argument("--compare", action="store_true", help="also show unverified Qwen prose")
    args = parser.parse_args()
    try:
        if args.replay:
            print(report({"uptime": "0d 16h 43m", "memory": "5.3 of 30.6 GiB in use"}))
        else:
            run(compare=args.compare)
    except (EOFError, HTTPException, OSError, ValueError, RuntimeError, KeyError,
            IndexError, TypeError, OverflowError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

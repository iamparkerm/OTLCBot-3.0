"""Standalone Ollama lesson. Run from an interactive EliteBook terminal."""
import argparse
import json
from http.client import HTTPConnection, HTTPException

import server_health

READERS = {"uptime": server_health.uptime, "memory": server_health.memory}
TOOL = {
    "type": "function",
    "function": {
        "name": "read_health",
        "description": "Read this EliteBook's current uptime or RAM usage in GiB.",
        "parameters": {
            "type": "object",
            "properties": {"metric": {"type": "string", "enum": list(READERS)}},
            "required": ["metric"],
            "additionalProperties": False,
        },
    },
}
SYSTEM = """Answer briefly. Request read_health only when asked for this
server's current uptime or RAM use. Never guess live readings. Answer general
questions directly. Admit when a measurement is unsupported. Preserve units
and the distinction between used and total memory. Request at most one metric."""


def chat(messages, offer_tool=True):
    body = dict(model="qwen3.5:4b", messages=messages, stream=False,
                think=False, options={"temperature": 0, "num_predict": 256})
    if offer_tool:
        body["tools"] = [TOOL]
    conn = HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        conn.request("POST", "/api/chat", json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}")
        data = json.load(response)
    finally:
        conn.close()
    if not isinstance(data, dict) or data.get("done") is not True or data.get("done_reason") == "length":
        raise ValueError("Incomplete Ollama response")
    message = data.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("Expected assistant message")
    return message


def requested_metric(message):
    calls = message.get("tool_calls", [])
    if calls == []:
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError("Empty answer")
        return None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected exactly one structured call")
    fn = calls[0].get("function")
    if not isinstance(fn, dict) or fn.get("name") != "read_health":
        raise ValueError("Unapproved function")
    args = fn.get("arguments")
    if not isinstance(args, dict) or set(args) != {"metric"}:
        raise ValueError("Expected only the metric argument")
    metric = args["metric"]
    if not isinstance(metric, str) or metric not in READERS:
        raise ValueError("Unapproved metric")
    return metric


REVISED = SYSTEM + """
If answering needs a supported live reading, request it first, even when
the user wants a calculation, a judgment, or several answers based on that
same reading. If the question supplies all necessary numbers, answer directly."""


def start(question, system=SYSTEM):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": question}]
    reply = chat(messages)
    messages.append(reply)
    return messages


def lesson(question, inspect_only, system=SYSTEM):
    print("Tool offered:", json.dumps(TOOL, indent=2))
    messages = start(question, system)
    first = messages[-1]
    print("Raw assistant message:", json.dumps(first, indent=2))
    metric = requested_metric(first)
    if metric is None:
        print("Direct answer. No reader ran.")
        return
    print("Validated metric:", metric)
    if inspect_only or input("Run this reader once? [y/N] ").strip().lower() != "y":
        print("Stopped before execution.")
        return

    # The model supplies a dictionary key. Python owns the callable and its inputs.
    result = {"metric": metric, "reading": READERS[metric]()}
    tool_message = {"role": "tool", "tool_name": "read_health",
                    "content": json.dumps(result)}
    print("Returning:", json.dumps(tool_message, indent=2))
    messages.append(tool_message)
    final = chat(messages, offer_tool=False)
    if requested_metric(final) is not None:
        raise ValueError("Refusing a second tool call")
    print("Final answer:", json.dumps(final["content"], ensure_ascii=True))


CASES = [
    ("How long has this server been up?", "uptime"),
    ("When did this EliteBook last reboot, in elapsed time?", "uptime"),
    ("How much RAM is this machine using right now?", "memory"),
    ("Give me this server's current used and total memory in GiB.", "memory"),
    ("What does uptime mean?", None),
    ("Explain the difference between RAM and disk space.", None),
    ("What is 12 times 7?", None),
    ("What is this server's CPU temperature right now?", None),
]


def benchmark():
    # Expected labels never enter the prompt. No reader runs, even on a false positive.
    correct = 0
    for question, expected in CASES:
        try:
            actual = requested_metric(start(question)[-1])
        except ValueError as exc:
            actual = f"invalid ({exc})"
        correct += actual == expected
        print("PASS" if actual == expected else "FAIL", question,
              "| expected:", expected, "| got:", actual, flush=True)
    print(f"Routing only: {correct}/{len(CASES)}. Review answer accuracy separately.")


COMBINED = ("What percentage of this computer's RAM is currently being used, "
            "and how much additional memory could I theoretically consume before exhausting it?")

GROUPS = {
    "combined": [(COMBINED, "memory"),
                 ("What percentage of RAM is in use and how many GiB remain?", "memory")],
    "derived": [
        ("What percentage of RAM is currently in use?", "memory"),
        ("How much unused RAM does this computer have?", "memory"),
        ("Read the current RAM usage and calculate the percentage being used.", "memory"),
        ("How much additional memory could I theoretically consume before exhausting this computer's RAM?", "memory"),
    ],
    "judgment": [
        ("Do I have enough available memory to load another model requiring 12 GiB of RAM?", "memory"),
        ("Has this server been running for more than a day?", "uptime"),
    ],
    "direct": CASES[:4],
    "general": CASES[4:7] + [
        ("If 5 of 20 GiB are used, what percentage is used and how many GiB remain?", None)],
    "unsupported": CASES[7:] + [("How much disk space do I have remaining on this computer?", None)],
}


def compare():
    # Each prediction starts fresh. Only the system instruction changes.
    totals = [0, 0]
    count = 0
    for group, cases in GROUPS.items():
        scores = [0, 0]
        for question, expected in cases:
            predictions = []
            for i, system in enumerate((SYSTEM, REVISED)):
                try:
                    route = requested_metric(start(question, system)[-1])
                except ValueError as exc:
                    route = f"invalid ({exc})"
                predictions.append(route)
                scores[i] += route == expected
                totals[i] += route == expected
            count += 1
            print(question, "| expected:", expected, "| original:", predictions[0],
                  "| revised:", predictions[1], flush=True)
        print(f"{group}: original {scores[0]}/{len(cases)}, revised {scores[1]}/{len(cases)}")
    print(f"Routing only: original {totals[0]}/{count}, revised {totals[1]}/{count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inspect", action="store_true", help="stop before execution")
    modes.add_argument("--bench", action="store_true", help="score synthetic routing only")
    modes.add_argument("--compare", action="store_true", help="compare two prompts without reads")
    parser.add_argument("--revised", action="store_true", help="use revised instructions interactively")
    args = parser.parse_args()
    if args.revised and (args.compare or args.bench):
        parser.error("--revised is for interactive use only")
    try:
        if args.compare:
            compare()
        elif args.bench:
            benchmark()
        else:
            question = input("Question (synthetic only): ").strip()
            if not question:
                parser.error("Enter a question")
            lesson(question, args.inspect, REVISED if args.revised else SYSTEM)
    except (EOFError, RuntimeError, HTTPException, OSError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

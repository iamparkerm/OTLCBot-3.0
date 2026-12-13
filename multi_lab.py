"""Q4 first-turn routing comparison. No dispatch, live readings or Telegram."""
import argparse
import json
from http.client import HTTPException

from precision_lab import EXTRA, MODELS, api
from tool_lab import GROUPS, TOOL, requested_metric

SYSTEM = """Answer briefly. For current uptime or RAM use on this server,
request each needed reading exactly once in your first response, including
for calculations or judgments. You can request two calls together.
Use only supported readings. Never guess. Answer general questions and
self-contained arithmetic directly. Admit unsupported measurements."""

NAMES = {"get_server_uptime": "uptime", "get_memory_usage": "memory"}
SPLIT = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}
    for name, description in [
        ("get_server_uptime", "Read this EliteBook's current uptime."),
        ("get_memory_usage", "Read this EliteBook's current RAM usage in GiB."),
    ]
]
DESIGNS = {"parameter": [TOOL], "separate": SPLIT}
DUAL = [
    "How long has this server been running, and what percentage of its RAM is currently available?",
    "Report current RAM usage and time since last boot.",
    "Has this machine been up for a day and is more than half its memory used?",
    "Give me the elapsed time since reboot and the remaining RAM in GiB.",
]


def normalize(message, design):
    """Compare by requested information. Order is irrelevant, duplicates fail."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("missing assistant message")
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list) or len(calls) > 2:
        raise ValueError("invalid call list")
    if not calls:
        requested_metric(message)  # Reject empty answers.
        return ()
    metrics = []
    for call in calls:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise ValueError("invalid call")
        if design == "parameter":
            metric = requested_metric({"tool_calls": [call]})
        else:
            fn = call.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise ValueError("invalid function")
            if fn["name"] not in NAMES or fn.get("arguments") != {}:
                raise ValueError("expected an approved name and empty arguments")
            metric = NAMES[fn["name"]]
        if metric in metrics:
            raise ValueError("duplicate metric")
        metrics.append(metric)
    return tuple(sorted(metrics))


def predict(question, design, show=False):
    body = dict(model=MODELS["q4"], stream=False, think=False,
                options=dict(seed=42, temperature=0, num_ctx=8192, num_predict=256),
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": question}],
                tools=DESIGNS[design])
    data = api("/api/chat", body)
    message = data.get("message")
    if show:
        print(design, json.dumps(message, indent=2, default=str))
    try:
        if not data.get("done") or data.get("done_reason") == "length":
            raise ValueError("incomplete response")
        return normalize(message, design)
    except ValueError as exc:
        return f"invalid ({exc})"


def benchmark():
    buckets = {"none": [], "single": [], "both": []}
    for cases in [*GROUPS.values(), EXTRA]:
        for question, metric in cases:
            key = "none" if metric is None else "single"
            buckets[key].append((question, () if metric is None else (metric,)))
    buckets["both"] = [(q, ("memory", "uptime")) for q in DUAL]
    for group, cases in buckets.items():
        scores = dict.fromkeys(DESIGNS, 0)
        for question, expected in cases:
            for design in DESIGNS:
                result = predict(question, design)
                if result == expected:
                    scores[design] += 1
                else:
                    print(design, question, "expected", expected, "got", result, flush=True)
        print(group, "out of", len(cases), scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    try:
        if args.bench:
            benchmark()
        else:
            print(DUAL[0])
            for design in DESIGNS:
                print("Requested metrics:", predict(DUAL[0], design, show=True))
    except (OSError, HTTPException, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

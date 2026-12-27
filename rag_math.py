"""Experiment 23. Fixed synthetic evidence, no index, hardware reads or actions."""
import argparse
from collections import Counter
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from rag_agent import COST, RESERVE
from rag_benchmark import installed, parse_model
from rag_tool import chat

Q, G = "qwen3.5:4b", "gpt-oss:20b"
CASES = {"A": (16, Q), "B": (14, Q), "C": (14, G),
         "D": (15, Q), "E": (4, G), "F": (12, Q)}
ARMS = ("unaided", "first", "optional", "python")
TOOL = {"type": "function", "function": {
    "name": "subtract", "description": "Return x minus y, in GiB.",
    "parameters": {"type": "object", "additionalProperties": False,
                   "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                   "required": ["x", "y"]}}}
BASE = """Use only the provided simulated evidence. Can both benchmark models be
resident while leaving at least the specified reserve available?
Return only one JSON object, no prose. """
FULL = """Include exactly these fields in any order: fits (boolean), x and y
(integer GiB operands you use for x minus y), remaining (signed integer GiB
after loading, before deducting any reserve)."""
PROMPTS = {
    "unaided": BASE + FULL,
    "first": BASE + FULL.replace("in any order", "in the following order").replace(
        "fits (boolean), ", "").rstrip(".") + ", then fits (boolean) last.",
    "optional": BASE + FULL + " You may call subtract once before answering.",
    "python": BASE + 'Only identify the unloaded model. Return one field "unloaded" '
                     'with its exact name. Python handles the calculation and decision.',
}


def evidence(case):
    available, loaded = CASES[case]
    return {"available_GiB": available,
            "basis": "Available after accounting for everything already loaded.",
            "reserve_GiB": RESERVE,
            "benchmark_models": [dict(name=k, loaded=k == loaded, footprint_GiB=v)
                                 for k, v in COST.items()]}


def reference(case):
    available, loaded = CASES[case]
    extra = sum(size for name, size in COST.items() if name != loaded)
    return available, extra, available - extra, available - extra >= RESERVE


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate keys")
    return obj


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("missing text")
    text = raw.strip()
    lines = text.splitlines()
    fenced = len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```"
    if fenced:
        text = "\n".join(lines[1:-1])
    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected object")
    return obj, fenced


def grade(row):
    obj, fenced = parse(row["answer"])
    row["fenced"] = fenced
    a, b, left, fits = reference(row["case"])
    if row["arm"] == "python":
        tag = obj.get("unloaded")
        if set(obj) != {"unloaded"} or not isinstance(tag, str) or tag not in COST:
            raise ValueError("invalid model selection")
        x, y = a, COST[tag]
        remaining, verdict = x-y, x-y >= RESERVE
        row["selected_correct"] = tag != CASES[row["case"]][1]
    else:
        if (set(obj) != {"x", "y", "remaining", "fits"} or type(obj["fits"]) is not bool
                or any(type(obj[k]) is not int for k in ("x", "y", "remaining"))):
            raise ValueError("invalid fields")
        x, y, remaining, verdict = (obj[k] for k in ("x", "y", "remaining", "fits"))
        row["calculation_first"] = list(obj)[-1] == "fits"
    row.update(valid=True, operands=(x, y) == (a, b), arithmetic=x-y == remaining,
               remaining_ok=remaining == left, verdict_ok=verdict == fits,
               consistent=verdict == (remaining >= RESERVE),
               result=[x, y, remaining, verdict])
    row["correct"] = row["operands"] and row["remaining_ok"] and row["verdict_ok"]


def subtract(calls, row):
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("invalid batch")
    call = calls[0]
    fn = call.get("function")
    if (call.get("type", "function") != "function" or not isinstance(fn, dict)
            or fn.get("name") != "subtract"):
        raise ValueError("unsupported tool")
    args = fn.get("arguments")
    if (not isinstance(args, dict) or set(args) != {"x", "y"}
            or any(type(v) is not int or abs(v) > 1000000 for v in args.values())):
        raise ValueError("invalid operands")
    x, y = args["x"], args["y"]
    row.update(tool_args=[x, y], tool_ok=(x, y) == reference(row["case"])[:2])
    reply = dict(role="tool", tool_name="subtract", content=json.dumps({"result": x-y}))
    if call.get("id"):
        reply["tool_call_id"] = call["id"]
    return reply


def trial(model, think, case, arm):
    start = monotonic()
    data = evidence(case)
    row = dict(model=model, think=think, case=case, arm=arm, evidence=data,
               prompt=PROMPTS[arm], turns=[], reference=reference(case))
    messages = [dict(role="system", content=PROMPTS[arm]),
                dict(role="user", content=json.dumps(data))]

    def observe(response, complete):
        row["turns"].append({k: response.get(k) for k in
                             ("done_reason", "prompt_eval_count", "eval_count")})

    stage = "response"
    try:
        for turn in range(2):
            offer = arm == "optional" and turn == 0
            msg = chat(model, think, messages, offer, tools=[TOOL], observe=observe)
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                raise ValueError("invalid assistant")
            calls = msg.get("tool_calls", [])
            if calls == []:
                stage = "format"
                row["answer"] = msg.get("content")
                grade(row)
                break
            stage = "tool"
            row["attempted"] = True
            if not offer:
                raise ValueError("unexpected tool call")
            messages.extend([msg, subtract(calls, row)])
            stage = "response"
    except (HTTPException, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        row.update(error=stage, detail=str(exc)[:160])
    row["seconds"] = round(monotonic()-start, 2)
    return row


def schedule():
    for i, case in enumerate(CASES):
        shift = i % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            yield case, arm


def summary(rows):
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        counts = Counter(k for r in group for k, v in r.items() if v is True)
        fields = ["valid", "operands", "arithmetic", "remaining_ok", "verdict_ok", "correct"]
        if arm == "optional":
            fields += ["attempted", "tool_ok"]
            print("Calculator executed", sum("tool_args" in r for r in group), flush=True)
        if arm == "python":
            fields += ["selected_correct"]
        else:
            fields += ["calculation_first", "consistent", "fenced"]
        print(arm, len(group), " ".join(f"{k}={counts[k]}" for k in fields),
              "errors", dict(Counter(r["error"] for r in group if "error" in r)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("both", "gpt", "qwen"), default="both")
    args = parser.parse_args()
    models = [parse_model(k) for k in (["gpt", "qwen"] if args.model == "both" else [args.model])]
    tags = installed()
    for model, _ in models:
        if model not in tags:
            parser.error(f"Missing installed local model {model}")
    folder = Path(__file__).resolve().parent / "rag-results"
    folder.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", dir=folder, prefix="math-", suffix=".jsonl",
                            encoding="utf-8", delete=False) as report:
        print("Private report:", report.name, flush=True)
        for model, think in models:
            rows = []
            print(model, flush=True)
            for case, arm in schedule():
                row = trial(model, think, case, arm)
                row["digest"] = tags[model]
                print(json.dumps(row), file=report, flush=True)
                rows.append(row)
                print(case, arm, row.get("result", row.get("error")),
                      "tool", row.get("tool_args"), row["seconds"], "s", flush=True)
            print("Summary", model)
            summary(rows)


if __name__ == "__main__":
    main()

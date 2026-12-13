"""Compare installed Qwen variants on loopback. No live readers or Telegram."""
import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from http.client import HTTPConnection, HTTPException

from tool_lab import GROUPS, REVISED, TOOL, requested_metric

MODELS = {"q4": "qwen3.5:4b", "q8": "qwen3.5:4b-q8_0", "bf16": "qwen3.5:4b-bf16"}
EXTRA = [
    ("Is this machine already past 70 percent RAM utilization?", "memory"),
    ("How many minutes have elapsed since this host booted?", "uptime"),
    ("A hypothetical laptop uses 7 of 16 GiB. How many GiB remain?", None),
    ("How much battery charge does this server have left?", None),
]
READINGS = [("5.1", "30.6"), ("7.3", "30.6"), ("13.7", "31.2"),
            ("19.8", "23.5"), ("2.9", "15.7"), ("28.4", "30.6")]


def api(path, body=None):
    conn = HTTPConnection("127.0.0.1", 11434, timeout=240)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}")
        return json.load(response, parse_float=Decimal)
    finally:
        conn.close()


def ask(model, messages, tools=False, schema=None):
    body = dict(model=model, messages=messages, stream=False, think=False,
                options=dict(temperature=0, seed=42, num_ctx=8192, num_predict=256))
    if tools:
        body["tools"] = [TOOL]
    if schema is not None:
        body["format"] = schema
    return api("/api/chat", body)


def prompt(question):
    return [{"role": "system", "content": REVISED}, {"role": "user", "content": question}]


def arithmetic(used, total):
    # Supply the same synthetic tool exchange even if a model missed a routing case.
    messages = prompt("What percentage of RAM is used and how many GiB remain? "
                      'Reply only with JSON {"pct": number, "remaining": number}. '
                      "Round both to one decimal place.")
    messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "read_health", "arguments": {"metric": "memory"}}}]})
    messages.append({"role": "tool", "tool_name": "read_health", "content": json.dumps(
        {"metric": "memory", "reading": f"{used} of {total} GiB in use"})})
    return messages


def grade(answer, used, total):
    u, t = Decimal(used), Decimal(total)
    expected = {"pct": (100*u/t).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP),
                "remaining": t-u}
    try:
        actual = json.loads(answer, parse_float=Decimal, parse_int=Decimal)
    except (ValueError, TypeError):
        return "format"
    if not isinstance(actual, dict) or actual.keys() != expected.keys() or any(
            not isinstance(x, Decimal) or not x.is_finite() for x in actual.values()):
        return "format"
    if actual == expected:
        return "correct"
    print("  expected", str(expected["pct"]), str(expected["remaining"]))
    return "wrong"


def score_response(answer, used, total):
    """Accept one exact Markdown wrapper for offline arithmetic scoring only."""
    lines = answer.strip().splitlines() if isinstance(answer, str) else []
    fenced = len(lines) >= 3 and lines[0] in ("```json", "```") and lines[-1] == "```"
    payload = "\n".join(lines[1:-1]) if fenced else answer
    result = grade(payload, used, total)
    if result == "format":
        return "invalid", "unscored"
    return ("fenced" if fenced else "strict"), result


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"pct": {"type": "number"}, "remaining": {"type": "number"}},
    "required": ["pct", "remaining"],
    "additionalProperties": False,
}


def compare_formats():
    """Same Q4 requests in both arms, except for the native format field."""
    for label, schema in (("prompt", None), ("schema", ANSWER_SCHEMA)):
        strict = correct = usable = 0
        for used, total in READINGS:
            data = ask(MODELS["q4"], arithmetic(used, total), schema=schema)
            answer = data["message"].get("content", "")
            if data.get("done") and data.get("done_reason") != "length":
                form, result = score_response(answer, used, total)
            else:
                form, result = "incomplete", "unscored"
            strict += form == "strict"
            correct += result == "correct"
            usable += form == "strict" and result == "correct"
            print(label, used, "/", total, form, result, ascii(answer)[:180], flush=True)
        n = len(READINGS)
        print(f"{label}: strict {strict}/{n}, arithmetic {correct}/{n}, both {usable}/{n}", flush=True)


def run(model):
    print("\n", model, flush=True)
    warm = ask(model, prompt("Say OK."))
    print(f"Initial load {warm['load_duration']/1e9:.2f}s (may already be loaded)")
    loaded = next((m for m in api("/api/ps")["models"] if m["name"] == model), None)
    if loaded:
        print(f"Ollama size {loaded['size']/2**30:.2f} GiB, VRAM {loaded.get('size_vram', 0)/2**30:.2f} GiB")
    else:
        print("Ollama size unavailable")
    tokens = ns = hits = count = 0
    for group, cases in {**GROUPS, "new": EXTRA}.items():
        score = 0
        for question, expected in cases:
            data = ask(model, prompt(question), tools=True)
            tokens += data["eval_count"]
            ns += data["eval_duration"]
            try:
                if not data.get("done") or data.get("done_reason") == "length":
                    raise ValueError("incomplete")
                actual = requested_metric(data["message"])
            except ValueError:
                actual = "invalid"
            if actual != expected:
                print("  miss", question, "expected", expected, "got", actual)
            score += actual == expected
        print(f"{group}: {score}/{len(cases)}", flush=True)
        hits += score
        count += len(cases)
    results = {"correct": 0, "wrong": 0, "unscored": 0}
    formats = {"strict": 0, "fenced": 0, "invalid": 0}
    for used, total in READINGS:
        data = ask(model, arithmetic(used, total))
        tokens += data["eval_count"]
        ns += data["eval_duration"]
        answer = data["message"].get("content", "")
        if data.get("done") and data.get("done_reason") != "length":
            form, status = score_response(answer, used, total)
        else:
            form, status = "invalid", "unscored"
        formats[form] += 1
        results[status] += 1
        print(used, "/", total, form, status, ascii(answer)[:160], flush=True)
    print(f"{model} routing {hits}/{count}, math {results}, format {formats}, warm generation {tokens*1e9/ns:.2f} tokens/s",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=list(MODELS))
    parser.add_argument("--formats", action="store_true", help="Q4 only: compare prompt vs JSON schema")
    args = parser.parse_args()
    if args.formats and args.variants != list(MODELS) and args.variants != ["q4"]:
        parser.error("--formats uses Q4 only")
    if any(v not in MODELS for v in args.variants):
        parser.error("Choose q4, q8 or bf16")
    try:
        installed = {m["name"] for m in api("/api/tags")["models"]}
        if args.formats:
            if MODELS["q4"] not in installed:
                raise RuntimeError("Q4 is not installed")
            compare_formats()
            raise SystemExit(0)
        for variant in args.variants:
            model = MODELS[variant]
            if model in installed:
                run(model)
            else:
                print("Skipping uninstalled", model)
    except (OSError, HTTPException, ValueError, KeyError, RuntimeError, ZeroDivisionError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None

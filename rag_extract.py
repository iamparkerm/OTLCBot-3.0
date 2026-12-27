"""Experiment 23B. Balanced, independent two-record extraction trials."""
import argparse
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from rag_benchmark import installed, parse_model
from rag_math import Q, G, PROMPTS, evidence, parse
from rag_tool import chat

ARMS = ("anon_false", "anon_word", "real_false", "real_word",
        "footprints", "full_data", "full_goal")
SIMPLE = ('Return only one JSON object, no prose. Only identify the unloaded model. '
          'Return one field "unloaded" with its exact name.')
FALSE = SIMPLE.replace("the unloaded model", "the model where loaded is false")


def fixture(arm, case, reverse):
    # B and C differ only in which model is loaded, with 14 GiB available.
    data = evidence(case)
    records = data["benchmark_models"]
    if arm not in ("full_data", "full_goal"):
        data = {"benchmark_models": records}
    if arm.startswith(("anon_", "real_")):
        for record in records:
            del record["footprint_GiB"]
    if arm.startswith("anon_"):
        for record, alias in zip(records, ("A", "B")):
            record["name"] = alias
    if reverse:
        records.reverse()
    prompt = FALSE if arm.endswith("_false") else SIMPLE
    if arm == "full_goal":
        prompt = PROMPTS["python"]
    return prompt, data


def schedule():
    # Four counterbalanced input configurations per arm, with a rotating start.
    configs = [("B", False), ("C", True), ("C", False), ("B", True)]
    for i, arm in enumerate(ARMS):
        shift = i % len(configs)
        for case, reverse in configs[shift:] + configs[:shift]:
            yield arm, case, reverse


def trial(model, think, arm, case, reverse):
    prompt, data = fixture(arm, case, reverse)
    records = data["benchmark_models"]
    names = [r["name"] for r in records]
    expected, = [r["name"] for r in records if r["loaded"] is False]
    row = dict(model=model, think=think, arm=arm, case=case, reverse=reverse,
               prompt=prompt, evidence=data, expected=expected)
    messages = [dict(role="system", content=prompt), dict(role="user", content=json.dumps(data))]

    def observe(response, complete):
        for key in ("done_reason", "prompt_eval_count", "eval_count"):
            row[key] = response.get(key)

    start = monotonic()
    stage = "response"
    try:
        msg = chat(model, think, messages, False, observe=observe)
        if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("tool_calls", []) != []:
            raise ValueError("unexpected message")
        stage = "format"
        row["answer"] = msg.get("content")
        obj, row["fenced"] = parse(row["answer"])
        if set(obj) != {"unloaded"} or not isinstance(obj["unloaded"], str):
            raise ValueError("expected one unloaded string")
        selected = obj["unloaded"]
        if selected not in names:
            stage = "unknown_name"
            raise ValueError("name absent from evidence")
        row.update(selected=selected, correct=selected == expected,
                   first=selected == names[0], own=selected == model if model in names else None)
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, HTTPException) as exc:
        row.update(error=stage, detail=str(exc)[:160])
    row["seconds"] = round(monotonic()-start, 2)
    return row


def summary(rows):
    print("Picks: B normal/reversed then C normal/reversed. Q=Qwen G=GPT A/B=anonymous -=error")
    print("arm             correct valid first own fenced picks errors")
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        def count(key):
            return sum(r.get(key) is True for r in group)
        valid = sum("selected" in r for r in group)
        own = "-" if arm.startswith("anon_") else str(count("own"))
        errors = ",".join(r["error"] for r in group if "error" in r) or "-"
        codes = {Q: "Q", G: "G", "A": "A", "B": "B"}
        ordered = sorted(group, key=lambda r: (r["case"], r["reverse"]))
        picks = "".join(codes.get(r.get("selected"), "-") for r in ordered)
        print(f"{arm:15} {count('correct')}/4     {valid:2}    {count('first'):2}   {own}    "
              f"{count('fenced'):2}    {picks}  {errors}", flush=True)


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
    with NamedTemporaryFile("w", dir=folder, prefix="extract-", suffix=".jsonl",
                            encoding="utf-8", delete=False) as report:
        print("Private report:", report.name, flush=True)
        for model, think in models:
            rows = []
            for arm, case, reverse in schedule():
                row = trial(model, think, arm, case, reverse)
                row["digest"] = tags[model]
                print(json.dumps(row), file=report, flush=True)
                rows.append(row)
                print(model, len(rows), arm, case, "reverse" if reverse else "normal",
                      "expected", row["expected"], "got", row.get("selected", row.get("error")),
                      row["seconds"], "s", flush=True)
            print("Summary", model)
            summary(rows)


if __name__ == "__main__":
    main()

"""Experiment 22. Compare planning prompts with Experiment 21D tool descriptions."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from http.client import HTTPException
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from time import monotonic

import rag_agent as agent
from rag_benchmark import installed, parse_model

TOOLS = deepcopy(agent.TOOLS)
DESCRIPTIONS = {
    "read_health": "Read simulated system measurements. Use metric='memory' for available RAM in GiB. Use metric='uptime' for system uptime.",
    "read_models": "Check which language models are currently loaded in RAM and how much RAM each model requires in GiB. Returns model names, loaded status and memory footprints. Takes no arguments.",
}
for tool in TOOLS:
    fn = tool["function"]
    if fn["name"] in DESCRIPTIONS:
        fn["description"] = DESCRIPTIONS[fn["name"]]

CHECKS = """
Establish the following facts before answering:
1. Which two language models were benchmarked?
2. How much system RAM is currently available?
3. Which models are already loaded?
4. How much additional RAM would be required?"""
GUIDANCE = """
Use search_knowledge for the benchmark, read_health with metric='memory'
for available RAM and read_models for current residency and footprints."""
GOALS = {"original": agent.GOAL, "checklist": agent.GOAL + CHECKS,
         "explicit": agent.GOAL + CHECKS + GUIDANCE}
FIELDS = ("model_selection", "memory", "residency")


def schedule():
    # Balance position within each case across the three arms.
    arms = list(GOALS)
    for i, case in enumerate(agent.CASES):
        for arm in arms[i:] + arms[:i]:
            yield case, arm


def trial(model, think, case, arm, find=agent.lookup):
    def send(messages, offer):
        turn = 1 + sum(m["role"] == "assistant" for m in messages)
        return agent.chat(model, think, messages, offer, tools=TOOLS,
                          observe=lambda data, ok: agent.trace_response(case, turn, data, ok))

    start = monotonic()
    output = StringIO()
    answer = failure = None
    with redirect_stdout(output):
        try:
            answer, _, _ = agent.investigate(case, send, find, goal=GOALS[arm], trace=True)
        except (ValueError, KeyError, RuntimeError, OSError, HTTPException, sqlite3.Error) as exc:
            failure = type(exc).__name__
    events = [json.loads(line[6:]) for line in output.getvalue().splitlines()
              if line.startswith("TRACE ")]
    summary = events[-1]
    assert summary["event"] == "summary"
    evidence = "".join("1" if summary[key] else "0" for key in FIELDS)
    return dict(model=model, think=think, case=case, arm=arm, evidence=evidence,
                answered=answer is not None, failure=failure, seconds=round(monotonic()-start, 2),
                events=events, answer=answer, reference=agent.reference(case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["gpt", "qwen", "both"], default="gpt")
    args = parser.parse_args()
    models = [parse_model(key) for key in (["gpt", "qwen"] if args.model == "both" else [args.model])]
    tags = installed()
    for model, _ in models:
        if model not in tags and model + ":latest" not in tags:
            parser.error(f"Missing local model {model}")
    folder = Path(__file__).resolve().parent / "rag-results"
    folder.mkdir(exist_ok=True)
    print("Evidence digits = documentation, available RAM, residency. Answers need manual grading.")
    with NamedTemporaryFile("w", encoding="utf-8", dir=folder, prefix="plan-", suffix=".jsonl",
                            delete=False) as report:
        print("Private report:", report.name, flush=True)
        for model, think in models:
            print(model, flush=True)
            for case, arm in schedule():
                row = trial(model, think, case, arm)
                print(json.dumps(row), file=report, flush=True)
                status = "answered" if row["answered"] else "stopped " + row["failure"]
                print(case, arm, row["evidence"], status, row["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()

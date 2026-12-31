"""Experiment 27. Compare evidence selection before any answer generation."""
import argparse
from collections import Counter
from hashlib import sha256
from http.client import HTTPException
from itertools import combinations
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import rag_holdout as h
from rag_math import parse
from rag_tool import chat

SOURCES = ("notes", "memory", "inventory")
ROUTES = {"+".join(subset) or "solve": subset
          for n in range(4) for subset in combinations(SOURCES, n)}
ARMS = ("route", "flags")
COMMON = """Select only evidence needed to answer the question. Do not answer it.
notes: project documents, including which models a named kit requires.
memory: currently available RAM after accounting for everything loaded.
inventory: model names, loaded status and footprints, without kit membership.
Use no external evidence for facts already supplied or ordinary calculations.
Return only JSON."""
DIAGNOSTICS = [
    ("How much RAM is free right now?", "memory"),
    ("Is current available RAM at least 6 GiB?", "memory"),
    ("Which models are loaded at the moment?", "inventory"),
    ("How large is Birch in GiB?", "inventory"),
    ("Which field kit models are already loaded?", "notes+inventory"),
    ("What is the combined footprint of the models required by the field kit?", "notes+inventory"),
    ("Which models does the field kit require, and how much RAM is free now?", "notes+memory"),
    ("Name the field kit models and say whether at least 5 GiB is currently free.", "notes+memory"),
    ("Can Alder and Birch both be resident with 2 GiB free?", "memory+inventory"),
    ("How much RAM is free now and which models are resident?", "memory+inventory"),
]


def cases(data):
    for c in data["cases"]:
        expected = SOURCES if "fixture" in c else ("notes",) if c["targets"] else ()
        yield dict(c, group="v1", expected=expected)
    for i, (question, route) in enumerate(DIAGNOSTICS, 21):
        yield dict(id=i, group="diagnostic", question=question, expected=ROUTES[route],
                   fixture={"available_GiB": 8, "loaded": ["Alder"]})


def contract(arm):
    if arm == "route":
        prompt = 'Return "route" as one of ' + ", ".join(ROUTES) + '. Use solve for no reads.'
        props = {"route": {"type": "string", "enum": list(ROUTES)}}
    else:
        prompt = 'Return notes, memory and inventory as booleans, true only when required.'
        props = {s: {"type": "boolean"} for s in SOURCES}
    return COMMON + "\n" + prompt, dict(type="object", properties=props,
        required=list(props), additionalProperties=False)


def decode(arm, raw):
    obj, fenced = parse(raw)
    if not fenced:
        if arm == "route" and set(obj) == {"route"} and isinstance(obj["route"], str):
            if obj["route"] in ROUTES:
                return ROUTES[obj["route"]]
        if arm == "flags" and set(obj) == set(SOURCES) and all(type(x) is bool for x in obj.values()):
            return tuple(s for s in SOURCES if obj[s])
    raise ValueError("invalid routing response")


def trial(model, think, arm, case, data, find):
    q = case["question"]
    prompt, schema = contract(arm)
    messages = [dict(role="system", content=prompt), dict(role="user", content=q)]
    row = dict(id=case["id"], group=case["group"], arm=arm, expected=case["expected"],
               selected=None, actions=[])
    start = monotonic()
    try:
        msg = chat(model, think, messages, False, schema=schema)
        if msg.get("role") != "assistant" or msg.get("tool_calls"):
            raise ValueError("unexpected assistant response")
        row["raw"] = msg.get("content")
        row["selected"] = decode(arm, row["raw"])
    except (ValueError, RuntimeError, OSError, HTTPException, TypeError, AttributeError, KeyError) as exc:
        row["error"] = str(exc)[:160]
    row["seconds"] = round(monotonic() - start, 3)
    selected = row["selected"] or ()
    row["missed"] = sorted(set(case["expected"]) - set(selected))
    row["extra"] = sorted(set(selected) - set(case["expected"]))
    row["exact"] = row["selected"] == case["expected"]
    session = h.Session(model, think, q, case.get("fixture"), data["model_cost_GiB"], find)
    reads = dict(notes=(h.SEARCH, q), memory=(h.RAM, "memory"), inventory=(h.MODELS, ""))
    for source in selected:
        session.read(*reads[source])
    row.update(actions=session.row["actions"], sections=session.row["sections"])
    return row


def summarize(rows):
    for group in ("v1", "diagnostic"):
        for arm in ARMS:
            subset = [r for r in rows if r["group"] == group and r["arm"] == arm]
            print(group, arm, "exact", sum(r["exact"] for r in subset), "/", len(subset),
                  "invalid", sum(r["selected"] is None for r in subset),
                  "reads", sum(len(r["actions"]) for r in subset),
                  "seconds", round(sum(r["seconds"] for r in subset), 1))
            for key in ("missed", "extra"):
                print(" ", key, dict(Counter(s for r in subset for s in r[key])))
            for r in subset:
                if not r["exact"]:
                    print(" Q", r["id"], "expected", r["expected"], "got", r["selected"], r.get("error", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen", "gpt"], default="qwen")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    data = h.load_fixture()
    model, think = h.parse_model(args.model)
    tags = h.installed()
    embedder = tags.get(h.encoder.MODEL) or tags.get(h.encoder.MODEL + ":latest")
    if not embedder or model not in tags:
        parser.error(f"Check ollama list for {model} and {h.encoder.MODEL}")
    config = dict(model=model, think=think, digest=tags[model], embedder=embedder,
                  fixture=h.DIGEST, runner=sha256(Path(__file__).read_bytes()).hexdigest())
    schedule = [(case, arm) for i, case in enumerate(cases(data))
                for arm in (ARMS[::-1] if i % 2 else ARMS)]
    folder = h.ROOT / "rag-results"
    if folder.is_symlink():
        parser.error("Expected local report folder")
    folder.mkdir(exist_ok=True)
    rows = []
    path = args.resume
    if path:
        if path.is_symlink() or path.resolve().parent != folder.resolve() or not path.match("routes-*.jsonl"):
            parser.error("Expected rag-results/routes-*.jsonl")
        with path.open(encoding="utf-8") as file:
            for i, line in enumerate(file):
                if not line.endswith("\n") or i >= len(schedule):
                    parser.error("Incomplete or oversized report")
                row = json.loads(line)
                case, arm = schedule[i]
                if row["config"] != config or (row["id"], row["arm"]) != (case["id"], arm):
                    parser.error("Changed configuration or unexpected trial")
                rows.append(row)
    if len(rows) == len(schedule):
        return summarize(rows)
    find = h.index(data["sections"])
    report = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
        dir=folder, prefix="routes-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
    with report:
        print("Local report:", report.name, flush=True)
        for case, arm in schedule[len(rows):]:
            row = trial(model, think, arm, case, data, find)
            row["config"] = config
            print(json.dumps(row), file=report, flush=True)
            rows.append(row)
            print(len(rows), "/", len(schedule), arm, case["id"], row["selected"],
                  row.get("error", ""), row["seconds"], "s", flush=True)
    summarize(rows)


if __name__ == "__main__":
    main()

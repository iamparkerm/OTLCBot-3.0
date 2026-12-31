"""Experiment 26. Paired final-turn replay on synthetic v1 questions only."""
import argparse
from collections import Counter
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import rag_holdout as h
from rag_math import parse
from rag_tool import chat

ROOT = Path(__file__).resolve().parent
ARMS = ("A", "B", "C", "D")
PROSE = h.AUTO.replace("Return JSON only. ", "").replace(h.ANSWER,
    "Answer in plain English in at most 30 words. Cite supporting section titles "
    "in brackets. For residency include the verdict and signed GiB remaining.")


def schema(capacity):
    fields = {"answer": {"type": "string", "minLength": 1},
              "citations": {"type": "array", "items": {"type": "string"}}}
    if capacity:
        fields.update(fits={"type": "boolean"}, remaining={"type": "integer"})
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def snapshot(case, data, find):
    """Replay a fixed read plan, never a model's earlier answer or hidden thinking."""
    q = case["question"]
    session = h.Session(None, None, q, case.get("fixture"), data["model_cost_GiB"], find)
    turns = [dict(role="user", content=q)]
    reads = []
    if case["targets"]:
        reads.append((h.SEARCH, {"query": q}, q))
    if "fixture" in case:
        reads.extend([(h.RAM, {"metric": "memory"}, "memory"), (h.MODELS, {}, "")])
    for i, (name, args, arg) in enumerate(reads):
        result = session.read(name, arg)
        call = dict(id=f"call_{i}", type="function",
                    function=dict(index=0, name=name, arguments=args))
        turns.append(dict(role="assistant", content="", tool_calls=[call]))
        turns.append(dict(role="tool", tool_name=name, tool_call_id=call["id"],
                          content=json.dumps(result)))
    return turns, session.row["sections"]


def assess(row, case, msg):
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        raise ValueError("Missing assistant response")
    raw = msg.get("content")
    if isinstance(raw, str):
        row["raw"] = raw
    if msg.get("tool_calls", []) != []:
        row["outcome"] = "extra_call"
        return
    if not isinstance(raw, str) or not raw.strip():
        row["outcome"] = "empty"
        return
    # Keep prose and malformed responses available for human grading.
    row["review"] = raw.strip()
    try:
        obj, fenced = parse(raw)
    except ValueError:
        row["outcome"] = "prose" if row["arm"] == "B" else "non_json"
        return
    row["object"] = True
    row["fenced"] = fenced
    capacity = "fixture" in case
    answer, refs = obj.get("answer"), obj.get("citations")
    if isinstance(answer, str) and answer.strip() and not (set(obj)-set(schema(capacity)["required"])):
        row["review"] = answer.strip()
    valid = (set(obj) == set(schema(capacity)["required"])
             and isinstance(answer, str) and bool(answer.strip())
             and isinstance(refs, list) and all(isinstance(r, str) for r in refs))
    if capacity:
        valid = valid and type(obj.get("fits")) is bool and type(obj.get("remaining")) is int
    if not valid:
        row["outcome"] = "wrong_fields"
        return
    row["usable"] = True
    row["strict"] = not fenced
    row["outcome"] = "fenced" if fenced else "json"
    row["cited"] = (set(case["targets"]) <= set(refs) <= set(row["titles"]))
    if capacity:
        row["ram_ok"] = [obj["fits"], obj["remaining"]] == case["key"]


def trial(model, think, case, arm, turns, titles):
    messages = [dict(role="system", content=PROSE if arm == "B" else h.AUTO), *turns]
    row = dict(model=model, think=think, arm=arm, id=case["id"], titles=titles,
               covered=set(case["targets"]) <= set(titles),
               snapshot=sha256(json.dumps(turns).encode()).hexdigest())
    def observe(data, complete):
        for k in ("done_reason", "prompt_eval_count", "eval_count"):
            row[k] = data.get(k)

    start = monotonic()
    try:
        msg = chat(model, think, messages, arm in ("A", "B"), tools=h.TOOLS,
                   schema=schema("fixture" in case) if arm == "D" else None, observe=observe)
        assess(row, case, msg)
    except (RuntimeError, OSError, HTTPException, ValueError, TypeError, KeyError) as exc:
        row["outcome"] = "incomplete" if row.get("done_reason") == "length" else "error"
        row["detail"] = str(exc)[:150]
    row["seconds"] = round(monotonic() - start, 2)
    return row


def summarize(rows):
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        if not group:
            continue
        statistics = Counter(k for r in group for k,v in r.items() if v is True)
        counts = dict(Counter(r["outcome"] for r in group))
        print(arm, "n", len(group), "reviewable", sum("review" in r for r in group),
              "strict", statistics["strict"], "usable", statistics["usable"],
              "json_cited", statistics["cited"], "ram_fields_ok", statistics["ram_ok"],
              "seconds", round(sum(r["seconds"] for r in group), 1), counts)
        if "substance" in group[0]:
            print("  substance", statistics["substance"], "strict_and_correct",
                  sum(r["substance"] and r.get("strict", False) and r.get("cited", False)
                      and r.get("ram_ok", True) for r in group))
    print("Missing reference sections on questions", sorted({r["id"] for r in rows if not r["covered"]}))


def review(rows, cases, rejected):
    pairs = sorted({(r["id"], r["review"]) for r in rows if "review" in r})
    ids = {p: i for i,p in enumerate(pairs, 1)}
    if rejected is None:
        for case in cases:
            print(f"Q{case['id']} {case['question']}")
            for (qid, answer), number in ids.items():
                if qid == case["id"]:
                    print(number, json.dumps(answer, ensure_ascii=False))
        return
    if not rejected <= set(ids.values()):
        raise ValueError("Unknown review number")
    for r in rows:
        r["substance"] = "review" in r and ids[r["id"],r["review"]] not in rejected
    summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen","gpt"], default="qwen")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--review", type=Path)
    parser.add_argument("--reject", help="With --review, rejected answer numbers separated by commas, or none")
    args = parser.parse_args()
    data = h.load_fixture()
    cases = data["cases"]
    directory = ROOT / "rag-results"
    if directory.is_symlink():
        parser.error("Expected a local report folder")
    rows, done = [], set()
    path = args.review or args.resume
    if path:
        if path.is_symlink() or path.resolve().parent != directory.resolve() or not path.match("formats-*.jsonl"):
            parser.error("Expected rag-results/formats-*.jsonl")
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.endswith("\n"):
                    parser.error("Incomplete report line")
                row = json.loads(line)
                key = (row["id"], row["arm"])
                if key in done or row["fixture"] != h.DIGEST:
                    parser.error("Unexpected report or duplicate trial")
                done.add(key)
                rows.append(row)
    if args.review:
        reject = None
        if args.reject:
            reject = set() if args.reject == "none" else {int(x) for x in args.reject.split(",")}
        return review(rows, cases, reject)
    if args.reject:
        parser.error("--reject requires --review")

    model, think = h.parse_model(args.model)
    tags = h.installed()
    embedder = tags.get(h.encoder.MODEL) or tags.get(h.encoder.MODEL+":latest")
    if not embedder or model not in tags:
        parser.error(f"Check ollama list for {model} and {h.encoder.MODEL}")
    if any(r["model"] != model or r["digest"] != tags[model] or r["embedder"] != embedder for r in rows):
        parser.error("Model or embedder changed")
    find = h.index(data["sections"])
    snapshots = {c["id"]: snapshot(c, data, find) for c in cases}
    for r in rows:
        turns, _ = snapshots[r["id"]]
        if sha256(json.dumps(turns).encode()).hexdigest() != r["snapshot"]:
            parser.error("Retrieval changed. Cannot resume this paired comparison.")
    directory.mkdir(exist_ok=True)
    file = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
        dir=directory, prefix="formats-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
    with file:
        print("Local report:", file.name, flush=True)
        for i, case in enumerate(cases):
            shift = i % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                if (case["id"], arm) in done:
                    continue
                r = trial(model, think, case, arm, *snapshots[case["id"]])
                r.update(fixture=h.DIGEST, digest=tags[model], embedder=embedder)
                print(json.dumps(r), file=file, flush=True)
                rows.append(r)
                print(len(rows), model, case["id"], arm, r["outcome"], r["seconds"], "s", flush=True)
    summarize(rows)
    print("Offline review: python3 rag_formats.py --review rag-results/" + Path(file.name).name)


if __name__ == "__main__":
    main()

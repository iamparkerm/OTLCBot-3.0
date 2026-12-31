"""Experiment 28. One frozen Python-managed workflow on synthetic v2 data."""
import argparse
from collections import Counter
from hashlib import sha1, sha256
from http.client import HTTPException
import json
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile
from time import monotonic

import rag_holdout as h
from rag_formats import schema
from rag_math import parse
from rag_tool import chat

BLOB = "dc6d8d266f271afbec3ce62894c24924b756337f"
CAPACITY = re.compile(r"\b(?:GiB|GB|RAM|memory|reserves?|fits?|free|spaces?)\b", re.I)
MODEL = re.compile(r"\b(?:models?|loaded|loading|loads?|residents?|residency|running|runs?|kits?|both|together)\b", re.I)
ANSWER = h.SAFE + """Answer briefly. Ignore irrelevant notes. If the question
is self-contained use its facts alone and cite nothing. Otherwise cite exact
supporting section titles from the notes. Correct unsupported premises and
say when evidence is insufficient. Return answer and citations."""
EXTRACT = h.EXTRACT + " If names are uncertain return empty lists."
ARRAY = {"type": "array", "items": {"type": "string"}}
NAMES = dict(type="object", properties=dict(models=ARRAY, citations=ARRAY),
             required=["models", "citations"], additionalProperties=False)


def fixture():
    raw = (h.ROOT / "evaluation" / "holdout_v2.json").read_bytes().replace(b"\r\n", b"\n")
    if sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != BLOB:
        raise ValueError("Expected the original v2 fixture from 29899d7")
    return json.loads(raw)


def capacity(q):
    return bool(CAPACITY.search(q) and MODEL.search(q))


def generate(session):
    q = session.question
    hardware = capacity(q)
    session.row["stage"] = "search"
    notes = session.read(h.SEARCH, q)
    if hardware:
        session.row["stage"] = "measure"
        session.read(h.RAM, "memory")
        session.read(h.MODELS, "")
    session.row["stage"] = "extract" if hardware else "answer"
    messages = [dict(role="system", content=EXTRACT if hardware else ANSWER),
                dict(role="user", content=json.dumps(dict(question=q, notes=notes)))]
    spec = NAMES if hardware else schema(False)
    msg = chat(session.model, session.think, messages, False, schema=spec)
    if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("tool_calls"):
        raise ValueError("unexpected response")
    session.row["raw"] = msg.get("content")
    obj, fenced = parse(session.row["raw"])
    if fenced or set(obj) != set(spec["required"]):
        raise ValueError("wrong fields or fenced JSON")
    for key in ("citations", "models") if hardware else ("citations",):
        if not isinstance(obj[key], list) or not all(isinstance(s, str) and s.strip() for s in obj[key]):
            raise ValueError("invalid " + key)
    if hardware:
        if len(re.findall(r"\b\d+\s*GiB\b", q, re.I)) != 1 or re.search(r"[.+-]\d+\s*GiB\b", q, re.I):
            raise ValueError("expected one unsigned integer GiB reserve")
        return session.decide(obj, False)
    if not isinstance(obj["answer"], str) or not obj["answer"].strip():
        raise ValueError("empty answer")
    return obj


def trial(case, costs, find, model, think):
    session = h.Session(model, think, case["question"], case.get("fixture"), costs, find)
    row = session.row
    start = monotonic()
    try:
        row["output"] = generate(session)
    except (ValueError, TypeError, RuntimeError, OSError, HTTPException, KeyError, SystemExit) as exc:
        # The shared embedding helper reports transport errors via SystemExit.
        row["error"] = str(exc)[:180]
    row["seconds"] = round(monotonic() - start, 3)
    row["id"] = case["id"]
    row.pop("calls")
    return row


def grade(row, case):
    h.grade(row, case)
    needed = {h.SEARCH} if case["targets"] else set()
    if case["kind"] == "agent":
        needed.update(("memory", h.MODELS))
    row["extra"] = sorted(set(row["actions"]) - needed)
    row["missed"] = sorted(needed - set(row["actions"]))
    row["missing_titles"] = sorted(set(case["targets"]) - set(row["sections"]))
    row["eligible"] = (row["answered"] and row["coverage"] and row["cited"]
                       and row.get("ram_ok", True) and not row["missed"])


def review(rows, cases, reject):
    if len(rows) != len(cases):
        raise ValueError("Incomplete run. Resume before review.")
    if reject is None:
        for row, case in zip(rows, cases):
            print("Q", case["id"], case["question"])
            print(json.dumps(row.get("output", {}).get("answer"), ensure_ascii=False))
        return
    rejected = set() if reject == "none" else {int(i) for i in reject.split(",")}
    if not rejected <= {c["id"] for c in cases}:
        raise ValueError("Use question numbers from this report")
    times = [r["seconds"] for r in rows]
    for row, case in zip(rows, cases):
        grade(row, case)
        row["substance"] = row["answered"] and row["id"] not in rejected
        row["passed"] = row["eligible"] and row["substance"]
        row["kind"] = case["kind"]
        if not row["passed"]:
            print("Q", row["id"], row.get("error", ""), "missing", row["missed"],
                  row["missing_titles"], "cited", row["cited"], "substance", row["substance"],
                  "ram_ok", row.get("ram_ok", "-"))
    for field in ("missed", "extra", "missing_titles"):
        print(field, dict(Counter(s for row in rows for s in row[field])))
    for kind in ["all", *dict.fromkeys(c["kind"] for c in cases)]:
        group = [r for r in rows if kind == "all" or r["kind"] == kind]
        print(kind, "n", len(group), *(f"{k}={sum(r[k] for r in group)}" for k in
              ("action_ok", "coverage", "answered", "cited", "substance", "passed")))
    print("seconds", round(sum(times), 2), "median", round(median(times), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--review", type=Path)
    parser.add_argument("--reject", help="With --review, comma-separated question IDs or none")
    args = parser.parse_args()
    if args.reject is not None and not args.review:
        parser.error("--reject requires --review")
    data = fixture()
    cases = data["cases"]
    folder = h.ROOT / "rag-results"
    if folder.is_symlink():
        parser.error("Expected local report folder")
    path = args.resume or args.review
    rows = []
    if path:
        if path.is_symlink() or path.resolve().parent != folder.resolve() or not path.match("managed-*.jsonl"):
            parser.error("Expected rag-results/managed-*.jsonl")
        with path.open(encoding="utf-8") as file:
            for i, line in enumerate(file):
                if not line.endswith("\n") or i >= len(cases):
                    parser.error("Incomplete line or unexpected trial")
                row = json.loads(line)
                if row["id"] != cases[i]["id"] or row["config"]["blob"] != BLOB:
                    parser.error("Unexpected report order or fixture")
                rows.append(row)
    if args.review:
        return review(rows, cases, args.reject)
    if len(rows) < len(cases):
        model, think = h.parse_model("qwen")
        tags = h.installed()
        embedder = tags.get(h.encoder.MODEL) or tags.get(h.encoder.MODEL + ":latest")
        if not embedder or model not in tags:
            parser.error(f"Check ollama list for {model} and {h.encoder.MODEL}")
        config = dict(blob=BLOB, digest=tags[model], embedder=embedder,
                      runner=sha256(Path(__file__).read_bytes()).hexdigest())
        if any(row["config"] != config for row in rows):
            parser.error("Runner, model or embedder changed")
        find = h.index(data["sections"])
        folder.mkdir(exist_ok=True)
        report = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
            dir=folder, prefix="managed-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
        with report:
            path = Path(report.name)
            print("Local report:", path, flush=True)
            for case in cases[len(rows):]:
                row = trial(case, data["model_cost_GiB"], find, model, think)
                row["config"] = config
                print(json.dumps(row), file=report, flush=True)
                rows.append(row)
                print("Q", row["id"], row["seconds"], "s", row.get("error", ""), flush=True)
    print("Offline review: python3 rag_managed.py --review rag-results/" + path.name)
    review(rows, cases, None)


if __name__ == "__main__":
    main()

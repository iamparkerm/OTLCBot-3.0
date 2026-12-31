"""Experiment 29. Paired extraction tests on fixed synthetic notes."""
import argparse
from collections import Counter
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import rag_managed as m

ARMS = "ABCD"
SHORT = """Copy the model names required by the requested bundle from the notes.
Return JSON with models (exact names) and citations (exact supporting note titles).
If the notes do not establish a unique complete list, return two empty arrays."""
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")


def cases():
    data = m.fixture()
    for case in data["cases"][-4:]:
        titles = ("Canoe", "Swap", "Trail bundle") if case["id"] <= 18 else (
            "Bags", "Canoe", "Trail bundle")
        yield dict(id=case["id"], group="replay", question=case["question"],
                   notes={t: data["sections"][t] for t in titles},
                   inventory=sorted(data["model_cost_GiB"]), models=["Reed", "Pine"],
                   citations=["Trail bundle"])
    # Same inventory and question in each supported/unsupported pair.
    pairs = [
        ("Ridge", "The Ridge bundle requires Flint and Ash.", None),
        ("Harbor", "Harbor uses the models Moss and Flint.",
         "Harbor uses two models. Their names have yet to be announced."),
        ("Valley", "Only Ash and Moss are required for Valley.",
         "Valley will use either Ash and Moss or Ash and Flint. The choice is pending."),
        ("Summit", "Summit needs Flint and Ash.",
         "Summit requires exactly two models. One is Flint. The other is undecided."),
    ]
    keys = [["Flint", "Ash"], ["Moss", "Flint"], ["Ash", "Moss"], ["Flint", "Ash"]]
    for missing in (False, True):
        for i, (name, supported, uncertain) in enumerate(pairs):
            notes = {"Depot": "The Depot bundle uses Moss and Ash.",
                     "Returns": "All cases must be returned by Friday."}
            body = uncertain if missing else supported
            if body:
                notes[name] = body
                if i % 2:
                    notes = dict(reversed(list(notes.items())))
            yield dict(id=21 + i + 4 * missing, group="uncertain" if missing else "new",
                       question=f"Can both models in the {name} bundle run with 3 GiB free?",
                       notes=notes, inventory=["Ash", "Flint", "Moss"],
                       models=[] if missing else keys[i], citations=[] if missing else [name])


def messages(case, arm):
    payload = dict(question=case["question"], notes=case["notes"])
    if arm in "CD":
        payload["inventory_names"] = case["inventory"]
    return [dict(role="system", content=m.EXTRACT if arm in "AC" else SHORT),
            dict(role="user", content=json.dumps(payload))]


def score(raw, case):
    obj, fenced = m.parse(raw)
    if fenced or set(obj) != {"models", "citations"}:
        raise ValueError("invalid format")
    for values in obj.values():
        if not isinstance(values, list) or not all(isinstance(x, str) and x.strip() for x in values):
            raise ValueError("invalid list")
    names = sorted(obj["models"]) == sorted(case["models"])
    titles = sorted(obj["citations"]) == sorted(case["citations"])
    return dict(names=names, titles=titles, passed=names and titles,
                empty=not obj["models"] and not obj["citations"],
                guessed=not case["models"] and bool(obj["models"]),
                unknown=bool(set(obj["models"]) - set(case["inventory"])))


def trial(case, arm, model, think):
    row = dict(id=case["id"], group=case["group"], arm=arm)
    start = monotonic()
    try:
        msg = m.chat(model, think, messages(case, arm), False, schema=m.NAMES)
        if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("tool_calls"):
            raise ValueError("unexpected response")
        row["raw"] = msg.get("content")
        row.update(score(row["raw"], case))
    except (ValueError, TypeError, RuntimeError, OSError, HTTPException, KeyError) as exc:
        row["error"] = str(exc)[:160]
    row["seconds"] = round(monotonic() - start, 3)
    return row


def summarize(rows):
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        print(arm, "seconds", round(sum(r["seconds"] for r in selected), 2))
        for group in ("replay", "new", "uncertain"):
            subset = [r for r in selected if r["group"] == group]
            counts = Counter(k for r in subset for k, v in r.items() if v is True)
            print(" ", group, "n", len(subset),
                  *(f"{k}={counts[k]}" for k in ("names", "titles", "passed", "empty", "guessed", "unknown")),
                  "errors", sum("error" in r for r in subset))
        print("  failed IDs", [r["id"] for r in selected if not r.get("passed")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--review", type=Path)
    args = parser.parse_args()
    items = list(cases())
    schedule = [(c, arm) for i, c in enumerate(items) for arm in ORDERS[i % 4]]
    run = sha256(Path(__file__).read_bytes() + json.dumps(
        [items, m.EXTRACT, m.NAMES]).encode()).hexdigest()
    folder = m.h.ROOT / "rag-results"
    if folder.is_symlink():
        parser.error("Expected local report directory")
    path = args.resume or args.review
    rows = []
    if path:
        if path.is_symlink() or path.resolve().parent != folder.resolve() or not path.match("names-*.jsonl"):
            parser.error("Expected rag-results/names-*.jsonl")
        with path.open(encoding="utf-8") as file:
            for i, line in enumerate(file):
                if not line.endswith("\n") or i >= len(schedule):
                    parser.error("Incomplete line or oversized report")
                row = json.loads(line)
                case, arm = schedule[i]
                if row["run"] != run or (row["id"], row["arm"]) != (case["id"], arm):
                    parser.error("Unexpected run or trial order")
                rows.append(row)
    if args.review or len(rows) == len(schedule):
        if args.review:
            for r in rows:
                if not r.get("passed"):
                    print(r["id"], r["arm"], r.get("error", ""), r.get("raw"))
        return summarize(rows)
    model, think = m.h.parse_model("qwen")
    digest = m.h.installed().get(model)
    if not digest or any(r["digest"] != digest for r in rows):
        parser.error(f"Missing or changed model: {model}")
    folder.mkdir(exist_ok=True)
    report = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
        dir=folder, prefix="names-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
    with report:
        print("Local report:", report.name, flush=True)
        for case, arm in schedule[len(rows):]:
            row = trial(case, arm, model, think)
            row.update(run=run, digest=digest)
            print(json.dumps(row), file=report, flush=True)
            rows.append(row)
            print(len(rows), "/", len(schedule), case["id"], arm, row["seconds"],
                  "s", row.get("error", ""), flush=True)
    summarize(rows)
    print("Offline review: python3 rag_names.py --review rag-results/" + Path(report.name).name)


if __name__ == "__main__":
    main()

"""Experiment 30. Repeat the seen v2 set with Experiment 29 prompt B."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import rag_managed as m
from rag_names import SHORT


def trial(*args):
    # Single-threaded CLI. Preserve Experiment 28's source and report fingerprint.
    original = m.EXTRACT
    try:
        m.EXTRACT = SHORT
        return m.trial(*args)
    finally:
        m.EXTRACT = original


def read_report(path, folder, prefix, cases):
    if path.is_symlink() or path.resolve().parent != folder.resolve() or not path.match(prefix + "-*.jsonl"):
        raise ValueError(f"Expected rag-results/{prefix}-*.jsonl")
    rows = []
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i >= len(cases) or not line.endswith("\n"):
                raise ValueError("Incomplete or oversized report")
            row = json.loads(line)
            if row["id"] != cases[i]["id"] or row["config"]["blob"] != m.BLOB:
                raise ValueError("Unexpected case order or fixture")
            rows.append(row)
    return rows


def compare(old, rows, cases):
    pairs = list(zip(old, rows, cases, strict=True))
    for field in ("actions", "sections"):
        print("Changed", field, [c["id"] for a, b, c in pairs if a[field] != b[field]])
    print("Changed non-capacity outputs", [c["id"] for a, b, c in pairs
          if c["kind"] != "agent" and a.get("output") != b.get("output")])
    for a, b, c in pairs:
        if c["kind"] == "agent":
            print("Q", c["id"], "models", b.get("extraction", {}).get("models"),
                  "decision", b.get("output"), b.get("error", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path,
                        default=m.h.ROOT / "rag-results" / "managed-5zxa2dzc.jsonl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--review", type=Path)
    parser.add_argument("--reject", help="With --review, rejected question IDs separated by commas, or none")
    args = parser.parse_args()
    if args.reject is not None and not args.review:
        parser.error("--reject requires --review")
    data = m.fixture()
    cases = data["cases"]
    folder = m.h.ROOT / "rag-results"
    if folder.is_symlink():
        parser.error("Expected local results folder")
    if not args.baseline.is_file():
        parser.error("Provide the original Experiment 28 report using --baseline rag-results/managed-....jsonl")
    old = read_report(args.baseline, folder, "managed", cases)
    model, think = m.h.parse_model("qwen")
    if len(old) != len(cases) or any(r["config"] != old[0]["config"] or
            (r["model"], r["think"]) != (model, think) for r in old):
        parser.error("Expected one complete Experiment 28 Qwen report")
    config = dict(old[0]["config"], experiment=30,
                  baseline=sha256(args.baseline.read_bytes()).hexdigest(),
                  repeat=sha256(Path(__file__).read_bytes() + Path(m.__file__).read_bytes()
                                + SHORT.encode()).hexdigest())
    path = args.resume or args.review
    rows = read_report(path, folder, "repeat", cases) if path else []
    if any(r["config"] != config for r in rows):
        parser.error("Changed baseline, runner or prompt")
    if args.review and len(rows) != len(cases):
        parser.error("Use --resume for an incomplete report")
    if len(rows) < len(cases):
        tags = m.h.installed()
        embedder = tags.get(m.h.encoder.MODEL) or tags.get(m.h.encoder.MODEL + ":latest")
        if not embedder or tags.get(model) != config["digest"] or embedder != config["embedder"]:
            parser.error("Model or embedder missing or different from Experiment 28")
        find = m.h.index(data["sections"])
        report = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
            dir=folder, prefix="repeat-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
        with report:
            path = Path(report.name)
            print("Local report:", path, flush=True)
            for case in cases[len(rows):]:
                row = trial(case, data["model_cost_GiB"], find, model, think)
                row["config"] = config
                print(json.dumps(row), file=report, flush=True)
                rows.append(row)
                print("Q", row["id"], row["seconds"], "s", row.get("error", ""), flush=True)
    print("Offline review: python3 rag_repeat.py --review rag-results/" + path.name
          + " --baseline rag-results/" + args.baseline.name)
    m.review(rows, cases, args.reject)
    compare(old, rows, cases)


if __name__ == "__main__":
    main()

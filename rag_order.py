"""Experiment 34. Hold evidence fixed and move competing passages."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import rag_managed as m
import rag_scale as scale

ORDERS = ("ABC", "BCA", "CAB", "ACB", "CBA", "BAC")


def schedule(data, source):
    notes, _ = scale.corpus(data["sections"], 2000)
    text = "".join(f"## {t}\n{b}\n\n" for t, b in notes.items())
    if (source["arm"] != "C" or source["fixture"] != m.BLOB or source["size"] != 2000
            or source["corpus"] != sha256(text.encode()).hexdigest()):
        raise ValueError("Expected Experiment 33 hybrid results on the original corpus")
    results = source["results"]
    if [r["id"] for r in results] != [c["id"] for c in data["cases"]]:
        raise ValueError("Incomplete or reordered source report")
    jobs = []
    for case, result in zip(data["cases"], results):
        if case["kind"] not in ("lookup", "premise", "combine"):
            continue
        titles = result["titles"]
        if (len(titles) != 3 or not set(case["targets"]) < set(titles)
                or not set(titles) <= notes.keys() or len({notes[t] for t in titles}) != 3
                or m.capacity(case["question"])):
            raise ValueError(f"Invalid three-passage comparison for Q{case['id']}")
        target = [t for t in titles if t in case["targets"]]
        other = [t for t in titles if t not in case["targets"]]
        variants = dict(A=target, B=target + other, C=other + target)
        for arm in ORDERS[(len(jobs) // 3) % len(ORDERS)]:
            jobs.append((case, arm, {t: notes[t] for t in variants[arm]}))
    return jobs


def review(rows, jobs, reject):
    if len(rows) != len(jobs):
        raise ValueError("Incomplete report. Use --resume.")
    questions = {c["id"]: c["question"] for c, _, _ in jobs}
    pairs = {}
    for row, (case, _, _) in zip(rows, jobs):
        m.grade(row, case)
        if row["answered"]:
            pairs[row["id"], row["arm"]] = (row["id"], row["output"]["answer"].strip())
    codes = {pair: i for i, pair in enumerate(sorted(set(pairs.values())), 1)}
    if reject is None:
        for q, question in questions.items():
            print(f"Q{q} {question}")
            for (qid, answer), code in codes.items():
                if qid == q:
                    print(code, json.dumps(answer, ensure_ascii=False))
        return
    rejected = set() if reject == "none" else {int(x) for x in reject.split(",")}
    if not rejected <= set(codes.values()):
        raise ValueError("Reject answer numbers, not question IDs")
    for row, (case, arm, _) in zip(rows, jobs):
        row["substance"] = row["answered"] and codes[pairs[row["id"], arm]] not in rejected
        row["exact_titles"] = row["cited"] and set(row["output"]["citations"]) == set(case["targets"])
        row["passed"] = row["substance"] and row["exact_titles"]
    for arm in "ABC":
        group = [r for r in rows if r["arm"] == arm]
        print(arm, "n", len(group), *(f"{k}={sum(r[k] for r in group)}"
              for k in ("answered", "substance", "exact_titles", "passed")),
              "seconds", round(sum(r["seconds"] for r in group), 2),
              "failed", [r["id"] for r in group if not r["passed"]])
    for field in ("substance", "passed"):
        ok = {a: {r["id"] for r in rows if r["arm"] == a and r[field]} for a in "ABC"}
        for a, b in ("AB", "BC", "AC"):
            print(field, a, "to", b, "gained", sorted(ok[b]-ok[a]), "lost", sorted(ok[a]-ok[b]))
    print("Answer numbers by question in A B C order (- means no answer)")
    for q in questions:
        print(q, *(codes.get(pairs.get((q, a)), "-") for a in "ABC"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=m.h.ROOT / "rag-results" / "hybrid-a8in801s.jsonl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--review", type=Path)
    parser.add_argument("--reject", help="With --review, comma-separated answer numbers or none")
    args = parser.parse_args()
    if args.reject is not None and not args.review:
        parser.error("--reject requires --review")
    folder = m.h.ROOT / "rag-results"
    path = args.resume or args.review
    for file, prefix in ((args.source, "hybrid"), (path, "order")):
        if file and (folder.is_symlink() or file.is_symlink() or not file.is_file()
                     or file.resolve().parent != folder.resolve() or not file.match(prefix + "-*.jsonl")):
            parser.error(f"Expected local rag-results/{prefix}-*.jsonl")
    source = args.source.read_bytes()
    hybrid, = [r for r in map(json.loads, source.splitlines()) if r["arm"] == "C"]
    data = m.fixture()
    jobs = schedule(data, hybrid)
    run = sha256(source + Path(__file__).read_bytes() + Path(m.__file__).read_bytes()
                 + json.dumps(jobs).encode()).hexdigest()
    rows = []
    if path:
        with path.open(encoding="utf-8") as file:
            for i, line in enumerate(file):
                if not line.endswith("\n") or i >= len(jobs):
                    parser.error("Incomplete line or oversized report")
                row = json.loads(line)
                case, arm, notes = jobs[i]
                if (row["run"] != run or row["ordered"] != list(notes)
                        or (row["id"], row["arm"]) != (case["id"], arm)):
                    parser.error("Changed input, code or trial order")
                rows.append(row)
    if args.review:
        return review(rows, jobs, args.reject)
    if len(rows) < len(jobs):
        model, think = m.h.parse_model("qwen")
        digest = m.h.installed().get(model)
        if not digest or any(r["digest"] != digest for r in rows):
            parser.error("Missing or changed Qwen model")
        report = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
            dir=folder, prefix="order-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
        with report:
            path = Path(report.name)
            print("Local report:", path, flush=True)
            for case, arm, notes in jobs[len(rows):]:
                row = m.trial(case, {}, lambda q: notes, model, think)
                row.update(arm=arm, ordered=list(notes), run=run, digest=digest)
                print(json.dumps(row), file=report, flush=True)
                rows.append(row)
                print(len(rows), "/", len(jobs), row["seconds"], "s", row.get("error", ""), flush=True)
    print("Offline review: python3 rag_order.py --review rag-results/" + path.name
          + " --source rag-results/" + args.source.name)
    review(rows, jobs, None)


if __name__ == "__main__":
    main()

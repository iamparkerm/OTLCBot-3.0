"""Experiments 35-36. Compare passage counts, then local GPT-OSS, on synthetic notes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory

import rag_hybrid as hybrid
import rag_managed as m
import rag_scale as scale

DEPTHS = (1, 2, 3, 5)
MODELS = ("qwen", "gpt")


def rankings(data, source):
    notes, _ = scale.corpus(data["sections"], 2000)
    text = "".join(f"## {t}\n{b}\n\n" for t, b in notes.items())
    digest = scale.identity()
    if (source["fixture"] != m.BLOB or source["corpus"] != sha256(text.encode()).hexdigest()
            or source["digest"] != digest or source["arm"] != "C"):
        raise ValueError("Different Experiment 33 source, corpus or embedding model")
    cases = data["cases"]
    if [r["id"] for r in source["results"]] != [c["id"] for c in cases]:
        raise ValueError("Incomplete source")
    queries = [scale.encoder.embed([c["question"]])[0] for c in cases]
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "synthetic.md").write_text(text, encoding="utf-8")
        rows, stats, model = scale.index.sync(base, base / "test.sqlite", scale.identity,
                                              scale.encoder.embed, {})
    if model != digest or stats["embedded"] != 2000:
        raise ValueError("Unexpected index")
    bm = hybrid.BM25(rows)
    result = {}
    for case, vector, saved in zip(cases, queries, source["results"], strict=True):
        semantic = hybrid.unique(hybrid.previous.rank(rows, vector))
        lexical = hybrid.unique(bm.rank(case["question"]))
        top = hybrid.fuse(semantic, lexical)[:5]
        titles = [name.split(" / ", 1)[1] for _, name, _ in top]
        if titles[:3] != saved["titles"] or len(set(titles)) != 5:
            raise ValueError(f"Ranking mismatch Q{case['id']}")
        result[case["id"]] = {t: notes[t] for t in titles}
    return result


def schedule(data):
    cases = [c for c in data["cases"] if c["kind"] in ("lookup", "premise", "combine")]
    if len(cases) != 12 or any(m.capacity(c["question"]) for c in cases):
        raise ValueError("Expected twelve ordinary notes questions")
    orders = ((1, 2, 5, 3), (2, 3, 1, 5), (3, 5, 2, 1), (5, 1, 3, 2))
    return [(model, case, k) for model in MODELS for i, case in enumerate(cases)
            for k in orders[i % 4]]


def review(rows, jobs, reject):
    if len(rows) != len(jobs):
        raise ValueError("Resume before reviewing")
    pairs = []
    for row, (_, case, _) in zip(rows, jobs):
        m.grade(row, case)
        pairs.append((row["id"], row["output"]["answer"].strip()) if row["answered"] else None)
    codes = {pair: i for i, pair in enumerate(sorted(set(pairs) - {None}), 1)}
    if reject is None:
        for q, question in {c["id"]: c["question"] for _, c, _ in jobs}.items():
            print(f"Q{q} {question}")
            for (qid, answer), code in codes.items():
                if qid == q:
                    print(code, json.dumps(answer, ensure_ascii=False))
        return
    rejected = set() if reject == "none" else {int(i) for i in reject.split(",")}
    if not rejected <= set(codes.values()):
        raise ValueError("Use answer numbers")
    groups = {}
    for row, pair, (model, case, k) in zip(rows, pairs, jobs):
        row["substance"] = row["answered"] and codes[pair] not in rejected
        row["titles"] = row["cited"] and set(row["output"]["citations"]) == set(case["targets"])
        row["passed"] = row["coverage"] and row["titles"] and row["substance"]
        groups.setdefault((model, k), []).append(row)
    for model in MODELS:
        for k in DEPTHS:
            group = groups[model, k]
            print(model, "k", k, "n", len(group), *(f"{key}={sum(r[key] for r in group)}"
                  for key in ("coverage", "answered", "substance", "titles", "passed")),
                  "median_s", round(median(r["seconds"] for r in group), 2),
                  "failed", [r["id"] for r in group if not r["passed"]])
    def quality(k):
        group = groups["qwen", k]
        return sum(r["passed"] for r in group), sum(r["substance"] for r in group), -k
    best = max(DEPTHS, key=quality)
    print("Qwen-selected depth", best)
    for key in ("substance", "passed"):
        a, b = [{r["id"] for r in groups[model, best] if r[key]} for model in MODELS]
        print("GPT", key, "gained", sorted(b-a), "lost", sorted(a-b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=m.h.ROOT / "rag-results" / "hybrid-a8in801s.jsonl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--review", type=Path)
    parser.add_argument("--reject", help="With --review, rejected answer numbers separated by commas or none")
    args = parser.parse_args()
    if args.reject is not None and not args.review:
        parser.error("--reject requires --review")
    path = args.review or args.resume
    folder = m.h.ROOT / "rag-results"
    for file, prefix in ((args.source, "hybrid"), (path, "depth")):
        if file and (folder.is_symlink() or file.is_symlink() or not file.is_file()
                     or file.resolve().parent != folder.resolve() or not file.match(prefix + "-*.jsonl")):
            parser.error(f"Expected rag-results/{prefix}-*.jsonl")
    data = m.fixture()
    jobs = schedule(data)
    source = args.source.read_bytes()
    run = sha256(source + Path(__file__).read_bytes() + Path(m.__file__).read_bytes()
                 + Path(hybrid.__file__).read_bytes() + json.dumps(jobs).encode()).hexdigest()
    rows = []
    if path:
        with path.open(encoding="utf-8") as file:
            for i, line in enumerate(file):
                if not line.endswith("\n") or i >= len(jobs):
                    parser.error("Incomplete or oversized report")
                row = json.loads(line)
                model, case, k = jobs[i]
                if (row["run"] != run or (row["spec"], row["id"], row["k"]) != (model, case["id"], k)
                        or (rows and row["config"] != rows[0]["config"])):
                    parser.error("Changed report, code or trial order")
                rows.append(row)
    if args.review:
        return review(rows, jobs, args.reject)
    if len(rows) < len(jobs):
        tags = m.h.installed()
        digests = {s: tags.get(m.h.parse_model(s)[0]) for s in MODELS}
        if not all(digests.values()):
            parser.error("Check ollama list for qwen3.5:4b and gpt-oss:20b")
        saved, = [r for r in map(json.loads, source.splitlines()) if r["arm"] == "C"]
        print("Checking Experiment 33 hybrid rankings", flush=True)
        ranked = rankings(data, saved)
        config = dict(models=digests, ranking=sha256(json.dumps(ranked).encode()).hexdigest())
        if rows and rows[0]["config"] != config:
            parser.error("Changed models or passage rankings")
        report = path.open("a", encoding="utf-8") if path else NamedTemporaryFile(
            dir=folder, prefix="depth-", suffix=".jsonl", mode="w", encoding="utf-8", delete=False)
        with report:
            path = Path(report.name)
            print("Local report:", path, flush=True)
            for spec, case, k in jobs[len(rows):]:
                notes = dict(list(ranked[case["id"]].items())[:k])
                row = m.trial(case, {}, lambda q: notes, *m.h.parse_model(spec))
                row.update(spec=spec, k=k, ordered=list(notes), run=run, config=config)
                print(json.dumps(row), file=report, flush=True)
                rows.append(row)
                print(len(rows), "/", len(jobs), spec, row["seconds"], "s", row.get("error", ""), flush=True)
    print("Offline review: python3 rag_depth.py --review rag-results/" + path.name
          + " --source rag-results/" + args.source.name)
    review(rows, jobs, None)


if __name__ == "__main__":
    main()

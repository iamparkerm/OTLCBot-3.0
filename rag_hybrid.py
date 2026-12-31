"""Experiment 33. Semantic vs BM25 vs reciprocal rank fusion."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import log1p
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import rag_competition as previous
import rag_scale as scale

STOP = set("""a an the is are was were be been do does did has have had can could
would should will it its we our you your i me my they their this that these those
what where when who which why how for of to in on at by from with and or if as
there after before""".split())


def terms(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in STOP]


class BM25:
    def __init__(self, rows):
        self.docs = []
        freq = Counter()
        for file, title, body, _ in rows:
            counts = Counter(terms(title + "\n" + body))
            freq.update(counts.keys())
            name = f"{file} / {title}"
            self.docs.append((name, body, counts, sum(counts.values())))
        n = len(rows)
        self.avg = sum(d[3] for d in self.docs) / n or 1
        self.idf = {w: log1p((n - f + .5) / (f + .5)) for w, f in freq.items()}
        # Break equal scores independently of corpus insertion order.
        self.docs.sort(key=lambda d: sha256(d[0].encode()).digest())

    def rank(self, question):
        words = sorted(set(terms(question)) & self.idf.keys())
        hits = []
        for name, body, counts, length in self.docs:
            norm = 1.2 * (.25 + .75 * length / self.avg)
            score = sum(self.idf[w] * counts[w] * 2.2 / (counts[w] + norm)
                        for w in words if counts[w])
            if score > 0:
                hits.append((score, name, body))
        return sorted(hits, key=lambda x: -x[0])


def unique(ranking):
    seen = set()
    result = []
    for hit in ranking:
        if hit[2] not in seen:
            seen.add(hit[2])
            result.append(hit)
    return result


def fuse(semantic, keyword):
    # Inputs are already distinct by body. Keep the semantic representative.
    bonus = {body: 1 / (60 + rank) for rank, (_, _, body) in enumerate(keyword, 1)}
    scores = [(1 / (60 + rank) + bonus.get(body, 0), name, body)
              for rank, (_, name, body) in enumerate(semantic, 1)]
    return sorted(scores, key=lambda h: -h[0])


def assess(case, hits, near):
    if hits:
        return scale.assess(case, hits[:3], near)
    return dict(id=case["id"], kind=case["kind"], targets=sorted(case["targets"]),
                missing=sorted(case["targets"]), titles=[], scores=[], found=0,
                first=False, decoys=[], decoy_first=False, ahead=False)


def benchmark(data, digest):
    notes, near = scale.corpus(data["sections"], previous.SIZE)
    text = "".join(f"## {t}\n{b}\n\n" for t, b in notes.items())
    cases = data["cases"]
    queries = [scale.encoder.embed([case["question"]])[0] for case in cases]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "synthetic.md").write_text(text, encoding="utf-8")
        rows, stats, model = scale.index.sync(root, root / "test.sqlite",
                                             scale.identity, scale.encoder.embed, {})
    if model != digest or stats["embedded"] != previous.SIZE:
        raise ValueError("Model or index changed")
    bm25 = BM25(rows)
    runs = {arm: dict(arm=arm, digest=digest, size=len(rows), fixture=scale.managed.BLOB,
                      corpus=sha256(text.encode()).hexdigest(), results=[]) for arm in "ABC"}
    for case, vector in zip(cases, queries, strict=True):
        ranked = previous.rank(rows, vector)
        semantic = unique(ranked)
        if semantic[:3] != previous.distinct(ranked)[0]:
            raise ValueError("Semantic baseline differs from Experiment 32 logic")
        keyword = unique(bm25.rank(case["question"]))
        for arm, hits in zip("ABC", (semantic, keyword, fuse(semantic, keyword)), strict=True):
            runs[arm]["results"].append(assess(case, hits, near))
    return runs


def check_baseline(path, current):
    with path.open(encoding="utf-8") as file:
        old, = [r for r in map(json.loads, file) if r["arm"] == "D"]
    if any(old[k] != current[k] for k in ("digest", "corpus", "fixture", "size")):
        raise ValueError("Different embedder, corpus or fixture")
    def titles(run):
        return [(r["id"], r["titles"]) for r in run["results"]]
    if titles(old) != titles(current):
        raise ValueError("Experiment 32 D returned different ranked titles")


def summarize(runs):
    for arm, run in runs.items():
        rows = [r for r in run["results"] if r["targets"]]
        print(arm, "top1", sum(r["first"] for r in rows), "/", len(rows),
              "all_in_top3", len(previous.covered(run)), "/", len(rows),
              "target_hits", sum(r["found"] for r in rows), "/", sum(len(r["targets"]) for r in rows),
              "decoy_first", sum(r["decoy_first"] for r in rows),
              "short_lists", sum(len(r["titles"]) < 3 for r in rows))
        print("  missed", {r["id"]: r["missing"] for r in rows if r["missing"]})
        print("  wrong first", {r["id"]: next(iter(r["titles"]), None) for r in rows if not r["first"]})
    for metric, select in (("top1", lambda run: {r["id"] for r in run["results"] if r["first"]}),
                           ("all_in_top3", previous.covered)):
        for arm in "BC":
            base, new = select(runs["A"]), select(runs[arm])
            print("A to", arm, metric, "gained", sorted(new-base), "lost", sorted(base-new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Local Experiment 32 JSONL report")
    args = parser.parse_args()
    folder = scale.managed.h.ROOT / "rag-results"
    if folder.is_symlink():
        parser.error("Expected local report folder")
    folder.mkdir(exist_ok=True)
    path = args.baseline
    if path and (path.is_symlink() or path.resolve().parent != folder.resolve()
                 or not path.match("competition-*.jsonl") or not path.is_file()):
        parser.error("Expected rag-results/competition-*.jsonl")
    start = monotonic()
    print("Indexing 2,000 synthetic sections and comparing three rankings", flush=True)
    runs = benchmark(scale.managed.fixture(), scale.identity())
    with NamedTemporaryFile(dir=folder, prefix="hybrid-", suffix=".jsonl", mode="w",
                            encoding="utf-8", delete=False) as report:
        for run in runs.values():
            print(json.dumps(run), file=report)
        print("Local report:", report.name)
    if path:
        check_baseline(path, runs["A"])
        print("Experiment 32 D matched model, corpus, fixture and all ranked titles.")
    summarize(runs)
    print("Total seconds", round(monotonic()-start, 2))


if __name__ == "__main__":
    main()

"""Experiment 32. Fixed-size competition and exact-body suppression."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import rag_scale as scale

SIZE = 2000


def corpora(sections):
    full, near = scale.corpus(sections, SIZE)
    first = {}
    for title, family in near.items():
        first.setdefault(family, title)
    single = set(first.values())
    replacements = {}
    for i, title in enumerate(near):
        p = scale.PLACES[i % len(scale.PLACES)]
        g = scale.GROUPS[i // len(scale.PLACES)]
        task = scale.TASKS[i % len(scale.TASKS)].format(i % 28 + 1)
        replacements[title] = (f"{p} {g} update {i}", f"{p} {g}. {task}")
    for arm, keep in (("A", set()), ("B", single), ("C", set(near))):
        notes = dict(replacements[t] if t in near and t not in keep else (t, b)
                     for t, b in full.items())
        if len(notes) != SIZE:
            raise ValueError("Section collision")
        yield arm, notes, {t: near[t] for t in near if t in keep}


def rank(rows, query):
    scale.index.validate(query)
    matches = [(sum(x*y for x, y in zip(query, v, strict=True)), f"{f} / {t}", body)
               for f, t, body, v in rows]
    return sorted(matches, key=lambda hit: -hit[0])


def distinct(ranked):
    seen, hits = set(), []
    for position, hit in enumerate(ranked, 1):
        if hit[2] in seen:
            continue
        hits.append(hit)
        seen.add(hit[2])
        if len(hits) == 3:
            return hits, position
    raise ValueError("Fewer than three distinct bodies")


def benchmark(data, digest):
    queries = []
    for case in data["cases"]:
        vector, = scale.encoder.embed([case["question"]])
        queries.append((case, vector))
    for arm, notes, near in corpora(data["sections"]):
        print("Indexing", arm, "sections", len(notes), "decoys", len(near), flush=True)
        text = "".join(f"## {t}\n{b}\n\n" for t, b in notes.items())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "synthetic.md").write_text(text, encoding="utf-8")
            rows, stats, model = scale.index.sync(root, root / "test.sqlite",
                                                 scale.identity, scale.encoder.embed, {})
        if model != digest or stats["embedded"] != SIZE:
            raise ValueError("Model or index changed")
        arms = "CD" if arm == "C" else arm
        runs = {a: dict(arm=a, size=SIZE, digest=digest, fixture=scale.managed.BLOB,
                        corpus=sha256(text.encode()).hexdigest(), decoys=len(near), results=[])
                for a in arms}
        for case, query in queries:
            ranked = rank(rows, query)
            for a in arms:
                hits, depth = distinct(ranked) if a == "D" else (ranked[:3], 3)
                result = scale.assess(case, hits, near)
                result.update(depth=depth, duplicate_slots=3-len({h[2] for h in hits}))
                runs[a]["results"].append(result)
        yield from runs.values()


def covered(run):
    return {r["id"] for r in run["results"] if r["targets"] and not r["missing"]}


def summarize(run):
    scored = [r for r in run["results"] if r["targets"]]
    print(run["arm"], "all_in_top3", len(covered(run)), "/", len(scored),
          "top1", sum(r["first"] for r in scored),
          "target_hits", sum(r["found"] for r in scored), "/", sum(len(r["targets"]) for r in scored),
          "decoy_first", sum(r["decoy_first"] for r in scored),
          "duplicate_slots", sum(r["duplicate_slots"] for r in scored),
          "max_depth", max(r["depth"] for r in scored),
          "missed", [r["id"] for r in scored if r["missing"]], flush=True)


def main():
    data = scale.managed.fixture()
    folder = scale.managed.h.ROOT / "rag-results"
    if folder.is_symlink():
        raise ValueError("Expected local report directory")
    folder.mkdir(exist_ok=True)
    digest = scale.identity()
    start = monotonic()
    runs = {}
    with NamedTemporaryFile(dir=folder, prefix="competition-", suffix=".jsonl", mode="w",
                            encoding="utf-8", delete=False) as report:
        print("Local report:", report.name, flush=True)
        for run in benchmark(data, digest):
            print(json.dumps(run), file=report, flush=True)
            runs[run["arm"]] = run
            summarize(run)
    for a, b in ("AB", "BC", "CD"):
        old, new = covered(runs[a]), covered(runs[b])
        print(a, "to", b, "gained", sorted(new-old), "lost", sorted(old-new))
    print("Total seconds", round(monotonic()-start, 2))


if __name__ == "__main__":
    main()

"""Experiment 31. Scale synthetic Markdown retrieval without answer generation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import benchmark_embed as encoder
import rag_index as index
import rag_managed as managed
from rag_benchmark import installed

SIZES = (25, 100, 500, 2000)
# Different events with superficially relevant answers. IDs used only for grading.
NEAR = [
    (5, "Market", "Visitors to the morning market enter at the east gate."),
    (6, "Artwork", "The poster artwork deadline for the fair is June 3."),
    (7, "Orchestra", "Sam collects the youth orchestra's music stands before rehearsal."),
    (8, "Cycling", "The unicycle club keeps its pump in a green cabinet."),
    (9, "Seeds", "The seed packing workshop was cancelled due to rain."),
    (10, "Mural", "The fence painting contractor won the bid and received $300."),
    (11, "Telescope", "A power surge damaged the planetarium projector on Monday."),
    (12, "Debate", "One finalist withdrew from the junior speaking contest."),
    (13, "Gallery", "The museum sculpture tour ends at 14:30. The lecture begins at 15:00."),
    (14, "Tables", "The craft market has 16 vendors and 10 folding tables."),
    (15, "Canoe", "Kayak rentals include a paddle and a dry bag."),
    (16, "Chess", "The checkers final is in Oak Room, which has a projector."),
    (17, "Bundle", "The summit bundle requires Quartz and Pine."),
]
PLACES = "Alder Birch Cove Dale Elm Fern Grove Hill Iris Lake Mill North Oak Park Pine Ridge Rose South Vale West".split()
GROUPS = "bakery choir garden library marina theatre studio museum school cafe park station farm clinic kitchen gym inn shop pool garage".split()
TASKS = ("The annual inspection is scheduled for day {}.",
         "The office ordered {} replacement signs.",
         "On Monday the staff checked {} emergency kits.",
         "The volunteer team recorded {} visits last week.",
         "The committee approved {} new memberships.",
         "The winter program has {} places open.")


def corpus(sections, size):
    notes, near = dict(sections), {}
    # Fixed, deterministic order independent of the requested size.
    pool = [(p, g, t) for p in PLACES for g in GROUPS for t in TASKS]
    pool.sort(key=lambda x: sha256(repr(x).encode()).digest())
    background = iter(pool)
    for i in range(size - len(sections)):
        if i % 8 == 0:
            j = i // 8
            q, topic, body = NEAR[j % len(NEAR)]
            title = f"{PLACES[j // len(NEAR)]} district {topic}"
            near[title] = q
        else:
            place, group, template = next(background)
            title = f"{place} {group} bulletin {i}"
            body = f"{place} {group}. " + template.format(i % 28 + 1)
        notes[title] = body
    if len(notes) != size:
        raise ValueError("Duplicate title or invalid size")
    return notes, near


def identity():
    tags = installed()
    digest = tags.get(encoder.MODEL) or tags.get(encoder.MODEL + ":latest")
    if not digest:
        raise ValueError("Install " + encoder.MODEL + " locally first")
    return digest


def assess(case, hits, near):
    targets = set(case["targets"])
    titles = [name.split(" / ", 1)[1] for _, name, _ in hits]
    q = case["id"]
    family = 17 if 17 <= q <= 20 else q
    decoys = [t for t in titles if near.get(t) == family]
    ahead = any(t in decoys and not targets.issubset(titles[:i]) for i, t in enumerate(titles))
    return dict(id=q, ahead=ahead, kind=case["kind"], targets=sorted(targets), titles=titles,
                scores=[s for s, _, _ in hits], missing=sorted(targets - set(titles)),
                found=len(targets.intersection(titles)), first=titles[0] in targets,
                decoys=decoys, decoy_first=titles[0] in decoys)


def benchmark(data, size, digest):
    notes, near = corpus(data["sections"], size)
    text = "".join(f"## {title}\n{body}\n\n" for title, body in notes.items())
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "synthetic.md").write_text(text, encoding="utf-8")
        start = monotonic()
        rows, stats, model = index.sync(base, base / "test.sqlite", identity, encoder.embed, {})
        seconds = monotonic() - start
        if model != digest or stats["embedded"] != size:
            raise ValueError("Unexpected index state")
        results = []
        for case in data["cases"]:
            start = monotonic()
            hits = index.search(rows, case["question"], model, identity, encoder.embed)
            ms = (monotonic() - start) * 1000
            results.append(dict(assess(case, hits, near), ms=round(ms, 3)))
    return dict(size=size, digest=digest, fixture=managed.BLOB, near=len(near),
                corpus=sha256(text.encode()).hexdigest(), index_s=round(seconds, 3), results=results)


def summarize(run):
    results = run["results"]
    scored = [r for r in results if r["targets"]]
    times = sorted(r["ms"] for r in results)
    print("sections", run["size"], "decoys", run["near"], "index_s", run["index_s"],
          "median_ms", round(median(times), 1), "p95_ms", round(times[(95*len(times)-1)//100], 1))
    print(" top1", sum(r["first"] for r in scored), "/", len(scored),
          "all_in_top3", sum(not r["missing"] for r in scored), "/", len(scored),
          "target_hits", sum(r["found"] for r in scored), "/", sum(len(r["targets"]) for r in scored),
          "decoy_top1", sum(r["decoy_first"] for r in scored),
          "decoy_ahead", sum(r["ahead"] for r in scored),
          "decoy_in_top3", sum(bool(r["decoys"]) for r in scored))
    required = {t for r in scored for t in r["targets"]}
    recovered = {t for r in scored for t in r["targets"] if t in r["titles"]}
    print(" distinct_targets_found_at_least_once", len(recovered), "/", len(required))
    total = Counter(r["kind"] for r in scored)
    ok = Counter(r["kind"] for r in scored if not r["missing"])
    print(" ", *(f"{k}={ok[k]}/{v}" for k, v in total.items()),
          "missed IDs", [r["id"] for r in scored if r["missing"]], flush=True)


def main():
    data = managed.fixture()
    folder = managed.h.ROOT / "rag-results"
    if folder.is_symlink():
        raise ValueError("Expected local results folder")
    folder.mkdir(exist_ok=True)
    digest = identity()
    encoder.embed(["Warm up the local embedding model."])
    with NamedTemporaryFile(dir=folder, prefix="scale-", suffix=".jsonl", mode="w",
                            encoding="utf-8", delete=False) as report:
        print("Local report:", report.name, flush=True)
        for size in SIZES:
            print("Building fresh index:", size, flush=True)
            run = benchmark(data, size, digest)
            print(json.dumps(run), file=report, flush=True)
            summarize(run)


if __name__ == "__main__":
    main()

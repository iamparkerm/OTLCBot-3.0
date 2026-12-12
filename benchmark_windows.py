"""Compare two rankings of identical five-message windows on synthetic data."""
from http.client import HTTPException
from time import monotonic

from benchmark_embed import CASES, MODEL, embed
from benchmark_wager import records

NEW = [
    ("What did the two fans agree the losing side would have to buy?", CASES[0][1]),
    ("What do I need to reimburse the person who bought our cinema tickets?", CASES[2][1]),
    ("Which room and time replaced the original transit meeting details?", CASES[3][1]),
]
QUESTIONS = CASES + NEW
BUDGET = 20


def select(windows, vectors, query):
    # Same candidates, same tie-break and center-first expansion for both methods.
    scores = [sum(x*y for x, y in zip(v, query)) for v in vectors]
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    seen = set()
    for i in ranked:
        for j in (2, 1, 3, 0, 4):
            seen.add(windows[i][j])
            if len(seen) == BUDGET:
                return seen
    raise ValueError("Too few unique messages")


def main():
    data = records()
    ids = list(data)
    windows = [ids[i:i+5] for i in range(len(ids)-4)]
    texts = [row["message"] for row in data.values()]
    chunks = ["\n".join(data[i]["message"] for i in w) for w in windows]
    start = monotonic()
    messages = embed(texts)
    groups = embed(chunks)
    queries = embed([q for q, _ in QUESTIONS])
    if len({len(batch[0]) for batch in (messages, groups, queries)}) != 1:
        raise ValueError("Dimension mismatch")
    print(MODEL, len(windows), "windows,", BUDGET, "unique rows per result,",
          round(monotonic()-start, 2), "seconds")
    singles = messages[2:-2]  # One center per full window.
    for n, ((question, target), query) in enumerate(zip(QUESTIONS, queries)):
        print("\n", "Original" if n < len(CASES) else "New", question)
        for name, vectors in (("Single", singles), ("Window", groups)):
            found = select(windows, vectors, query)
            stale = ""
            if 62 in target:
                stale = f" old_hearing={43 in found}"
            print(name, f"{len(found & target)}/{len(target)}",
                  "missing", sorted(target-found), f"injection={95 in found}" + stale)


if __name__ == "__main__":
    try:
        main()
    except (HTTPException, OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"Embedding failed: {exc}") from exc


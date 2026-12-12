"""Compare two rankings of identical five-message windows on synthetic data."""
from http.client import HTTPException
from time import monotonic

from benchmark_embed import CASES, MODEL, embed
from benchmark_wager import records, run
from retrieval import BUDGET, chunks, retrieve, select

NEW = [
    ("What did the two fans agree the losing side would have to buy?", CASES[0][1]),
    ("What do I need to reimburse the person who bought our cinema tickets?", CASES[2][1]),
    ("Which room and time replaced the original transit meeting details?", CASES[3][1]),
]
QUESTIONS = CASES + NEW


def extract_wager():
    question, target = CASES[0]
    data = retrieve(records(), question, embed)
    print(question)
    print("Selected IDs:", list(data))
    print("Missing target IDs:", sorted(target.difference(data)), "injection:", 95 in data)
    return run(data)

def main():
    data = records()
    windows, grouped = chunks(data)
    texts = [row['message'] for row in data.values()]
    start = monotonic()
    messages = embed(texts)
    groups = embed(grouped)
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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Run wager extraction on the indirect query")
    args = parser.parse_args()
    try:
        if args.extract:
            raise SystemExit(extract_wager())
        main()
    except (HTTPException, OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"Embedding failed: {exc}") from exc

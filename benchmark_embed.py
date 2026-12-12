"""Compare retrieval methods on fictional records. No stored vectors."""
import json
import math
import re
from http.client import HTTPConnection, HTTPException
from time import monotonic

from benchmark_wager import records
from benchmark_retrieve import TERMS

MODEL = "all-minilm"
CASES = [
    ("Who put something on the line over a sports prediction?", {30, 31, 32, 33, 35}),
    ("What was the pizza bet between the Hawks and Owls fans?", {30, 31, 32, 33, 35}),
    ("How much does each person owe for admission to the movie?", {57, 59}),
    ("When and where is the rescheduled bus hearing?", {62}),
]
STOP = set("who what how when where is was does for on over to the a and between".split())


def unit(vec):
    length = math.hypot(*vec)
    if not length or not math.isfinite(length):
        raise ValueError("Invalid vector")
    return [v / length for v in vec]


def embed(texts):
    conn = HTTPConnection("127.0.0.1", 11434, timeout=300)
    try:
        body = {"model": MODEL, "input": texts, "truncate": False}
        conn.request("POST", "/api/embed", json.dumps(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(f"HTTP {reply.status}. Check ollama list and service status.")
        vectors = json.load(reply)["embeddings"]
    finally:
        conn.close()
    if len(vectors) != len(texts) or len({len(v) for v in vectors}) != 1:
        raise ValueError("Unexpected embedding shape")
    return [unit(v) for v in vectors]


def words(text):
    return set(re.findall("[a-z0-9]+", text.lower())) - STOP


def top(scores):
    return sorted(scores, key=lambda i: (-scores[i], i))[:5]


def keyword(data, query):
    terms = words(query)
    counts = {i: len(terms & words(row["message"])) for i, row in data.items()}
    return top({i: n for i, n in counts.items() if n})


def expand(ids, hits):
    return {j for pos, i in enumerate(ids) if i in hits
            for j in ids[max(0, pos-3):pos+4]}


def show(name, ids, hits, expected):
    selected = expand(ids, hits)
    print(name, hits, f"direct={len(expected.intersection(hits))}/{len(expected)}",
          f"with neighbors={len(expected & selected)}/{len(expected)}",
          f"rows={len(selected)}", f"injection={95 in selected}")


def main():
    data = records()
    ids = list(data)
    texts = [row["message"] for row in data.values()]
    start = monotonic()
    vectors = embed(texts + [q for q, _ in CASES])
    print(MODEL, len(ids), "messages", len(vectors[0]), "dimensions",
          round(monotonic()-start, 2), "seconds")
    for n, (question, expected) in enumerate(CASES):
        print("\n" + question)
        if n < 2:
            hits = [i for i in ids if any(t in data[i]["message"].lower() for t in TERMS)]
            show("Exp7 tuned (uncapped)", ids, hits, expected)
        show("Question keywords", ids, keyword(data, question), expected)
        query = vectors[len(ids)+n]
        scores = {i: sum(x*y for x, y in zip(vec, query)) for i, vec in zip(ids, vectors)}
        hits = top(scores)
        show("Semantic", ids, hits, expected)
        for i in hits[:2]:
            print(f"  {scores[i]:.3f} #{i}", data[i]["message"])


if __name__ == "__main__":
    try:
        main()
    except (HTTPException, OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"Embedding failed: {exc}") from exc

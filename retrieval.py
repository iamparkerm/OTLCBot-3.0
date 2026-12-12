"""Rank a single preselected chronological conversation. No storage or I/O."""
BUDGET = 20


def chunks(data):
    ids = list(data)
    windows = [ids[i:i+5] for i in range(len(ids)-4)]
    texts = ["\n".join(data[i]["message"] for i in w) for w in windows]
    return windows, texts


def select(windows, vectors, query):
    """Rank normalized vectors, breaking ties in chronological order."""
    if len(windows) != len(vectors) or not query or any(len(v) != len(query) for v in vectors):
        raise ValueError("Window or embedding mismatch")
    scores = [sum(x*y for x, y in zip(v, query)) for v in vectors]
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    seen = set()
    for i in ranked:
        for j in (2, 1, 3, 0, 4):
            seen.add(windows[i][j])
            if len(seen) == BUDGET:
                return seen
    return seen


def retrieve(data, question, embed):
    """Return up to 20 original records in input order. Caller supplies local embedder."""
    if not question.strip():
        raise ValueError("Empty question")
    if len(data) <= BUDGET:
        return dict(data)
    windows, texts = chunks(data)
    found = select(windows, embed(texts), embed([question])[0])
    return {i: row for i, row in data.items() if i in found}

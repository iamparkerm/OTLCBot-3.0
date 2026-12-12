"""Keyword retrieval over the in-memory fictional week only."""
from benchmark_week import week_fixture
from benchmark_wager import run

TERMS = ("pizza", "hawks", "owls", "wager", "bet")


def retrieve(db, terms=TERMS, radius=3):
    """Search by substring, expanding hits by position, not message ID."""
    terms = [term.strip().lower() for term in terms if term.strip()]
    if not terms:
        return {}, []
    if radius < 0:
        raise ValueError("Negative radius")
    match = " OR ".join("instr(lower(text), ?) > 0" for _ in terms)
    rows = db.execute(f"""
        WITH ordered AS (
            SELECT message_id, username, text,
                   row_number() OVER (ORDER BY sent_at_utc, message_id) AS pos,
                   ({match}) AS hit
            FROM messages WHERE chat_id = 1
        )
        SELECT message_id, username, text, hit FROM ordered AS m
        WHERE EXISTS (SELECT 1 FROM ordered AS h
                      WHERE h.hit AND abs(h.pos - m.pos) <= ?)
        ORDER BY pos
    """, (*terms, radius))
    data, hits = {}, []
    for i, speaker, message, hit in rows:
        data[i] = dict(id=i, speaker=speaker, message=message)
        if hit:
            hits.append(i)
    return data, hits


def main():
    db = week_fixture()
    try:
        data, hits = retrieve(db)
    finally:
        db.close()
    print("Keyword hits:", hits)
    print("Including three neighbors on each side:", list(data))
    return run(data)


if __name__ == "__main__":
    raise SystemExit(main())

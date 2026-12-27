"""Experiment 18. Index short, sanitized Markdown sections on this machine only.

python3 rag_index.py
python3 rag_index.py --search "What happened to the old computer?"
python3 rag_index.py --ask "What happened to the old computer?"
Use --rebuild to ignore cached vectors. No daemon or Telegram integration.
"""
import argparse
import hashlib
import json
import math
from contextlib import closing
from http.client import HTTPException
from pathlib import Path
import sqlite3
from time import monotonic

ROOT = Path(__file__).resolve().parent


def documents(folder):
    """Each ## heading starts a section. Preserve unheaded text as an intro."""
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError(f"Expected a local directory: {folder}")
    for path in sorted(folder.glob("*.md")):
        if path.is_symlink() or not path.is_file() or path.name.startswith("."):
            continue
        title, lines, seen = None, [], set()
        text = path.read_text(encoding="utf-8-sig")
        for line in text.splitlines() + [None]:
            if line is not None and not line.startswith("## "):
                if title is None and not lines and line.startswith("# "):
                    continue
                lines.append(line)
                continue
            body = "\n".join(lines).strip()
            if body:
                name = title or "(intro)"
                if name in seen:
                    raise ValueError(f"Duplicate section in {path.name}: {name}")
                seen.add(name)
                yield path.name, name, body
            if line is not None:
                title, lines = line[3:].strip(), []
                if not title:
                    raise ValueError(f"Empty heading in {path.name}")


def validate(v):
    if not v or not math.isclose(math.hypot(*v), 1, rel_tol=1e-5):
        raise ValueError("Expected a normalized embedding")
    return len(v)


def sync(folder, database, identity, embed, enrichment, rebuild=False):
    """Commit only a complete snapshot. The database stores no passage bodies."""
    with closing(sqlite3.connect(database, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS vectors (
            file TEXT, title TEXT, fingerprint TEXT, vector TEXT,
            PRIMARY KEY(file, title))""")
        old = {(f, t): (sig, v) for f, t, sig, v in db.execute(
            "SELECT file,title,fingerprint,vector FROM vectors")}
        model = identity()
        items = list(documents(folder))
        pending, vectors = [], {}
        for file, title, body in items:
            key = file, title
            prefix = enrichment.get(title, "") if file == "history.md" else ""
            text = title + "\n" + prefix + body
            sig = hashlib.sha256(json.dumps([model, text]).encode()).hexdigest()
            cached = old.pop(key, None)
            if not rebuild and cached and cached[0] == sig:
                vectors[key] = json.loads(cached[1])
            else:
                pending.append((key, sig, text))

        for start in range(0, len(pending), 16):
            batch = pending[start:start+16]
            try:
                result = embed([text for _, _, text in batch])
            except ValueError as exc:
                names = ", ".join(f"{f} / {t}" for (f, t), _, _ in batch)
                raise ValueError(f"{exc} Check section lengths in batch: {names}") from exc
            if len(result) != len(batch):
                raise ValueError("Incorrect embedding count")
            for ((file, title), sig, _), vector in zip(batch, result):
                vectors[file, title] = vector
                db.execute("INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
                           (file, title, sig, json.dumps(vector)))

        if len({validate(v) for v in vectors.values()}) > 1:
            raise ValueError("Inconsistent vector dimensions. Try --rebuild")
        if pending and identity() != model:
            raise ValueError("Embedding model changed during indexing. Retry")
        db.executemany("DELETE FROM vectors WHERE file=? AND title=?", old.keys())
        rows = [(f, t, body, vectors[f, t]) for f, t, body in items]
        stats = dict(files=len({r[0] for r in rows}), sections=len(rows),
                     embedded=len(pending), reused=len(rows)-len(pending), removed=len(old))
        return rows, stats, model


def search(rows, question, model, identity, embed):
    if not question.strip() or not rows:
        raise ValueError("Search needs a question and at least one section")
    query, = embed([question])
    size = validate(query)
    if identity() != model or any(len(r[3]) != size for r in rows):
        raise ValueError("Embedding model or dimensions changed. Resync first")
    matches = [(sum(x*y for x, y in zip(query, v)), f"{f} / {t}", body)
               for f, t, body, v in rows]
    return sorted(matches, key=lambda item: -item[0])[:3]


def local_index(tag, rebuild=False):
    """Refresh on demand and return a search function bound to this snapshot."""
    import benchmark_embed
    from rag_answer import ENRICHMENT
    from rag_benchmark import installed

    if ":cloud" in tag or tag.endswith("-cloud"):
        raise ValueError("Only local models are allowed")
    # This standalone process uses the existing loopback-only embedding client.
    benchmark_embed.MODEL = tag

    def identity():
        tags = installed()
        digest = tags.get(tag) or tags.get(tag + ":latest")
        if not digest:
            raise ValueError(f"Missing local embedding model: {tag}")
        return tag, digest

    cache = ROOT / ".rag-cache"
    if cache.is_symlink():
        raise ValueError("Cache must be a local directory")
    cache.mkdir(mode=0o700, exist_ok=True)
    database = cache / "sections.sqlite3"
    if database.is_symlink():
        raise ValueError("Cache file cannot be a symbolic link")
    rows, stats, model = sync(ROOT / "knowledge", database, identity,
                              benchmark_embed.embed, ENRICHMENT, rebuild)

    def lookup(question):
        return search(rows, question, model, identity, benchmark_embed.embed) if rows else []

    return lookup, stats, model


def main():
    import benchmark_embed
    from rag_answer import generate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default=benchmark_embed.MODEL,
                        help="Installed local embedding model")
    parser.add_argument("--rebuild", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--search", metavar="QUESTION")
    group.add_argument("--ask", metavar="QUESTION")
    args = parser.parse_args()
    tag = args.embedder
    start = monotonic()
    lookup, stats, model = local_index(tag, args.rebuild)
    print(f"{tag} ({model[1][:12]}) | " + " | ".join(
        f"{key}={value}" for key, value in stats.items()) + f" | {monotonic()-start:.3f}s")
    if not stats["sections"]:
        print("No sections found. Add short Markdown documents under knowledge/.")
    if args.ask is None and args.search is None:
        return
    question = args.ask if args.ask is not None else args.search
    passages = lookup(question)
    for score, source, body in passages:
        print(f"\n{score:.3f} [{source}]\n{body}")
    if args.ask is not None:
        print("\nNorm:", generate(question, passages))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, HTTPException, RuntimeError, sqlite3.Error) as exc:
        raise SystemExit(f"Index or query failed: {exc}") from exc

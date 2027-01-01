"""Manually enabled local Owl Town retrieval. No Telegram calls."""
import argparse
from collections import Counter
from hashlib import sha256
from math import log1p
import os
from pathlib import Path
import re

STATE = Path.home() / ".config" / "otlc-beta" / "owl-pilot-enabled"


def active():
    try:
        return (not STATE.is_symlink() and STATE.is_file()
                and STATE.stat().st_size == 2 and STATE.read_bytes() == b"on")
    except OSError:
        return False


def group_guide():
    """Read only the dedicated opt-in file, never crawl or index the archive."""
    path = STATE.with_name("owl-town.md")
    try:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return ""
        with path.open("rb") as stream:
            data = stream.read(2401)
        return data.decode("utf-8").strip() if len(data) <= 2400 else ""
    except (OSError, UnicodeError):
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "start", "stop"])
    args = parser.parse_args()
    if args.action == "start":
        if STATE.parent.is_symlink() or not STATE.parent.is_dir():
            parser.error("Expected existing bot configuration directory")
        try:
            fd = os.open(STATE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            parser.error("Pilot marker exists. Check status or stop before restarting.")
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write("on")
    elif args.action == "stop":
        STATE.unlink(missing_ok=True)
    print("Pilot active" if active() else "Pilot inactive")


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
        for _, name, body in rows:
            title = name.partition(' / ')[2]
            counts = Counter(terms(title + "\n" + body))
            freq.update(counts.keys())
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


def select(question, ranked):
    """Fuse eligible, group-scoped hits. Do not apply cosine thresholds to fused scores."""
    if not ranked:
        return []
    lexical = BM25(ranked).rank(question)
    return fuse(unique(ranked), unique(lexical))[:3]


if __name__ == "__main__":
    main()


def roster_answer(question, guide):
    """Answer simple lookups from the roster. It contains no home or job fields."""
    q = " ".join(question.casefold().split()).rstrip("?.!")
    for line in guide.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or not cells[2].startswith("@"):
            continue
        name, aliases, handle = cells
        labels = [name, name.split()[0] if name else "", handle, handle[1:], *aliases.split(",")]
        for label in labels:
            key = label.strip().casefold()
            if not key or not name or not re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", q):
                continue
            if q in ("who is " + key, "who's " + key, "who goes by " + key,
                     "what is " + key + "'s name", "what's " + key + "'s name"):
                return name + "."
            if re.search(r"\b(reside|resides|residence|hometown|address|employer|occupation|"
                         r"workplace|work for|do for work)\b", q) or re.search(
                    r"\b(where|does|did)\b.*\b(live|lives|work|works)\b", q):
                return "Not stated."
    return None

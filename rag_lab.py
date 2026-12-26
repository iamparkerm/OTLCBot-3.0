from pathlib import Path
from time import monotonic
from benchmark_embed import embed, words

DOCUMENT = Path(__file__).parent / "knowledge/history.md"

QUESTIONS = [
    "What operating system does the server use?",
    "What happened to the old computer?",
    "Is it worth using a larger quantization?",
    "Does Norm remember what my friends say?",
    "Why doesn't Norm finish investigating problems?",
    "What is the server's electricity consumption?",
]


def load_sections():
    text = DOCUMENT.read_text(encoding="utf-8")
    sections = []

    for block in text.split("\n## ")[1:]:
        title, body = block.split("\n", 1)
        sections.append((title.strip(), body.strip()))

    return sections


def similarity(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    sections = load_sections()
    texts = [title + "\n" + body for title, body in sections]

    start = monotonic()
    vectors = embed(texts)
    elapsed = monotonic() - start

    print(f"Sections: {len(sections)}")
    print(f"Dimensions: {len(vectors[0])}")
    print(f"Indexing time: {elapsed:.3f}s")

    for question in QUESTIONS:
        start = monotonic()
        query = embed([question])[0]

        semantic = sorted(
            [
                (similarity(query, vector), title)
                for (title, body), vector in zip(sections, vectors)
            ],
            reverse=True,
        )

        keyword = sorted(
            [
                (len(words(question) & words(text)), title)
                for (title, body), text in zip(sections, texts)
            ],
            reverse=True,
        )

        print(f"\nQ: {question}")
        print("Semantic:")
        for score, title in semantic[:3]:
            print(f"  {score:.3f}  {title}")

        print("Keyword:")
        for score, title in keyword[:3]:
            if score:
                print(f"  {score}      {title}")
        if not keyword[0][0]:
            print("  No matches")

        print(f"Search time: {monotonic()-start:.3f}s")


if __name__ == "__main__":
    main()

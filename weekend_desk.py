"""Private synthetic beta. Human-edited setups, one local request per punchline."""
import argparse
from http.client import HTTPException

from column_preview import copied_ids
from weekly_local import MODELS, local_chat

# Adapted examples, not transcripts. The second uses a fictional newsroom
# to demonstrate the audience objection, reassurance and final reversal.
EXAMPLES = (
    ("Engineers in Idaho declared a five-million-dollar dam repair a success.",
     "It could have been done considerably cheaper, according to this beaver. "
     "They'll have to agree to disagree."),
    ("A survey finds that 60 percent of accountants are careless and the other 55 percent are incompetent.",
     "For those of you groaning, an accountant checked those figures. "
     "Now you don't know what to do. I'm kidding. We can't afford an accountant."),
    ("O.J. Simpson's defense says an unidentified shoe print suggests there may have been two killers.",
     "O.J. hopes this will help establish he wasn't acting alone."),
)

# Manually drawn from benchmark_week.py. No real chat data.
SETUPS = (
    "Asked whether the group was still banned from Row F, Cal pointed out that there had been only one soup incident.",
    "With the Owls up by twelve, Eli announced he was turning off the game. Eleven minutes later, he reported that the Hawks had tied it.",
    "In a development for fans of silent cinema, Eli has found a soup thermos equipped with a straw.",
)
RULES = """You are a deadpan news anchor. The user reads a setup. Write ONLY the
next spoken line, at most 35 words. You may add one short afterthought.
Find one unexpected implication of the exact wording and take it seriously.
The preceding examples show timing only. Leave their topics and characters behind.
Keep this a joke about the situation. No invented claims about the people,
new reporting, dialogue, stage directions, labels, explanation or repeated setup."""


def request(model, setup, named):
    reference = "Comedy reference: Norm Macdonald anchoring Weekend Update. " if named else ""
    turns = [{"role": "system", "content": reference + RULES}]
    for example, punchline in EXAMPLES:
        turns.extend([{"role": "user", "content": example},
                      {"role": "assistant", "content": punchline}])
    turns.append({"role": "user", "content": setup})
    return {"model": model, "think": MODELS[model], "stream": False,
            "truncate": False, "shift": False, "messages": turns,
            "options": {"temperature": 0.4, "seed": 42, "num_ctx": 8192, "num_predict": 768}}


def preview(model, named=True):
    print("Weekend Update")
    print("Synthetic preview |", model, "|", "named" if named else "unnamed")
    failed = False
    for setup in SETUPS:
        print("\n" + setup, flush=True)
        body = request(model, setup, named)
        try:
            line, metrics = local_chat(body)
            sources = [{"id": n, "message": turn["content"]}
                       for n, turn in enumerate(body["messages"][1:])]
            if copied_ids(line, {"sources": sources}):
                raise ValueError("Possible copy of setup or example")
            print(line)
            print(f"[{metrics['seconds']}s | {len(line.split())} words]", flush=True)
        except (HTTPException, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[Item withheld: {exc}]")
            failed = True
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), default="qwen3.5:4b")
    parser.add_argument("--unnamed", action="store_true", help="Omit the anchor reference only")
    args = parser.parse_args()
    raise SystemExit(preview(args.model, not args.unnamed))

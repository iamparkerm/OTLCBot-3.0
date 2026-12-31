# Experiment 29 | Required model names

Run `python3 rag_names.py` on lab/rag. The only inference dependency is
local Qwen 3.5 4B. Keep JSONL local. Use --resume with the printed report
path after interruption or --review with the same path for offline failures.
Offline tests run with `python3 -m unittest test_rag_names`.

| Arm | Prompt | Inventory names |
|---|---|---|
| A | Experiment 28 | No |
| B | Short | No |
| C | Experiment 28 | Yes |
| D | Short | Yes |

Compare A with C and B with D for the inventory effect. Compare A with B
and C with D for the prompt effect. The short prompt changes several words,
so this cannot isolate a single phrase. All use the same JSON schema, no
tools, one call, thinking off and temperature zero. Inventory is supplied
as a list of candidate names only. No live hardware, search or arithmetic.

Each arm sees the same 12 questions and note sets in balanced arm order.
IDs 17-20 reuse the previously seen questions and reported sections in
alphabetical order. The original ranking was not logged in the summary.
These four share a single fact. IDs 21-24 use new synthetic facts.
IDs 25-28 repeat their questions with missing, unnamed, conflicting
alternatives or partial evidence. Require a unique complete list.

Report each group separately. Names and titles are exact, order-insensitive
with no duplicates. Passed requires both. Empty counts two empty lists.
Guessed counts nonempty model lists on uncertain cases, including partial
answers. Unknown counts names outside the inventory. Invalid responses
and errors fail. A useful improvement should raise supported passes without
increasing guesses or errors. This small diagnostic does not establish
production reliability.

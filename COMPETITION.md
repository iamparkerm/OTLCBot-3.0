# Experiment 32 | Competition at 2,000 sections

Run `python3 rag_competition.py` with local all-minilm. Offline tests:
`python3 -m unittest test_rag_competition`. No Qwen, private notes or
production index. Keep the competition-*.jsonl report local.

| Arm | Related distractors | Selection |
|---|---:|---|
| A | 0 | First three |
| B | 13, one per family | First three |
| C | 248, Experiment 31 at 2,000 | First three |
| D | Same ranking as C | First three distinct passage bodies |

All arms use 17 synthetic source sections plus 1,983 background or
competing sections. A and B replace unused distractor slots with ordinary
synthetic bulletins. B keeps the first district for each family. A to B
changes 13 slots and B to C changes 235. Background text may still match
questions accidentally. The same 20 embedded queries serve all arms.
Three temporary SQLite indexes use the existing sync path. Compute the
full ranking with the same stable dot-product order as rag_index.search.
D keeps the best hit for each exact body string regardless of heading.
No sections are deleted. Distinct wording, including paraphrases, survives.

Primary measure: all required titles in three hits for the 16 questions
that need notes. Report total hits out of 20 required question-title pairs.
Top1 credits any required title at rank one. Decoy_first counts a competing
passage tagged for that question family at rank one. Duplicate_slots counts
redundant hits across the 16 triples. Max_depth is the furthest rank needed
to fill any triple. Compare gained and lost question IDs, especially C to D.
First place cannot change with this filter. Four questions share one title.
This diagnostic measures retrieval on synthetic notes only. A different
district heading can matter in real notes even when the text is repeated.
Do not merge across permission boundaries.

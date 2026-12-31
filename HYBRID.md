# Experiment 33 | Hybrid retrieval

Run `python3 rag_hybrid.py --baseline rag-results/competition-mdd_sl7f.jsonl`
from the lab checkout. Substitute the Experiment 32 filename if needed.
The optional baseline check compares corpus, fixture, embedder and all 20
ordered top-three title lists against D. Results are saved locally even
if the comparison fails. Run `python3 -m unittest test_rag_hybrid` offline.

Use the same synthetic 2,000 sections and 248 distractors as Experiment 32 C/D.
A repeats D with all-minilm. B uses BM25 on title and body with k1=1.2,
b=0.75, lowercased alphanumeric tokens, stop words removed and unique
query terms. Zero scores are omitted. Equal keyword scores break by
hashed source name to avoid rewarding the original sections for appearing
first. A retains the original stable tie rule.

For each ranking keep only the best hit per identical body. C combines
the two distinct rankings by adding 1/(60 + one-based rank) per list
using exact body identity. Absent lexical matches contribute zero.
Use the semantic representative title and semantic order for ties.
All arms take up to three results. No answer model or production data.

Compare relevant first hits and complete coverage separately on the
16 evidence questions. Aim to exceed 10/16 first hits while retaining
at least 15/16 complete sets, checking individual gains and losses.
Report 20 target pairs. Four questions share one required section.
Scores are specific to these previously seen synthetic cases.

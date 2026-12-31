# Experiment 31 | Retrieval at four sizes

Run `python3 rag_scale.py` on lab/rag with local Ollama and all-minilm.
Offline tests use `python3 -m unittest test_rag_scale`. No Qwen, Telegram,
private notes or production index. A local scale-*.jsonl report contains
the top three titles and similarity scores by question and size.

After one embedding warm-up, build a fresh temporary Markdown/SQLite
index at each size using rag_index.sync and search with rag_index.search.
Keep all 17 v2 synthetic sections. Each larger set preserves the smaller
one and adds deterministic background notes. One of every eight additions
is a related passage about a different event or group. The decoy labels
are per question family. Other irrelevant hits can still cause misses.
These short templated notes test growing competition, not an absolute
limit for personal documents. Printing repeated facts in several fictional
districts intentionally creates clusters of similar distractors.

Use all_in_top3 as primary: all required sections in the first three for
each of 16 evidence questions. Top1 checks any required section at rank
one. Target hits count 20 question-section pairs. The distinct count
credits each of 17 required titles once if found for any relevant question.
Four questions share Trail bundle. Direct questions have no required
passages and contribute only to latency. A decoy ahead of any required
section (including a missing one) counts once per affected question.
These counts measure retrieval risk, not generated misinformation.

Index seconds include embedding, database construction and model checks.
Median and nearest-rank p95 milliseconds cover the 20 individual warm
searches including query embedding, model check and in-memory ranking.
They exclude index refresh and answer generation. The single pass is
descriptive. Ties follow insertion order, favoring original sections.

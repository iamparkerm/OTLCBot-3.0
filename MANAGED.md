# Experiment 28 | Running the frozen evaluation

On lab/rag with Qwen and all-minilm available, run
`python3 -m unittest test_rag_managed && python3 rag_managed.py`.
The tests use synthetic v1 cases. The live command indexes v2, runs once
per question and prints the answer list. Keep the JSONL report local.

If interrupted, use `python3 rag_managed.py --resume rag-results/managed-XXXX.jsonl`
with the actual filename. Completed rows, including failures, are retained.
The printed --review command lists answers offline. Use question numbers
for rejection. Append `--reject 2,9` for example or `--reject none` if all
returned answers pass. Missing outputs automatically fail. Follow PLAN28.md.
Review the frozen references locally after the run as needed.
The citation check tests title membership only. A pass does not certify
that every claim follows from the cited text. No live system reads occur.

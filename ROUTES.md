# Experiment 27 | Evidence routing

Run `python3 rag_routes.py` on lab/rag with Qwen and all-minilm installed.
Use `--resume rag-results/routes-XXXX.jsonl` with the printed report name
after interruption. Keep reports local. Optional separate replication with
`--model gpt`. Run offline tests with `python3 -m unittest test_rag_routes`.

Both arms use one tools-off, schema-constrained turn per question. Only the
question and source definitions reach the router. The route arm chooses
one of eight sets, extending Experiment 25's three labels so both arms
can represent identical decisions. The flags arm makes three boolean
selections. Order alternates by question. Python runs selected reads
against synthetic notes and measurements only. Timings cover classification
and validation. No final answer or capacity arithmetic is scored.

Use exact source-set matches out of 20 v1 questions as the primary
comparison. Check Q3 for unnecessary live reads and Q17-20 for missing
measurements. Report the ten supplemental questions separately. They
cover each of the five other source combinations twice. Missed and extra
counts are per source. Invalid responses always fail and trigger no reads.
This measures selection even when retrieval would miss a section.
The v2 holdout remains reserved for Experiment 28.

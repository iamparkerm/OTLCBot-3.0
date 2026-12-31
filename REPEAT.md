# Experiment 30 | End-to-end regression

Run `python3 rag_repeat.py` in the lab checkout. The default baseline is
`rag-results/managed-5zxa2dzc.jsonl` from Experiment 28. Use --baseline to
specify a different location within rag-results for that original report.
Keep reports local. The old report is read only. Resume with --resume and
the new repeat-*.jsonl path. Use the printed --review command offline.
After judging answers by PLAN28.md, append --reject with comma-separated
question numbers or none. Missing outputs fail automatically.

The runner repeats all 20 seen cases with Experiment 28 retrieval, model
digests, schemas, hardware rules, arithmetic and grading. Only the extraction
prompt changes, using Experiment 29 B without inventory. The original runner
is unchanged. Compare Q17-20 against the previous 0/4 and examine the
extracted names as well as verdicts and remaining GiB. Look for changes in
read actions, returned title sets and ordinary outputs. The old report does
not record retrieval rank. Review current answers before grading, without
automatically reusing prior rejection IDs.

This is a regression check on previously examined data. The four hardware
questions share a single bundle. A higher score cannot establish accuracy on
unseen bundles. Offline tests use simulated replies and check that correct
extraction can pass the downstream arithmetic and scoring.

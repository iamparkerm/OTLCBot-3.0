# Experiments 35 and 36 | Passage count and model comparison

From the lab checkout run `python3 rag_depth.py`. Requires local all-minilm,
qwen3.5:4b, gpt-oss:20b and the Experiment 33 report. The default report is
rag-results/hybrid-a8in801s.jsonl. Override it with --source if necessary.
No Telegram, personal files or production changes. This can occupy the
same inference server as the bot, so use a quiet period. Keep reports local.

Recreate the 2,000-section synthetic hybrid index. Verify all top three
titles against Experiment 33 C before using the first 1, 2, 3 or 5 distinct
passages. Use Q5-16. Rotate depth order within each task type. Finish the
48 Qwen calls (thinking off) before the same 48 GPT-OSS calls (low).
One attempt each with the same Experiment 28 prompt, schema and limits.
Use --resume with the new depth-*.jsonl path after interruption. Completed
rows including errors are retained. Review offline with the printed command.

Judge each distinct question and answer once before revealing model or
depth. Reject unsupported claims, wrong premises, incomplete answers,
contradictions and errors. Append --reject with comma-separated answer
numbers or none. Missing answers fail. Coverage requires all reference
passages. Full passes also require accepted substance and the exact set
of reference titles. Score each out of 12, including retrieval failures.
Median generation time includes any model loading on that request.
Report Qwen's highest full pass count, breaking ties by substance, then
fewer passages. Compare GPT-OSS at that same depth. Other comparisons
are exploratory. These repeated cases guide a candidate configuration.
They cannot establish performance on new questions or conversational
Telegram traffic. Test that path separately before deployment.

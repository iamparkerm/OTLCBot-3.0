# Experiment 26 | Final responses after retrieval

Run python3 rag_formats.py from the lab worktree. Default Qwen off, optional
--model gpt for GPT-OSS low. Each model run is a separate local report.
The v1 questions are regression cases. Do not run or load holdout_v2.json
until Experiment 28. Never add either file to knowledge/.

The four arms see the same question and, when relevant, identical scripted
assistant calls and tool responses. Direct questions need no reads. Document
questions use the question as a single query over the synthetic v1 sections
with the original embedding search. Capacity cases also get both simulated
readings. No target titles or keys are included as hints. Outer Python code
chooses the read plan. No planning model runs. Possible retrieval misses
are printed in the summary. This tests final-turn behavior only, not routing.

- A uses the Experiment 25 autonomous JSON prompt with tools offered.
- B requests short prose with the same tools offered.
- C uses A's prompt with tools disabled.
- D uses C's request plus an Ollama JSON schema for the requested fields.

Each arm gets one turn. No retry or execution of extra requests. Arm order
rotates by question. A versus C isolates tool availability at the API level.
C versus D isolates schema enforcement. B is a conversational baseline.

Strict requires a bare JSON object with a nonempty answer and an array of
string citations. Capacity also requires a Boolean fits and integer remaining.
No additional fields. Usable includes a single recognized Markdown fence.
JSON citation counts check titles, not entailment. RAM fields are checked
against four frozen keys. Raw prose is expected in B. Judge it by substance,
not strict format. Record extra tool proposals, empty outputs, generation
limits and transport errors separately. Failed responses stay in denominators.

Reports are private rag-results/formats-*.jsonl. Resume using --resume PATH
and the same model. Do not run two writers on the same report. Review using
--review PATH after all 80 attempts. The reader groups identical answers by
question and omits model and arm labels. It displays the answer field when
possible and raw text for unparseable output. Wording or format can reveal
the arm. Use the substantive criteria from HOLDOUT.md. For RAM require the
correct verdict and remaining balance in the answer itself. Then run
--review PATH --reject 2,5 with the actual incorrect answer numbers, or
--reject none if all reviewable answers pass. Review never edits the report.
Elapsed times cover final generation calls including model load, not indexing.

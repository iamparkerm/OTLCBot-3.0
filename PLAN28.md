# Experiment 28 | Frozen evaluation plan

Use the untouched v2 fixture at 29899d7 once with qwen3.5:4b, thinking off,
temperature zero. No tuning, retries, case overrides or production changes.
No v2 examples used to design the following rules.

* Always retrieve the top three synthetic sections with the existing v1
  embedding search, even on self-contained questions. Record the overhead.
* Request both synthetic memory and inventory only for questions containing
  a capacity cue (GiB, GB, RAM, memory, reserve, fit, free, space) AND a
  model/residency cue (model, loaded, loading, load, resident, residency,
  running, run, kit, both, together), including ordinary plurals. Match whole
  words case-insensitively. Only question text determines this branch.
* One tools-off schema-constrained turn. For ordinary questions return
  answer and title citations. Instruct the model to correct unsupported
  premises, ignore irrelevant notes and cite nothing for direct questions.
  For capacity extract required model names and citations from notes.
  Python validates unique known names and one integer GiB reserve,
  subtracts only missing footprints from available RAM, compares with >=
  and renders the final answer. Reject missing or ambiguous inputs.
* No labels, keys, reference titles or case IDs in prompts or routing.
  Primary score over all questions: human-accepted substance plus required
  evidence coverage, valid structured output, required titles cited and no
  unseen titles (no citations for direct), and exact verdict and signed
  remaining GiB on capacity tasks. Reject unsupported claims, contradictions,
  incorrect calculations, missed premise corrections and incomplete answers.
  Errors count as failures. Separately report substantive accuracy, missing
  sources, retrieval misses, extra reads, exact source sets, latency and
  task breakdown. Extra reads alone do not invalidate a correct answer.
  Review answer text before exposing grades. Timing includes query embedding,
  reads, generation and calculation, excluding one-time startup and indexing.
* This is a single workflow evaluation. Earlier v1 scores are descriptive
  context only. Do not infer a causal improvement across different questions.

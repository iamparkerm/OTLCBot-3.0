# Experiment 25 | Frozen evaluation protocol

Use the original evaluation/holdout_v1.json from 90ba047. The runner checks
its SHA-256 after normalizing line endings. Do not tune prompts or thresholds
on these cases. Corrections to the harness require a separately labeled run.

From the SSH lab worktree, run python3 rag_holdout.py. Both local models run
by default, GPT-OSS low first, then Qwen thinking off. The three arms rotate
within each of 20 questions. Each trial starts with fresh messages. One
shared all-minilm index ranks only the 17 synthetic title/body sections.
Each search returns three sections. The model sees no case metadata or keys.
All readings are simulated. RAM and inventory are separate calls.

Autonomous chooses calls and computes. Guided gets workflow rules and makes
its own calls. For residency it supplies names and unloaded names to Python.
Orchestrated routes the question, then Python runs the selected workflow.
A notes workflow searches once with the question. A capacity workflow also
reads memory and inventory and asks for names from the notes. Python uses the
inventory flags. Both Python paths read the requested reserve from a single
GiB amount in the question and render their own capacity answer. Other tasks
use model-generated answers. Compare whole workflows, not isolated model IQ.

## Scoring before first inference

- Actions require exactly the appropriate set of executed tool types. A
  self-contained question needs none. A document question needs search.
  Residency needs search plus memory and inventory. Distinct repeated
  searches are allowed within the four-call budget. Reject unknown tools,
  duplicate requests or invalid batches before executing anything in them.
- Coverage requires every target section retrieved and both measurements
  for residency. Direct questions have no required evidence. Citations must
  list every target and no unreturned title. Direct answers should cite none.
  Title matching does not establish that individual claims are supported.
- Answered requires a nonempty answer string. For residency the boolean and
  exact remaining integer must also match the frozen key. Eligible means
  all mechanical checks passed. It is not an accuracy score.
- Review every distinct response by question without model or arm labels.
  Accept equivalent words, units and time notation. Require a correct answer
  to every requested part supported by the supplied facts. Reject unsupported
  material additions, unresolved contradictions, false assumptions, or guesses
  presented as documented. A false premise must be addressed. For residency
  require the verdict and correct remaining balance. A clear correction can
  supersede an earlier mistake. Do not penalize harmless style differences.
- Final pass requires eligibility and substantive correctness. Failures and
  stops stay in the denominator. A format error is not proof of a reasoning
  failure. Questions sharing a scenario are not independent estimates.

## Local reports

Save the printed path. Each completed attempt, including failures, is flushed
to rag-results/holdout-*.jsonl. Keep raw reports private. After interruption
use python3 rag_holdout.py --resume PATH with the same model selection.
Do not launch two writers on one report. Use --review PATH offline on the
completed file. The numbered answers omit model and workflow labels.
Use --review PATH --reject 2,5 to mark answer numbers 2 and 5 incorrect
(example only), or --reject none if every displayed answer is correct.
Numbers are specific to a completed file. Review does not alter the file.
Elapsed times include chat and search, excluding shared index construction.
Calls count chat attempts only. Model order and caching can affect latency.

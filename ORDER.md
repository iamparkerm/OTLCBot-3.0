# Experiment 34 | Passage order

Run `python3 rag_order.py` from the lab checkout. The source defaults to
rag-results/hybrid-a8in801s.jsonl. Use --source to select another local
Experiment 33 report. The runner requires arm C to have all targets and
three distinct passage bodies on Q5-16. It reconstructs synthetic notes
from the checked corpus. No new retrieval or production data.

A supplies only required evidence. B puts required evidence first, then
other passages. C reverses the two blocks. Keep relative order within each
block from hybrid retrieval. The original ranking is not a fourth arm.
No labels, reference answers or scores enter the model. Use Experiment
28's normal answer prompt, schema and Qwen settings. The six arm orders
occur twice each. Direct questions need no notes and RAM uses a different
task. Neither enters this comparison.

Keep reports local. If interrupted use --resume rag-results/order-XXXX.jsonl.
Use the printed offline review command to redisplay the answers. Grade
each distinct question-answer pair once without arm labels. Reject unsupported
claims, missed premise corrections, incomplete answers, contradictions or
errors. Append --reject with comma-separated answer numbers (not question
IDs) or none. Missing outputs fail. No model calls during review.

Primary comparison is B versus C substantive gains and losses. Compare
A with B and C to measure the effect of introducing competing passages.
Separately score exact reference title sets to penalize citing distractors.
Full passes require both. One pass on twelve previously seen questions
cannot establish general reliability. Equal totals can mask changed answers.

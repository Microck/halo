# Audit of the Stage 1 training file (2026-12-03)

File: `train_sft.jsonl`, 1,998 rows, sha256 `dc973d783ffe439c0bb00f2367c014a9ba338696cb72a97c536101e3b228baaa`.

## Scripted checks, all 1,998 rows (`python -m scripts.calibrated_cascade.audit`, output in `stage1.json`)

- 0 rows with a problem. Every row has the fixed system prompt, a system/user/assistant shape and a final JSON line whose confidence is on the eight-value grid.
- Every one of the 1,400 work-order responses is graded right against the label the tick-walk verifier recomputes from the order's spec (935 generated texts, 465 rewrites).
- 0 duplicate prompts, 0 training texts among the 900 evaluation items, largest word 5-gram Jaccard between a training order and an evaluation order 0.047 (mean 0.006), 0 question topics shared with the test topics.
- Languages: 1,000 English, 998 French. Statuses: 1,123 scheduled, 277 abstentions, 598 question answers.
- Confidence values are uniform over the grid by construction (231 to 268 rows per value). Stage 1 teaches the field; Stage 2 fits it.

## 100 random rows read by hand (`stage1.sample.jsonl`, seed 1)

42 generated orders, 29 rewrites, 29 questions. The 29 rewrites were read in full or to the end of the facts block; generated orders and questions were read as prompt opening plus final answer line.

Findings, and what was done:

1. Rewrites that add facts the field checker cannot see. The Mistral read-back compares the order's fields, so it passed a rewrite that added "(EDT)" to a 6 March reception (New York is on EST until 8 March), a rewrite that gave an order with a lost reception date an invented call date ("15 avril 2025 à 14h30"), and rewrites that added "closed on weekends and public holidays" to an order that lists its closed days. Each can change the right answer while the label stays the generator's. `frontier.added_claim` now rejects a rewrite that states a year, a zone abbreviation, a UTC offset or a holiday closure that the generated order does not. Applied to all 518 checker-accepted rewrites: 53 more rejected (2 year, 7 zone, 44 holiday), 465 kept.
2. Letter-style rewrites carry placeholders such as `[Customer Name]` and a `Date:` line equal to the reception date. No fact changes; kept.
3. Question rows repeat the base model's own answer (by design, so Stage 1 adds no facts). 22 of 598 answers run past 8 words, 13 past 20, against the "shortest exact answer" instruction; a strict grader marks those wrong whatever they say. Kept: dropping them would leave the questions the base model rambles on out of Stage 1. Several base answers are wrong (for example "Catherine Parr" as Henry VIII's fourth wife); that is intended, the Stage 2 reward is what tells right from wrong.
4. No English text in a French row or the reverse, no response fragment inside a prompt, no row without the system prompt.

## Rewrite cost and rejection log (Nebius Token Factory writer, Mistral checker)

See `rephrased_sft_nebius.summary.json`: 700 orders sent, 465 accepted, 235 rejected (33.6%): weekday dropped or changed 90, holiday rule added 44, site zone 28, restated duration 25, dependency 16, reception time 9, duration 8, zone claim added 7, other 8. Writer `Qwen/Qwen3-30B-A3B-Instruct-2507` on Nebius: about $0.07 for 700 calls, $0.00015 per accepted row. Checker `mistral-large-2512`: about EUR 0.53, EUR 0.0011 per accepted row. Token counts of the first 197 calls were lost with the interrupted process; the totals scale the 503 recorded calls.

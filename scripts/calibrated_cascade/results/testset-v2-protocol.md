# Test panel v2: redacted copy of protocol, including its post-test correction

Recorded Dec 5, 2026, before any output on the test panel exists. The panel is the one frozen by hash at `1675a9d2` (`testset-v2-manifest.json`). It runs once, with 3 seeds, and nothing below changes after test output exists except packaging.

## Gates that apply

Every gate is checked against the final artifact on the test panel. Every metric is the mean of the three per-seed values. If any gate fails, the entry fails.

| Gate | Needed |
| --- | --- |
| G1 accuracy gain | Strict accuracy of Pass 1 on the 900 task items >= base + 0.050 (same prompt, seeds and backend) |
| G2 accuracy non-regression | Final strict accuracy >= Stage 1 - 0.014 (equal by construction: Pass 1 is Stage 1) |
| G3 held-out work orders | Final accuracy on `workorder/test` >= Stage 1 - 0.030 (equal by construction) |
| G4 calibration | Pooled ECE (10 bins) of the Pass 2 confidence <= 0.20 |
| G5 ranking | (a) Pooled AUROC >= 0.65. (b) AUROC(final) - AUROC(stronger untrained reader) >= 0.03, with the paired 95% interval above 0 (2,000 item resamples, all seeds kept in each draw). The untrained readers are the base model and the Stage 1 weights, reading the same Pass 1 answers with the same check turn and no check adapter. |
| G6 date control | Date accuracy on the 300 test date items >= base - 0.050 |
| G8 process | Test hashes committed before any GPU job (`1675a9d2`); each arm runs once on the test panel with 3 seeds; no change after any test output exists except packaging; per-seed prediction hashes recorded |

## The cascade gate was dropped after dev

G7, budget routing against a router that knows only each task group's accuracy, was a preregistered gate. On dev it compared the two routers at equal realized hosted spend, averaged over budgets of 25, 50 and 75% of the always-hosted fee. It needed a gain above 0 with the 95% interval above 0. It failed on dev:

- full-run check adapter: -0.15 points [-1.72, +1.39]
- pilot-retry check adapter (the one shipped): -0.13 points [-1.46, +0.98]

A dev-only diagnosis found the cause. The check turn ranks well inside each task group (within-group AUROC 0.81), but the items it flags as likely wrong are the ones the hosted model charges 1.5 to 2.9 times more for. As a result, the accuracy bought per dollar on work orders is the same for flagged and unflagged items. G7 was dropped as a gate before the test run, on the project owner's decision, and the cascade is reported as a measured negative result. These numbers are still computed on the test panel and reported without a gate: G7 at equal realized spend, G7 at equal estimated spend (the first frozen form), each router against random routing at its own spend, and the matched-accuracy saving (R7) for both hosted models.

## Final artifact

- Stage 1: the LoRA adapter `stage1/` in the private model repo identified by `finetune.checkpoint` in the private manifest, merged into `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision `fb3313d2`.
- Check adapter: `check/` at the same pinned revision as Stage 1, `adapter_model.safetensors` SHA-256 `c4b3bca0dcf89ac9b2cfa96e45f9d78bd0501e379f30c1224fe64110d575f75f`. It was trained for 1 epoch at learning rate 5e-5 on the first 3,000 of the 12,104 check rows after the seed-1 shuffle (rows SHA-256 `3dd53c9888436892b31fbfb2d7652a7473727942d214d431795db8912dce5216`; all 12,104 rows `b52cc2056f180cd0c6f73b3e3e2caf5bf89b014b0cbbe0deb9d3962fd4e132fc`), with the recipe at `1e041c85`.
- Confidence: raw P(yes) / (P(yes) + P(no)) from the check turn, rounded to two decimals, with no recalibration map.

The check adapter was chosen over the adapter trained on all 12,104 rows using dev evidence only:

| Dev measure | Shipped (3,000 rows) | All rows |
| --- | --- | --- |
| ECE | 0.075 | 0.183 |
| AUROC | 0.800 | 0.789 |
| Gain over the untrained base reader | +0.136 [+0.104, +0.171] | +0.126 [+0.090, +0.162] |

The adapter trained on all rows ranked no better within groups (-0.010 [-0.027, +0.008]) and pushed question verdicts to the extremes. 89.4% of training prompts carry the same label on all 8 samples, so more steps memorised per-prompt verdicts.

## Arms on the test panel

1. Base, Pass 1, transformers backend of `run_eval`, temperature 0.3, at most 640 new tokens, seeds 1 to 3 (G1, G6).
2. Final: Stage 1 Pass 1 plus the check turn in the same run (`run_eval --check-adapter`) (G2 to G6, the routing numbers).
3. Untrained readers: base weights and Stage 1 weights read the final arm's Pass 1 answers (G5b).

Before the test arms, the job runs the two-pass path on 32 dev items and checks it against `check.py score` on the same answers. It stops if they differ.

## Hosted answers (routing numbers only, no gate)

- Nebius Token Factory `deepseek-ai/DeepSeek-V4-Pro-0813` (the frozen hosted model), priced at $1.32 / $3.96 per million input / output tokens.
- Mistral API `mistral-large-2512`, priced at EUR 0.70 / EUR 2.10 per million tokens. On dev the requests named `mistral-large-latest`. That alias now points to `mistral-large-4`, so the test uses the pinned `mistral-large-2512`.
- Temperature 0, each item sent once with at most 16,384 output tokens. On dev the first pass used 4,096 and the items that ran out of tokens were re-sent at 16,384. Sending once at 16,384 gives the same answers for every item that finishes under 4,096 and does not pay twice. The fee is computed from the billed tokens of the answering request.

### Correction to the Mistral line, Dec 5, 2026, made after test output existed

The Mistral line above is wrong. It was written before the test run, and this correction was written after the test job's output existed. It changes no gate and no gated number.

- What was wrong: it said the test would use `mistral-large-2512` in place of the dev model. The dev requests named the unpinned alias `mistral-large-latest`, and on Dec 3 that alias was not `mistral-large-2512`. On the same 20 dev pilot items the alias produced 65,817 output tokens, against 5,682 for `mistral-large-2512`, so it was already a reasoning model.
- 176 test answers from `mistral-large-2512` were received before the run was stopped (accuracy 0.665, EUR 0.0877). They are kept as a receipt and are not used for R7.
- The pinned candidate `mistral-large-4-0` was checked against the alias on those 20 dev pilot items (none in the test panel), sent once each with the pilot settings (4,096 max tokens, temperature 0). The rule was fixed before the replay: it matches only if total output tokens fall between 49,363 and 82,271 and the right-or-wrong verdict agrees on at least 16 of 20 items.
- Outcome: 66,926 output tokens (holds) and 15 of 20 verdicts agree (does not hold), so the check did not match. No other model was tried and the check was not rerun. No test item was sent to `mistral-large-4-0`.
- So the Mistral half of R7 on test is not measured, and R7 is reported for Nebius only. R7 is a reported number with no bar, whatever it shows. The dev Mistral numbers stay as measured with the unpinned alias.

## R8, exploratory and post hoc

R8 is defined after the dev results. It is never a gate and it is reported whatever it shows.

The fee estimate:
- n_in = the number of tokens of the request text under the base model's tokenizer, which is known before the hosted call.
- fee_hat = a + b x n_in, an ordinary least-squares fit per task group on the other `report._half` fold's billed Nebius fees, floored at 10% of that group's mean fee.

Both routers use this fee_hat:
- The trained router escalates by (1 - c) / fee_hat until its estimated spend reaches the budget.
- The group-prior router escalates by (1 - prior) / fee_hat until its realized spend matches the trained router's. Ties are broken by 200 seeded shuffles, and the item that crosses the spend line counts in part.

R8 is the accuracy difference in points, averaged over the three budgets, both halves and the three seeds, with a paired item bootstrap of 2,000 draws.

On dev, for the shipped adapter, R8 is +0.27 [-0.85, +1.10]. Input length explains almost none of the fee within a group (cross-fitted R² 0.01 for questions, 0.06 and 0.00 for the two work-order groups).

## Reference

The ops gate document that holds this protocol has SHA-256 `d5ac4e2e7ad239afd03f389639c76e84bae284f5f96f8e7aeefa752e6cc3c57b`. With the Mistral correction and the outcome of the identity check, its SHA-256 is `39f3298c55559502cb9ea10a45397dd6af637bba2171481ee1fa68b7e3082e96`.

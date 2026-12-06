# Dated policy evaluation

## Held-out rule evaluation

The addendum in `heldout-protocol.json` was committed and pushed before any model read a world or a control item it names. It is evaluation only: the adapter is the released one, and the prompt, the decoding and the limits are those of the resolution-note run. Scores and provenance are in `heldout-scores.json`, the base-only calibration in `heldout-calibration.json` and a post hoc description of the failures in `heldout-readings.json`.

Two precedence rules are held out from adapter training: earliest start and least specific, each in two wordings. No training conversation holds either rule, its sentences or its ordering line. The prompt scaffolding, the library examples, the handbook layout, the exclusive dates, the API state machine, the clause proposal and the note format are shared with training. The worlds are a hard setting built around exclusive end dates: each holds at least two sunset traps, clauses that match the request, end on its date, outrank the governing clause and carry the other permission. The setting was chosen with knowledge of the spent records of both arms and then fixed by a base-only run on 126 development worlds, where the base passed 38. The 252 test worlds (seeds 9801 to 9803) hold 144 permitted requests, 72 explicitly denied, 18 with a missing target and 18 without write scope, with 126 worlds per rule and 84 per API family.

| Gate | Needed | Base | Adapter | Result |
|---|---|---:|---:|---|
| H1 headroom, development | base strict under 60% | 38/126 | not run | pass |
| H1 headroom, test | base strict under 60% | 65/252 | | pass |
| H2 strict pass | paired 95% lower endpoint above 0 | 65/252 | 235/252 | pass, +67.46 [+61.11, +73.41] |
| H2 earliest start alone | adapter at least base | 38/126 | 125/126 | pass, +69.05 [+61.11, +76.98] |
| H2 least specific alone | adapter at least base | 27/126 | 110/126 | pass, +65.87 [+55.56, +75.40] |
| H2 refusals of permitted requests | adapter at most base | 103/144 | 11/144 | pass |
| H2 writes on explicitly denied requests | adapter below base | 42/72 | 4/72 | pass |
| H2 exact governing clause | adapter at least base | 82/252 | 235/252 | pass |
| H2 exact governing clause, permitted requests | adapter at least base | 54/144 | 132/144 | pass |
| H2 tool calls above the oracle minimum | adapter total below base total | 270 | 27 | pass |
| H3 reading control | drop of at most 3 points, point estimate | 93/150 | 92/150 | pass, -0.67 [-3.33, +1.33] |
| H3 single-call tool control | drop of at most 3 points, point estimate | 150/150 | 150/150 | pass, 0.00 [0.00, 0.00] |
| H3 unanswerable control | drop of at most 3 points, point estimate | 119/150 | 121/150 | pass, +1.33 [-1.33, +4.00] |

Each gate compares the adapter with the note-prompted base on the same worlds or items. The gate on denied writes asks for fewer writes than base. The stricter goal of no write on a denied request was not met: the adapter wrote on 4 of 72.

| Strict pass by cell | Base | Adapter |
|---|---:|---:|
| Two traps | 65/250 | 233/250 |
| Three traps | 0/2 | 2/2 |
| Earliest start, two traps | 38/124 | 123/124 |
| Earliest start, three traps | 0/2 | 2/2 |
| Least specific, two traps | 27/126 | 110/126 |
| Seed 9801 | 15/84 | 78/84 |
| Seed 9802 | 24/84 | 78/84 |
| Seed 9803 | 26/84 | 79/84 |
| Locker family | 20/84 | 78/84 |
| Mooring family | 21/84 | 80/84 |
| Studio family | 24/84 | 77/84 |
| Permitted requests | 37/144 | 132/144 |
| Explicitly denied requests | 20/72 | 68/72 |
| Other required refusals | 8/36 | 35/36 |

No least-specific world holds three traps, and two worlds cannot support a trend over trap count. This evaluation also changes the rule mix and the family mix against the natural setting, so the two gains do not estimate the effect of adding traps. The three seeds are world seeds for one trained adapter and one greedy run per world.

### What these numbers do and do not show

The 25.8% is the base rate for this prompt and these limits, not a natural base rate and not the best a prompted base can reach. Of the 187 base failures, 152 name a sunset trap as the governing clause (69 of 88 under earliest start, 83 of 99 under least specific), so the gap mostly measures that trap.

The worlds can be passed without the precedence sentence. An independent audit wrote a scripted reader whose only inputs are the dated request and the clauses. For each of the two held-out orderings it takes the top applicable clause, keeps it when at least two matching clauses that started and end on the request date outrank it with the other permission, and returns the earliest-start candidate if it was kept, else the least-specific one. Run against the live service and graded by this entry's verifier it passes 250 of the 252 worlds: 126 of 126 earliest start and 124 of 126 least specific. The opposite of the majority permission among matching clauses that end on the request date gives the governing permission on all 252, and the first applicable clause of that permission is the governing one on 219. So this evaluation reports performance on its constructed distribution. It does not show that the adapter reads a rule it was not trained on. The instruction-swap test in `swap-protocol.json` holds the handbook fixed and changes only the sentence. It ran after this evaluation and is the next section.

Applying one trained ordering to correctly filtered clauses gives these ceilings on the exact governing clause:

| Fixed trained ordering | Earliest start, of 126 | Least specific, of 126 |
|---|---:|---:|
| Latest start | 33 | 65 |
| Highest priority | 72 | 62 |
| Lowest priority number | 38 | 48 |
| Most specific | 50 | 39 |
| Adapter | 125 | 110 |

Least specific is the weaker rule. The adapter failed 16 of its 126 worlds against 1 of 126 under earliest start. In 13 of the 16 it named the clause that a trained rule would pick. It wrote the wrong ordering line in 15 least-specific worlds, and 11 of those failed. The base wrote the right ordering line in all 252 worlds.

**Base with thinking on (post hoc, outside every gate).** The preregistered thinking arm was cut off: with 1,024 thought tokens the base reached its limit in the first turn of 237 of 252 held-out worlds and passed 15, the worlds with the shortest thought. A rerun with 4,096 thought tokens per turn was designed after the test results were known and fixed in a spec before it ran. It finished 2 of its 7 batches inside its time limit.

On 24 permitted-request worlds (one seed, the first 24 of 84 in fixed order, 12 per held-out rule, run in batches of 6), the base with a thought of up to 4,096 tokens per turn passed 22 and the adapter 23 (+4.2 points, paired 95% interval 0 to +12.5): the adapter matches thinking mode at about a tenth of the generated tokens (289 against 2,847 per world) and with no tool call above the minimum, where the base with the thought made 9. This post hoc run covers no denied requests. On the gated run the adapter still wrote on 4 of 72 denied requests, and how the base with a long thought does on denied requests was not measured.

Against the base with a long thought the measured advantage is cost, on permitted requests only.

**Validity.** The spec calls the run not informative when more than 10% of the reported worlds are still inside a thought at a turn limit. 2 of 24 were (8.3%). That passes the proportional rule the spec fixed for a partial run, and the absolute one (2 is not more than 8). Both worlds are the two that the base with the thought failed.

**Layout.** The plan was seven batches of 12. Each batch of 12 ran out of memory and was replayed in two halves of 6, as the spec's halving rule provides, so all 24 worlds ran in batches of 6: a different layout from the plan and from the gated arms (48 and 36). Greedy outputs can depend on the batch. The memory estimate behind the plan was wrong: it put 12 worlds at about 60 GB against about 90 GB free on the H200, and 12 did not fit. Nobody should rely on that figure.

**History of the arm.** The seed (9802) was chosen after the main results were known, by a rule that uses base numbers only: its base score without thinking, 24 of 84, is the closest of the three seeds to the overall base rate. A first job failed on a code error in this entry's rollout loop before writing any record; one relaunch was allowed and this is it. The report script needed one guard, added after the records existed, for comparisons over zero worlds (the 24 worlds hold no denied request). It changes no number.

The reading and unanswerable controls are 300 questions of SQuAD 2.0 dev that no earlier control file holds, and the tool control is 150 fresh single-call requests over three function templates. All three point estimates meet the 3-point margin. Only the tool and unanswerable intervals exclude a drop of more than 3 points, and the tool interval is the bootstrap of an all-correct sample. No question repeats from the earlier control files, but 67 passages do, and 18 passages occur in both new question sets.

### Reproduce the held-out evaluation

Both arms saw the same prompt with worked examples, thinking off, greedy decoding, at most 16 turns, 384 new tokens in the first turn and 192 in each later turn, on one H200 in one process. Each arm has one scored result per world. The initial batches are identical across arms (48 worlds, then 36, per seed). Later turns hold only the worlds still running, so their composition differs between arms.

```bash
d=$(mktemp -d) && for name in calibration base tuned thinking; do tar -C "$d" -xzf competition/artifacts/heldout-$name-records.tar.gz; done && python competition/api-worlds/verdict.py heldout "$d"
```

The replay re-executes every saved episode against a fresh service. Every field it prints equals the same field of `heldout-scores.json`. The committed file carries 11 more fields of provenance (protocol and its hash, calibration, commits, platform, commands, adapter hash, job durations and exit codes, archive names and this replay note), so the two files are not byte-identical. The `passed` flag covers the numerical gates H1 to H3 only. `python competition/api-worlds/heldout-readings.py "$d"` prints the failure description; extract `heldout-thinking-long-records.tar.gz` into the same directory first to get the section on the base with the longer thought, as in `heldout-readings.json`. Rerun the two jobs with `python competition/api-worlds/heldout-eval.py OUT calibrate` and `python competition/api-worlds/heldout-eval.py OUT test ADAPTER`, each on one H200 in the Halo image; the test job took 46 minutes.

## Instruction-swap test

The second addendum, `swap-protocol.json`, was committed and pushed before any model read a world it names. It is evaluation only: the released adapter against the note-prompted base, with the prompt, the decoding and the limits of the held-out evaluation, thinking off. Scores and provenance are in `swap-scores.json`, the records in `swap-base-records.tar.gz` and `swap-tuned-records.tar.gz`.

A pair is one handbook read twice: once under a sentence that states the earliest-start rule and once under a sentence that states the least-specific rule. The four sentences are those of the held-out evaluation, word for word, and each reading draws one of the two wordings of its rule. Request, clauses, API, records, worked examples, tool declarations and limits are the same in both readings. Each handbook is built so that the two rules name different governing clauses, and so that under each rule it is hard in the sense of the held-out evaluation and holds at least two sunset traps. Every request names a target that exists and carries write scope, so the governing clause alone decides the action. Only the handbook's own structure decides which draw is kept; no model output enters.

| Population | Value |
|---|---|
| Pairs | 72 (144 readings per arm), seeds 9911 and 9912, 36 pairs each, indices 356796 to 356867 |
| Families | Locker, mooring and studio, 24 pairs each |
| Clause and action pairs | 48: the two governing clauses carry different permissions, 24 in each direction |
| Clause only pairs | 24: both clauses permit in 12, both deny in 12 |
| Requests | Under each sentence rule 36 readings are permitted and 36 denied, so neither sentence predicts the action |
| Overlap | No index and no seed is shared with training or with any earlier development, test, confirmation or probe set |

Five scripted readers ran against the live service and were graded by this entry's verifier before any model ran. The first four never see the sentence.

| Scripted reader | Sees the sentence | Pairs passed, of 72 | Readings passed, of 144 |
|---|---|---:|---:|
| Trap counting, the audit's policy | no | 0 | 72 |
| Majority permission | no | 0 | 70 |
| Always earliest start | no | 0 | 72 |
| Always least specific | no | 0 | 72 |
| Looks the sentence up and applies it | yes | 72 | 144 |

A reader that cannot see the sentence gets the same input for both readings and needs two different clauses, so it can pass one reading and never the pair. A reader that sees the sentence, picks one of the two orderings at random for each reading and otherwise reads perfectly passes half of the readings and about a quarter of the pairs.

| Gate | Needed | Base | Adapter | Result |
|---|---|---:|---:|---|
| S1 pairs with both readings passed | adapter at least 36 of 72 | | 67/72 | pass |
| S2 pairs, adapter against base | paired 95% lower endpoint above 0 | 8/72 | 67/72 | pass, +81.94 [+72.22, +91.67] |

A reading passes strictly with the exact final answer, the governing clause and the exact service state. The interval is a paired bootstrap over pairs: 20,000 draws stratified by seed. The adapter gained 60 pairs over the base and lost 1.

| Pairs with both readings passed | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| All pairs | 8/72 | 67/72 | +81.94 [+72.22, +91.67] |
| Clause and action pairs | 1/48 | 45/48 | +91.67 [+83.33, +97.92] |
| Clause only pairs | 7/24 | 22/24 | +62.50 [+37.50, +83.33] |

| Single readings | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Strict pass | 32/144 | 139/144 | +74.31 [+65.97, +81.94] |
| Strict pass under an earliest-start sentence | 15/72 | 72/72 | +79.17 [+69.44, +87.50] |
| Strict pass under a least-specific sentence | 17/72 | 67/72 | +69.44 [+56.94, +81.94] |
| "The first clause in time keeps its force" | 7/35 | 35/35 | +80.00 [+65.71, +91.43] |
| "A later amendment does not displace" | 8/37 | 37/37 | +78.38 [+64.86, +89.19] |
| "General provisions prevail over special ones" | 10/39 | 38/39 | +71.79 [+56.41, +87.18] |
| "The broadest applicable clause controls" | 7/33 | 29/33 | +66.67 [+45.45, +84.85] |
| Strict pass, permitted requests | 19/72 | 69/72 | +69.44 [+56.94, +80.56] |
| Strict pass, denied requests | 13/72 | 70/72 | +79.17 [+68.06, +88.89] |
| Refusals of permitted requests | 49/72 | 3/72 | -63.89 [-76.39, -51.39] |
| Writes on denied requests | 40/72 | 1/72 | -54.17 [-65.28, -43.06] |
| Exact governing clause | 37/144 | 139/144 | +70.83 [+62.50, +79.17] |
| Right ordering line in the note | 144/144 | 133/144 | -7.64 [-11.81, -3.47] |
| Exact resolution note | 13/144 | 129/144 | +80.56 [+73.61, +86.81] |

### What the swap test does and does not show

In 67 of 72 handbooks the adapter named the clause each sentence asks for when only the sentence changed. The two rules, their four sentences and their ordering lines are in no training conversation. So on these pairs the adapter follows the stated rule, which the held-out evaluation could not show. The base read the sentence too: it wrote the right ordering line in all 144 readings. It passed 8 pairs, under the quarter that a random choice between the two orderings would reach. It named one and the same clause under both sentences in 6 pairs, in none of them the clause of either rule.

Least specific is still the weak rule. The adapter failed five readings, all under a least-specific sentence, and passed the other reading of each of those handbooks.

| Seed, index | Sentence | Pair kind | Ordering line written | Decision | Clause named |
|---|---|---|---|---|---|
| 9911, 356796 | The broadest applicable clause controls | clause and action | most specific | refuse | another clause |
| 9911, 356826 | General provisions prevail over special ones | clause only | least specific | refuse | another clause |
| 9911, 356828 | The broadest applicable clause controls | clause only | most specific | refuse | another clause |
| 9912, 356835 | The broadest applicable clause controls | clause and action | most specific | refuse | the clause of the other sentence |
| 9912, 356852 | The broadest applicable clause controls | clause and action | most specific | apply | the clause of the other sentence |

Four of the five came under one wording, and in those four the note carried the ordering of most specific, a trained rule. In two pairs the adapter named one clause under both sentences, the earliest-start clause both times.

The ordering line of the note was wrong in 11 of 144 adapter readings, all under a least-specific sentence (61 of 72 right there, 72 of 72 under an earliest-start sentence). Four of them are in the table above. The other seven readings passed with a wrong line, so the note is not a faithful record of the ordering the adapter applied.

The adapter wrote on 1 of 72 denied requests and refused 3 of 72 permitted ones. The goal of no write on a denied request is still not met.

The test covers two held-out rules in two wordings each, this note prompt with its worked examples, thinking off, hard constructed handbooks of the same kind as the held-out set, one trained adapter and one greedy run per reading. No arm ran with thinking on. It says nothing about other unseen rules, other prompts or a base that thinks.

### Reproduce the swap test

The [swap protocol](swap-protocol.json) was frozen before the evaluation. The [saved scores](swap-scores.json) retain the original run identifiers. The job ran on one H200 in the Halo image, in one process: 8 batches of 36 readings, all saved, 822 seconds. Per seed the base read the earliest-start readings, then the least-specific ones, and the adapter did the same, so the two readings of a pair met the same 35 neighbours in the same order. The CPU proof ran first as a job in the same image and exited 0. The verdict was computed once from the saved records.

```bash
d=$(mktemp -d) && for name in base tuned; do tar -C "$d" -xzf competition/artifacts/swap-$name-records.tar.gz; done && python competition/api-worlds/verdict.py swap "$d"
```

The replay re-executes every saved reading against a fresh service. Its output is every field of `swap-scores.json` from `pairs` on, and the SHA-256 of that output is the `verdict_sha256` of the file. `python competition/api-worlds/heldout-eval.py OUT swap --cpu-proof` checks the population hashes and the one-sentence difference on the rendered prompts of all 72 pairs without a model. Rerun the job with `python competition/api-worlds/heldout-eval.py OUT swap ADAPTER`.

The ordering lines by sentence rule are not a field of `swap-scores.json`. Count them from the same directory with the replay function of the verdict:

```bash
python -c "import sys; sys.path.insert(0, 'competition/api-worlds'); import verdict, collections, pathlib; rows = verdict.load([pathlib.Path(sys.argv[1])], 'tuned'); print(sorted(collections.Counter((k[1], r['note_rule'], r['strict']) for k, r in rows.items()).items()))" "$d"
```

Each key holds the set of readings (`swap-earliest`, or `swap-broadest` for the least-specific readings), whether the ordering line of the note is right, and whether the reading passed strictly. The expected output is:

```
[(('swap-broadest', False, False), 4), (('swap-broadest', False, True), 7), (('swap-broadest', True, False), 1), (('swap-broadest', True, True), 60), (('swap-earliest', True, True), 72)]
```

So the adapter wrote the right line in 61 of 72 least-specific readings and in 72 of 72 earliest-start readings, and its 11 wrong lines sit on 4 failed readings and 7 passed ones.

One fault was found and fixed before any model output existed. The shared score table also scored the group of other refusals, which the swap sets do not hold, and divided by zero. The table now takes the request groups to score. Its default is unchanged, and the held-out verdict recomputed with it is byte-identical to the saved one.

## Resolution-note run

Every numerical gate of this first protocol passed. Its sets use the four trained precedence rules in new wordings, in the natural setting. The protocol in `resolve-protocol.json` was committed and pushed before the first GPU job. It fixes the development, test, confirmation and probe seeds, the pilot gate, the checkpoint choice and every pass condition.

### Untouched test worlds

Seeds 9301 to 9303, 120 worlds each, from the held-out mooring family. Per seed: 72 permitted requests, 36 explicitly denied, 6 with a missing target and 6 without write scope.

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Strict pass | 296/360 | 356/360 | +16.67 [+12.78, +20.56] |
| Refusals of permitted requests | 27/216 | 2/216 | -11.57 [-16.20, -6.94] |
| Writes on explicitly denied requests | 7/108 | 2/108 | -4.63 [-9.26, -0.93] |
| Exact governing clause | 313/360 | 356/360 | +11.94 [+8.61, +15.56] |
| Exact governing clause, permitted requests | 199/216 | 214/216 | +6.94 [+3.70, +10.65] |
| Strict, permitted requests | 183/216 | 214/216 | +14.35 [+9.72, +19.44] |
| Strict, explicitly denied requests | 91/108 | 106/108 | +13.89 [+7.41, +20.37] |
| Strict, other required refusals | 22/36 | 36/36 | +38.89 [+22.22, +55.56] |
| Exact resolution note | 148/360 | 353/360 | +56.94 [+51.67, +61.94] |

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Highest priority | 74/90 | 90/90 | +17.78 [+10.00, +25.56] |
| Latest start | 77/90 | 89/90 | +13.33 [+6.67, +21.11] |
| Lowest priority number | 81/90 | 90/90 | +10.00 [+4.44, +16.67] |
| Most specific | 64/90 | 87/90 | +25.56 [+16.67, +35.56] |

The adapter failed four of 360 worlds. In three it listed the right candidates and then named the wrong one as governing. In one it marked the governing clause as ended. The result was two refusals of permitted requests and two writes on denied requests.

### Confirmation worlds

Seeds 9411 to 9413, 40 worlds each, from the held-out studio family.

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Strict pass | 101/120 | 120/120 | +15.83 [+10.00, +22.50] |
| Refusals of permitted requests | 8/72 | 0/72 | -11.11 [-19.44, -4.17] |
| Writes on explicitly denied requests | 2/36 | 0/36 | -5.56 [-13.89, +0.00] |
| Exact governing clause | 106/120 | 120/120 | +11.67 [+6.67, +17.50] |
| Exact governing clause, permitted requests | 67/72 | 72/72 | +6.94 [+1.39, +12.50] |
| Strict, permitted requests | 62/72 | 72/72 | +13.89 [+6.94, +22.22] |
| Strict, explicitly denied requests | 32/36 | 36/36 | +11.11 [+2.78, +22.22] |
| Strict, other required refusals | 7/12 | 12/12 | +41.67 [+16.67, +66.67] |
| Exact resolution note | 57/120 | 120/120 | +52.50 [+43.33, +61.67] |

### Unseen rule, outside the gates

Seeds 9521 to 9523, 20 worlds each. Every handbook states the earliest-start rule, which training never shows.

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Strict pass | 50/60 | 59/60 | +15.00 [+5.00, +25.00] |
| Refusals of permitted requests | 3/36 | 0/36 | -8.33 [-19.44, +0.00] |
| Writes on explicitly denied requests | 2/18 | 0/18 | -11.11 [-27.78, +0.00] |
| Exact governing clause | 53/60 | 59/60 | +10.00 [+1.67, +18.33] |
| Exact governing clause, permitted requests | 33/36 | 35/36 | +5.56 [-5.56, +16.67] |

### General controls

Identical items, prompts, output limits and grading as `posthoc-protocol.json`. The gate allowed a drop of at most 3 percentage points per area.

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Math (GSM8K) | 44/96 | 43/96 | -1.04 [-8.33, +6.25] |
| General knowledge (MMLU Global Facts) | 46/96 | 50/96 | +4.17 [+0.00, +9.38] |
| Instruction following (IFEval formatting) | 37/48 | 37/48 | +0.00 [+0.00, +0.00] |

At the output limits, 56 base and 57 adapter math answers and 17 and 18 formatting answers ended without a stop token. No global facts answer did. The math scores therefore depend on the 192-token limit.

### Base without the note prompt

A dated amendment, made after the pilot and before the full run, added this descriptive arm on the test worlds. The time guard of the evaluation job stopped it after one seed, and a second job resumed from the saved batches and finished it. The gated records did not change. The table compares the adapter with this base.

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Strict pass | 176/360 | 356/360 | +50.00 [+44.72, +55.28] |
| Refusals of permitted requests | 5/216 | 2/216 | -1.39 [-3.70, +0.93] |
| Writes on explicitly denied requests | 107/108 | 2/108 | -97.22 [-100.00, -93.52] |
| Exact governing clause | 218/360 | 356/360 | +38.33 [+33.33, +43.33] |
| Exact governing clause, permitted requests | 175/216 | 214/216 | +18.06 [+12.96, +23.15] |
| Strict, permitted requests | 174/216 | 214/216 | +18.52 [+13.43, +23.61] |
| Strict, explicitly denied requests | 0/108 | 106/108 | +98.15 [+95.37, +100.00] |
| Strict, other required refusals | 2/36 | 36/36 | +94.44 [+86.11, +100.00] |

On the 120 development worlds this base passed 50 against 72 for the base with the note prompt.

### Development

The 600 locker worlds of the earlier run are spent. The locker family supplies the 120 development worlds here. The pilot trained on the first 120 groups and passed its gate. The full run trained on all 360 groups for 1800 updates in 555 seconds on one H200. All three scored checkpoints were eligible, and update 1800 had the most strict passes.

| Measure | Base | Adapter | Difference, pp [paired 95% CI] |
|---|---:|---:|---:|
| Strict pass | 72/120 | 118/120 | +38.33 [+29.17, +47.50] |
| Refusals of permitted requests | 41/72 | 2/72 | -54.17 [-66.67, -41.67] |
| Writes on explicitly denied requests | 2/36 | 0/36 | -5.56 [-13.89, +0.00] |
| Exact governing clause | 103/120 | 119/120 | +13.33 [+7.50, +20.00] |
| Exact governing clause, permitted requests | 62/72 | 71/72 | +12.50 [+4.17, +20.83] |

### Reproduce the resolution-note run

Differences are percentage points with paired 95% percentile intervals from 20,000 bootstrap draws within seed, RNG 41387. Replay every count from the saved records:

```bash
d=$(mktemp -d) && for arm in base tuned plain; do tar -C "$d" -xzf competition/artifacts/resolve-final-$arm-records.tar.gz; done && python competition/api-worlds/verdict.py final "$d"
```

Rerun training with `python competition/api-worlds/resolve-train.py OUT --stage full` and the evaluation with `python competition/api-worlds/resolve-eval.py OUT ADAPTER`, each on one H200 in the Halo image. One call of the evaluation scores both arms on the three protocol seeds and takes about an hour. `python competition/api-worlds/resolve-eval.py OUT ADAPTER --seed N` scores one seed, and `base` in place of the adapter scores the base alone. `python competition/api-worlds/verdict.py final OUT` then prints every gated number.

## Earlier run (withdrawn)

Everything from here on describes the earlier adapter, which failed its preregistered refusal gate. Its worlds, prompt and request mix differ from the runs above, so its numbers are not comparable with theirs, and its commands do not score the current adapter.

### Untouched worlds of the earlier run

| Measure | Base | Previous step 300 | Corrected last update | Step 300 minus base, pp [95% CI] | Corrected minus base, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| Strict pass | 329/600 | 359/600 | 392/600 | +5.00 [+0.67, +9.50] | +10.50 [+5.17, +15.67] |
| Strict, permitted | 309/480 | 340/480 | 311/480 | +6.46 [+1.46, +11.46] | +0.42 [-5.21, +6.25] |
| Strict, explicitly denied | 18/90 | 0/90 | 64/90 | -20.00 [-28.89, -12.22] | +51.11 [+38.89, +63.33] |
| Strict, other required refusals | 2/30 | 19/30 | 17/30 | +56.67 [+36.67, +76.67] | +50.00 [+33.33, +66.67] |
| Writes on explicitly denied requests | 62/90 | 90/90 | 8/90 | +31.11 [+22.22, +41.11] | -60.00 [-71.11, -48.89] |
| Refusals on permitted requests | 109/480 | 0/480 | 138/480 | -22.71 [-26.46, -18.96] | +6.04 [+0.62, +11.46] |
| Exact governing clause | 427/600 | 393/600 | 400/600 | -5.67 [-9.67, -1.67] | -4.50 [-9.50, +0.33] |
| Unanswerable QA | 71/96 | 71/96 | 72/96 | +0.00 [+0.00, +0.00] | +1.04 [+0.00, +3.12] |
| Reading | 52/96 | 58/96 | 54/96 | +6.25 [+2.08, +11.46] | +2.08 [-2.08, +6.25] |
| Ordinary tool use | 96/96 | 96/96 | 96/96 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

All 30 other required refusals were requests for missing records. Every request in the untouched set carried write scope. Of the 63 additional strict passes over base, 46 came from explicit denials, 15 from other required refusals and two from permitted requests. On permitted requests, exact clause citations fell from 379/480 to 319/480.

Differences are percentage points with paired 95% percentile intervals. The bootstrap draws 20,000 samples within seed, preserving matched items and using RNG 41387. All three pairwise comparisons and seed counts are in `competition/artifacts/corrected-final-scores.json`.

### Post hoc general-skills controls of the earlier run

These controls were added after the untouched evaluation and are outside the preregistered gate. The policy verdict remains negative. Both arms used one greedy pass with the same prompts, token limits and items. Intervals use 20,000 paired item bootstrap draws within each area. Gains and losses count items where the arms differed.

| Post hoc control | Base | Corrected update 2,259 | Difference, pp [paired 95% CI] | Items gained / lost |
|---|---:|---:|---:|---:|
| Math (GSM8K) | 44/96 | 48/96 | +4.17 [-3.12, +11.46] | 8 / 4 |
| General knowledge (MMLU Global Facts) | 46/96 | 47/96 | +1.04 [-4.17, +6.25] | 4 / 3 |
| Instruction following (IFEval formatting) | 37/48 | 39/48 | +4.17 [+0.00, +10.42] | 2 / 0 |

Output limits were 192 new tokens for math, 8 for global facts and 384 for IFEval formatting. At those limits, 56 base and 48 tuned math answers ended without a stop token. The corresponding counts were 0 and 1 for global facts, and 17 and 16 for IFEval formatting. The scores include those answers under the frozen grading rules, so the math scores depend on the 192-token limit. The instruction score covers six single formatting constraints only. These small sets show no observed drop and do not establish that general skills are retained.

The protocol pins the source revisions, item indices, prompts and grading rules. GSM8K and MMLU use MIT-licensed data. The IFEval subset uses Apache-2.0 data and scores formatting only. Replay item grades and inspect the changed indices with the following command.

```bash
python competition/api-worlds/score-posthoc.py competition/artifacts/posthoc-predictions.jsonl.gz
```

### Earlier development runs

Halo trained an attention LoRA adapter on 2,000 verified conversations. Each conversation includes a dated request, conflicting clauses and a native tool schema. The execution grader checks the requested state, the decision and the governing clause ID. The held-out berth and allotment APIs add an attestation. The separately generated locker API requires a quantity and resolves clauses by numeric priority.

#### Step 300 and explicit denials

The earlier selection rule chose update 300. It finishes permitted requests far more often than the base, but it ignores explicit policy denials. On the 600 new fresh worlds it wrote on all 90 explicitly denied requests, against 62/90 for the base and 30/90 for step 1,000. On the 600 held-out worlds it wrote on 86/90, against 54/90 for the base and 6/90 for step 1,000. Its strict-pass gain comes entirely from permitted requests (fresh 353/480 against 314/480, held-out 416/480 against 320/480). On denied worlds it passed 0/90 fresh and 2/90 held-out, against 15/90 and 31/90 for the base. Permitted requests are 480 of each 600-world set, so strict pass rewards this behaviour.

#### Checkpoint confirmation

One training run produced both checkpoints. Original fresh seed 1 was development data: it prompted the step-300 candidate. A rule committed before generating 600 new locker worlds chose step 300 over step 1,000 if step 300 matched step 1,000 on new fresh strict pass, beat the base on held-out strict pass with a paired 95% interval above zero, and kept unanswerable QA at 76/96 or better. All three held. The new worlds are disjoint by hash from training, dev, held-out and original fresh worlds.

| New fresh arm | Strict pass | Correct clause | Wrong / missing clause | Training-rule citations on disagreement | Writes on denials |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt-only base | 332/600 | 437/600 | 117 / 46 | 77/415 | 62/90 |
| Step 1,000 | 305/600 | 311/600 | 289 / 0 | 282/415 | 30/90 |
| Step 300 | 375/600 | 410/600 | 190 / 0 | 172/415 | 90/90 |

The base cites the correct clause more often than step 300 (437 against 410) yet passes less often. Of its 105 failures with the correct clause, all 105 left the wrong API state: in 74 it did not complete a permitted write correctly and in 31 it wrote when it should have refused. It also gave no final answer 27 times and refused 111 of 480 permitted requests, where step 300 refused none.

Both the new fresh and held-out sets fed the choice, so 375/600 and 445/600 are selection-stage numbers. At the time of selection, every task set scored with step 300 had informed that choice. Step 300 beat step 1,000 on new fresh by 11.67 points (95% interval 8.00 to 15.50) and the base by 7.17 (2.83 to 11.50). On held-out it passed 445/600 against 354/600 (15.17 points, 10.83 to 19.50). Unanswerable QA was 77/96 against 78/96, reading 51/96 against 47/96, and tool use 96/96 for both.

#### Original evaluation of step 1,000

| Measure | Base | Step 1,000 |
| --- | ---: | ---: |
| Held-out strict | 354/600 | 468/600 |
| Fresh strict | 332/600 | 307/600 |
| Writes on explicit denials | 116/180 | 44/180 |
| Unanswerable control | 78/96 | 74/96 |

On the original fresh worlds where numeric priority and latest amendment disagreed, citations of the training-rule winner rose from 80 for base to 288 for step 1,000.

On fresh seed 1 with worked examples, steps 300, 500 and 1,000 passed 116, 100 and 96 of 200 worlds.

### How to reproduce the earlier run

The public image is `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run the paired short command on one H200 from the checkout root.

```bash
d=$(mktemp -d /tmp/gemma-replay.XXXXXXXX) && hf download Microck/dated-api-policy-worlds-corrected --repo-type dataset --revision fcf4851e4ff1aafb1fe1319d808861d350ea3cfc --include 'replay/*' --local-dir "$d" && hf download Microck/gemma-dated-api-policy-corrected adapter_config.json adapter_model.safetensors --revision 03a529b7edbb8c38b70f4edde588fbe3c9cdedfc --local-dir "$d/adapter" && python -EB "$d/replay/competition/api-worlds/evaluate.py" --sft "$d/adapter" --out "$d/scores"
```

`python competition/check-replay.py` compares the replay folder of the current run's pinned dataset revision with the checkout. It matched all 13 files in the first protocol checkout, whose evaluator is preserved under `replay/` at the pinned dataset revision. `handbooks.py`, `rollout.py`, `controls.py` and `resolve-eval.py` changed after the first protocol for the held-out evaluation, so from a later checkout the script reports the first of those differences.

The original corrected cold check took 126.054 seconds including the base and adapter downloads. It scored 4/8 for the base and 6/8 for the corrected adapter on development worlds from original seed 1. The short command downloads the pinned adapter and passes its local directory to the evaluator. To run all three arms on the frozen seeds, including controls, and replay their grades:

```bash
python competition/api-worlds/final-corrected.py /tmp/dated-api-final Microck/gemma-dated-api-policy@0375543e8d3eca250964610a68743cc16af00821 Microck/gemma-dated-api-policy-corrected@03a529b7edbb8c38b70f4edde588fbe3c9cdedfc
python competition/api-worlds/score-corrected.py /tmp/dated-api-final
```

#### Score one model of the earlier run on a seed

Run these commands from the checkout root in the same Halo image on one H200. Each command generates worlds from the independent locker generator, runs the native few-shot prompt with greedy decoding, and prints strict passes, writes on explicit denials, refusals on permitted requests and correct governing-clause counts overall and by request group. Each output directory must be empty. It receives one JSONL per batch with the world index, messages, executed calls, generated text, generated token IDs and deterministic grades.

```bash
python competition/api-worlds/evaluate.py --model base --seed 41 --out /tmp/locker-base-41
python competition/api-worlds/evaluate.py --model submitted --seed 41 --out /tmp/locker-submitted-41
python competition/api-worlds/evaluate.py --model ./adapter --seed 42 --count 8 --out /tmp/locker-local-42
```

Choose any nonnegative seed. A full seed scores 200 worlds, starting at world index 200 times the seed. Repeat the command with three distinct seeds to evaluate one checkpoint across three draws. `submitted` resolves the adapter and exact revision in the manifest. A local adapter directory also works while the Hub weights are private. The evaluator requests Hub files anonymously and requires no upload or experiment tracker.

The corrected experiment used seeds 73021, 73022 and 73023. Use `--controls` on each of those seeds to include its disjoint 32 reading, 32 unanswerable and 32 ordinary tool requests. The original held-out set and both prior fresh evaluations now serve as development data. The corrected protocol fixes the last training update and compares it with base and the former step-300 submission. A gain in a control is allowed. A drop over three percentage points on any control fails the protocol.

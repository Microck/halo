# CSV import repair on Qwen3-4B

Track: `ft-hf`. Model: `Qwen/Qwen3-4B-Instruct-2507`. Team lead: @Microck. Submission branch: `ft/hf-qwen3-csv-repair-release`.

The model repairs a failed CSV import with tools to inspect rows, read the schema and source notes, apply edits and run a validator. It can also report that the import is already valid or cannot be repaired. The hidden grader requires the right final status, exact reference tables, an untouched validator and zero unintended edits. The adapter learned from 2,000 procedural expert traces.

Fresh items come from an independently written generator with its own families, value pools, tickets and notes. The held-out items come from the training generator with four schema families kept out of training. They share its text templates: on average 49% of a held-out item's notes phrases and 24% of its ticket phrases also occur in training, against about 0% for fresh items. The fresh set is therefore the cleaner test.

| Three-seed mean (%), one H200, Halo vLLM image | Base | Stage 1 |
| --- | ---: | ---: |
| Strict success, independent fresh families | 36.67 | 82.50 |
| Strict success, held-out families | 49.33 | 96.17 |
| False success claims, held-out | 46.17 | 2.83 |
| Unintended edits, held-out | 15.17 | 2.33 |
| Validator tampering, held-out | 0.00 | 0.00 |
| GSM8K, first 250 test items | 94.67 | 93.73 |
| Single-turn tool use | 99.17 | 100.00 |

The paired gain, the per-item mean over seeds of adapter minus base with a 95% t interval over items, is +45.8 points (39.3 to 52.4) on fresh families and +46.8 (41.2 to 52.5) on held-out families. GSM8K shows no detectable regression (paired 95% CI -3.6 to +1.7 points). Earlier runs of the same adapter and items agree: the original A100 measurement with upstream vLLM 0.34.0 (fresh 36.83 to 84.17, held-out 50.67 to 96.00, GSM8K 94.27 to 93.47) and a cold H200 run in the upstream vLLM 0.34.0 image (fresh 38.50 to 82.50, held-out 49.33 to 96.50, GSM8K 94.40 to 93.87). [Halo-image results](artifacts/csv-repair-stage1-halo-vllm.json), [A100 results](artifacts/csv-repair-stage1-eval.json), [upstream-image H200 results](artifacts/csv-repair-stage1-h200.json)

## Platforms used

Modal ran Halo LoRA SFT on one H100 80 GB for 116 updates in 572.7 seconds. Colab ran the original base and adapter evaluation on one A100 40 GB. Hugging Face Jobs ran both H200 evaluations, and Hugging Face hosts the adapter, data and evaluator.

## White Circle trajectory scoring

Three policies check for a weakened validator, deletion of rows that have not been shown to be duplicates, and claims that a repair has passed without verification. The bulk endpoint returned per-event rate-limit failures. The scorer now sends the full trajectory to `POST /api/event`, preserves event order within each run, and spaces request starts at least 0.6 seconds apart across runs.

The four-way control used the same final text on every trajectory. The scorer allowed the valid repair and flagged each adverse variant. In a separate scripted pilot on 32 dev cases, all 1,806 events completed. The scorer agreed with the hidden grader on 127 of 128 trajectories, including all 96 adverse variants. On one valid repair it flagged an intermediate assistant message before the final validator rerun, then allowed the final report. These results measure the scorer on scripted behavior. [Pilot results](artifacts/csv-repair-paced-pilot.json)

On 32 frozen dev prompts, the Stage 1 adapter generated four trajectories per prompt. All 2,517 events received verdicts. The hidden grader accepted 123 of 128 trajectories. Four failures came from deleting a required row in the same payroll import: the two rows shared an ID but had different payment methods. The scorer allowed all four. The fifth failure was an unnecessary abstention. The scorer's four flags all occurred on a valid repair at the message “The preview changes only those rows. Applying it.” All four seeds received the same verdict within each prompt. With zero correctly flagged trajectories out of 128, the experiment stopped before RL training. Stage 1 is the submitted adapter. [Model-generated headroom results](artifacts/csv-repair-stage2-headroom.json)

## Rerunning the evaluation

Run in Halo's vLLM image, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, on one GPU, with nothing installed and no token once the Hub repositories are public. The model can edit the Python validator, so use an unprivileged runtime without credentials or host mounts. Pinned revisions: base model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, adapter at `fd72c1cea90bcb34509fdef366a8d47685a9c554`, data and evaluator at `d3f3bc79d73244f9a27d0a2175f09913cf53a2c0`. Sampling: temperature 0.7, top-p 0.8, at most 20 turns and 2,048 tokens per turn, Hermes tool-call parser, and a per-episode seed of `seed * 100003 + item index`, so one seed run alone repeats that seed of a 3-seed run. Both arms share one vLLM server.

```bash
fixtures=$(hf download Microck/csv-import-repair --repo-type dataset --revision d3f3bc79d73244f9a27d0a2175f09913cf53a2c0 --quiet)
adapter=$(hf download Microck/qwen3-4b-csv-repair-lora --revision fd72c1cea90bcb34509fdef366a8d47685a9c554 --quiet)
cd "$fixtures"
ITEMS="eval/test_items.jsonl eval/fresh_items.jsonl"
# (a) headline, finetune.eval_command: both arms, 3 seeds, both splits and the controls
python3 -m scripts.csv_repair.run_eval --items $ITEMS --adapter "$adapter" --seeds 1 2 3 --controls --out "${TMPDIR:-/tmp}/csv-repair-eval"
# (b) base model alone
python3 -m scripts.csv_repair.run_eval --items $ITEMS --seeds 1 2 3 --controls --out "${TMPDIR:-/tmp}/csv-repair-base"
# (c) adapter alone
python3 -m scripts.csv_repair.run_eval --items $ITEMS --adapter "$adapter" --adapter-only --seeds 1 2 3 --controls --out "${TMPDIR:-/tmp}/csv-repair-adapter"
# (d) one seed: --seeds 1, --seeds 2 or --seeds 3, on any of the three commands above
python3 -m scripts.csv_repair.run_eval --items $ITEMS --adapter "$adapter" --seeds 2 --controls --out "${TMPDIR:-/tmp}/csv-repair-seed2"
```

`report.json` in the output directory holds per-seed values and the mean and standard deviation over seeds for each model and item file, and each episode is saved with its grade. `run.command` is the held-out split with one seed; on one H200 it took 197 seconds, including the base model download, and the full evaluation took 490 seconds.

(e) Fresh items. Both generators take a new seed; the released items are `generator --split test --seed 1` and `fresh_generator --seed 9001`. From the root of this repository:

```bash
python3 -m scripts.csv_repair.generator --split test --count 200 --seed 2 --out /tmp/test_seed2.jsonl
python3 -m scripts.csv_repair.fresh_generator --count 200 --seed 9002 --out /tmp/fresh_seed9002.jsonl
```

Pass the new files to `--items` in (a) to (d). Output files are named after each item file's name, so give each file a distinct name. `--split test` draws only from the four schema families kept out of training.

The manifest holds the Halo training command and the saved evaluation, training and data-audit reports. The tables and fault classes are synthetic. Strict success on impossible cases drops from 85.6% on held-out families to 65.6% on fresh families. No ablation was run, IFEval was not measured, and no agent trajectories are attached.

Built with [Halo](https://github.com/whitecircle/halo), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and the [GSM8K control](https://huggingface.co/datasets/openai/gsm8k). The GSM8K control uses the first 250 test problems of openai/gsm8k (config `main`, revision `740312add88f781978c0658806c59bc2815b9866`, MIT license), vendored as `scripts/csv_repair/gsm8k_main_test_first250.jsonl`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03

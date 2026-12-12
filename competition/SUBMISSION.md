# CSV import repair on Qwen3-4B

Track `ft-hf`, `Qwen/Qwen3-4B-Instruct-2507`. Public-fork branch [`ft/hf-qwen3-csv-repair-release`](https://github.com/Microck/halo/tree/ft/hf-qwen3-csv-repair-release). Team lead: @Microck.

Halo trained a Qwen LoRA adapter on 2,000 procedural expert traces. The model inspected rows, read source notes, applied edits and ran a validator. It could also report an already valid or irreparable import. Strict success required the correct status, exact tables, an untouched validator and zero unintended edits.

On one H200 in the Halo vLLM image, strict success rose from **36.67% to 82.50%** on independently generated fresh families and from **49.33% to 96.17%** on held-out families. Both arms used seeds 1, 2 and 3, temperature 0.7, top-p 0.8, up to 20 turns and 2,048 tokens per turn. The paired gains were +45.8 points (95% interval 39.3 to 52.4) and +46.8 (41.2 to 52.5). GSM8K fell from 94.67% to 93.73% on its first 250 items (interval -3.6 to +1.7 points). [Halo-image results](artifacts/csv-repair-stage1-halo-vllm.json) · [Earlier A100](artifacts/csv-repair-stage1-eval.json) · [Upstream-image H200](artifacts/csv-repair-stage1-h200.json)

The tables and faults were synthetic. On held-out items, 49% of notes phrases and 24% of ticket phrases also occurred in training, against about 0% on fresh items. Impossible-case success fell from 85.6% on held-out families to 65.6% on fresh ones. The experiment included no ablation or IFEval measurement.

## Why training stopped at Stage 1

Stage 2 would have used reinforcement learning with White Circle policy flags, so the flags first had to separate good repairs from bad ones. The White Circle bulk endpoint returned per-event rate-limit failures. The scripted pilot used paced, ordered events. White Circle agreed with the hidden grader on 127 of 128 trajectories, including all 96 adverse variants, but flagged an intermediate message on one valid repair before allowing the final report. [Scripted pilot](artifacts/csv-repair-paced-pilot.json)

On model-generated trajectories, the hidden grader accepted 123 of 128. Four failures deleted a required payroll row. The two rows shared an ID but had different payment methods. White Circle flagged none of the four deletions. The fifth failure was an unnecessary abstention. White Circle raised four flags, all on a valid repair at its preview message. Verdicts agreed across all four seeds within each prompt. With zero genuine flags, training stopped before RL. [Model-generated trajectories](artifacts/csv-repair-stage2-headroom.json)

## Reproduction

Run `finetune.command` from the checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The H100 job took 10.21 minutes including startup, with 572.7 seconds of training. For evaluation on H200, run `finetune.eval_command` once. It scores both arms with `--seeds 1 2 3` on both splits and runs the controls.

The optional single-seed held-out check took 197 seconds, including the base model download. The fixtures and adapter files were already cached. The full evaluation took 489.9 seconds with the base cached. The evaluator allowed the model to edit the Python validator. Use an unprivileged runtime without credentials or host mounts. Anonymous downloads require public Hub files. [Full evaluation, separate arms, seeds and fresh items](artifacts/rerun-evaluation.md)

Use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` for this [manifest](submission.yaml) command.

```bash
fixtures=$(hf download Microck/csv-import-repair --repo-type dataset --revision d3f3bc79d73244f9a27d0a2175f09913cf53a2c0 --quiet) && adapter=$(hf download Microck/qwen3-4b-csv-repair-lora --revision fd72c1cea90bcb34509fdef366a8d47685a9c554 --quiet) && cd "$fixtures" && python3 -m scripts.csv_repair.run_eval --items eval/test_items.jsonl --adapter "$adapter" --seeds 1 --out "${TMPDIR:-/tmp}/csv-repair-run"
```

Colab ran the initial evaluation, and Hugging Face Jobs ran the H200 evaluations. The experiment reused Qwen, Halo and the GSM8K test set.

## Platforms used

- Modal ran the 20-step pilot and [two epochs of Halo SFT](artifacts/csv-repair-stage1-training.json) on one H100 using the [CSV repair recipe](../examples/sft/qwen3/qwen3-4b-csv-repair-lora.yaml) and [training script](../scripts/training/sft.py).
- Lovable generated the results site from two build prompts (the site, then the explorer) and hosts it. Its interactive explorer shows this entry's 7 measured points, each linked to its source file. [Results page](https://white-halo-results-atlas.lovable.app/ft-hf).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03

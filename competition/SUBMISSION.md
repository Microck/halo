# Submission

`ft-mistral` · `mistralai/Ministral-3-8B-Instruct-2512-BF16` · Nebius best use. Team lead: @Microck. Branch: `ft/mistral-calibrated-cascade-release-v3`.

On the same Stage 1 answers, reader AUROC rose from 0.656911 for the stronger untrained reader to 0.818917 for the trained check, a gain of 0.162007 (paired 95% interval 0.127525 to 0.197870).

## Method

Stage 1 writes an English or French scheduling or knowledge answer. A second LoRA reader sees the request and that exact answer, then estimates whether it is right. Its confidence is the probability mass of the yes tokens divided by the combined mass of yes and no, rounded to two decimals. The check adapter is disabled during answer generation. Controls use only the answer pass. Both adapters are pinned at `3d417ad071019dc53dd4642e19c8397bdb4e0ca6`, under `stage1/` and `check/` respectively.

Stage 1 used Halo SFT and a 1,998-row source. The check stage used one epoch of SFT on 3,000 labeled Stage 1 samples: 2,209 from Modal vLLM rollouts and 791 from HF Jobs. Labels come from the deterministic graders. The pilot retry was selected on dev, not on the confirmation panel.

## Confirmation v3

One H200, 900 new task items and 540 controls, three evaluation seeds. ECE uses ten bins. The AUROC gain interval resamples 900 paired items 2,000 times keeping all three seeds together.

| Measure | Reference | Final |
|---|---:|---:|
| AUROC, stronger untrained / trained | 0.656911 | 0.818917 |
| Strict task accuracy, base / final | 0.285556 | 0.395556 |
| Strict task accuracy, Stage 1 / final | 0.395556 | 0.395556 |
| Held-family work orders, Stage 1 / final | 0.373333 | 0.373333 |
| Task ECE, base stated / trained check | 0.708300 | 0.066774 |
| Date accuracy, base / final | 0.652222 | 0.640000 |

A [post-hoc check](../scripts/calibrated_cascade/results/confirm-v3/baseline-check.txt) found that constant confidence scored a lower ECE than the trained check despite telling no answer from another, so ECE alone is not the headline (see the [writeup](https://huggingface.co/spaces/Microck/ministral-calibration-writeup)).

The manifest's `run.command` is the separate two-arm check on 18 dev items, timed end to end on the same H200 with artifacts pre-cached: 195.416 seconds. `finetune.eval_command` scores the full v3 panel.

## Scope

The historical routing gate failed on dev (pilot retry -0.13 points [-1.46, +0.98]; full -0.15 [-1.72, +1.39]) and was dropped before v2. On v2, equal realized spend gave -0.83 [-1.66, +0.22]; equal estimated spend gave +2.58 [+1.52, +3.65]. No Mistral R7 was measured. The v2 process gate failed. An answer-length reader fitted on dev also cleared the v2 numerical calibration gates. V3 measures calibration and accuracy, not deployment savings. Nebius supplied rewrite candidates and historical hosted answers, not v3 answers. QA uses Mintaka (CC-BY-4.0); work orders are synthetic.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03

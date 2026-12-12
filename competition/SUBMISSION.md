# Ministral confidence calibration with Nebius and Modal

`ft-mistral` · `mistralai/Ministral-3-8B-Instruct-2512-BF16` · Nebius and Modal best use. Team lead: @Microck. Branch: [`ft/mistral-calibrated-cascade-release-v3`](https://github.com/Microck/halo/tree/ft/mistral-calibrated-cascade-release-v3).

A second LoRA adapter, the check, reads Ministral's own answer and estimates whether it is right. On the same Stage 1 answers, its AUROC was **0.819**, against 0.657 for the stronger untrained reader, the base model used as reader (Stage 1 as reader scored 0.629). The gain was 0.162 (paired 95% interval 0.128 to 0.198).

## Method

Stage 1 writes an English or French scheduling or knowledge answer. A second LoRA reader sees the request and that exact answer, then estimates whether it is right. Its confidence is the probability mass of the yes tokens divided by the combined mass of yes and no, rounded to two decimals. The check adapter is disabled during answer generation. Controls use only the answer pass. Both adapters are pinned at `3d417ad071019dc53dd4642e19c8397bdb4e0ca6`, under `stage1/` and `check/` respectively.

Stage 1 used Halo SFT and a 1,998-row source. The check stage used one epoch of SFT on 3,000 labeled Stage 1 samples from two rollout sources. Labels come from the deterministic graders. The pilot retry was selected on dev, not on the confirmation panel.

## Confirmation v3

One H200, 900 new task items and 540 controls, three evaluation seeds. Expected calibration error (ECE) uses ten bins. The AUROC gain interval resamples 900 paired items 2,000 times keeping all three seeds together.

| Measure | Reference | Final |
|---|---:|---:|
| AUROC, stronger untrained / trained | 0.656911 | 0.818917 |
| Strict task accuracy, base / final | 0.285556 | 0.395556 |
| Strict task accuracy, Stage 1 / final | 0.395556 | 0.395556 |
| Held-family work orders, Stage 1 / final | 0.373333 | 0.373333 |
| Task ECE, base stated / trained check | 0.708300 | 0.066774 |
| Date accuracy, base / final | 0.652222 | 0.640000 |

A [post-hoc check](../scripts/calibrated_cascade/results/confirm-v3/baseline-check.txt) found that constant confidence scored a lower ECE than the trained check despite telling no answer from another, so ECE alone is not the headline (see the [writeup](https://huggingface.co/spaces/Microck/ministral-calibration-writeup)).

## Reproduction

To rebuild both stages, start with the [Stage 1 recipe](../examples/sft/ministral3/ministral3-8b-calibrated-cascade-lora.yaml) on H100. Download the [pinned training rows](https://huggingface.co/datasets/Microck/ministral3-8b-calibrated-cascade-data/blob/e89b3d387731e911d04899e8edc9b7d2308e9586/train/train_sft.jsonl), check the [receipt](../scripts/calibrated_cascade/results/run-provenance.json) and use seed 1 for three epochs. The selected checkpoint was 369.

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` from the checkout root.

```bash
mkdir -p data/calibrated_cascade
hf download Microck/ministral3-8b-calibrated-cascade-data train/train_sft.jsonl --repo-type dataset --revision e89b3d387731e911d04899e8edc9b7d2308e9586 --local-dir /tmp/ministral-data &&
echo 'dc973d783ffe439c0bb00f2367c014a9ba338696cb72a97c536101e3b228baaa  /tmp/ministral-data/train/train_sft.jsonl' | sha256sum -c - &&
cp /tmp/ministral-data/train/train_sft.jsonl data/calibrated_cascade/train_sft.jsonl &&
python scripts/training/sft.py examples/sft/ministral3/ministral3-8b-calibrated-cascade-lora.yaml --output_dir=/mnt/halo/checkpoints/stage1 --report_to=none
```

The [check recipe](../examples/sft/ministral3/ministral3-8b-calibrated-cascade-check-lora.yaml) used seed 1 and [one epoch on the first 3,000 shuffled rows](../scripts/calibrated_cascade/results/testset-v2-protocol.md). The [training command](submission.yaml#L115) starts from published Stage 1. To train both stages from scratch, merge your checkpoint 369 instead. The [H200 training step](../scripts/calibrated_cascade/results/check-training.json) took 516 seconds, including trainer startup.

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for the [full evaluation](submission.yaml#L119). [paired_eval.py](../scripts/calibrated_cascade/paired_eval.py) runs both arms and seeds 1, 2 and 3 in one invocation. The optional [18-item dev check](submission.yaml#L57) took [195.416 seconds](../scripts/calibrated_cascade/results/confirm-v3/receipt.json) on the same H200 with artifacts cached.

[Verification](../scripts/calibrated_cascade/release_result.py) compares the original frozen template, at the source commit recorded in the [confirmation receipt](../scripts/calibrated_cascade/results/confirm-v3/receipt.json), with the [verified tree](https://github.com/Microck/halo/tree/9ee168ce6b0b4d517f296506b7d4cfb37eb4aded). Later metadata and documentation edits fall outside that comparison.

## Scope

The historical routing gate failed on dev (pilot retry -0.13 points [-1.46, +0.98]; full -0.15 [-1.72, +1.39]) and was dropped before v2. On v2, equal realized spend gave -0.83 [-1.66, +0.22]; equal estimated spend gave +2.58 [+1.52, +3.65]. No Mistral R7 was measured. The v2 process gate failed. An answer-length reader fitted on dev also cleared the v2 numerical calibration gates. V3 measures calibration and accuracy, not deployment savings. QA uses Mintaka (CC-BY-4.0); work orders are synthetic.

## Platforms used

- [Nebius and Mistral](../scripts/calibrated_cascade/frontier.py) supplied the writer and checker. Nebius proposed 700 rewrites. Mistral checked the fields and 465 passed, leaving 235 rejected. Token counts cover 503 calls per side, so [costs are estimates](../scripts/calibrated_cascade/results/rewrites-summary.json). Nebius also supplied 900 answers for the [historical v2 comparison](../scripts/calibrated_cascade/results/testset-v2-run/code/hosted.py). No hosted calls entered v3.
- [Modal](../scripts/calibrated_cascade/modal_train.py) ran Stage 1 on one H100 and served vLLM rollouts through [run_eval.py](../scripts/calibrated_cascade/run_eval.py). Of the [3,000 selected examples](../scripts/calibrated_cascade/results/check-training.json), 2,209 came from Modal and 791 from HF Jobs.
- HF Jobs ran check training and the [full confirmation evaluation](../scripts/calibrated_cascade/results/confirm-v3/full/result.json) on H200. The evaluation took 2,018.97 seconds.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03

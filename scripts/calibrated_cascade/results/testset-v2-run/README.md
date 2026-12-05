# Test panel v2: records of the one test run

HF Jobs recorded one evaluation job (stage `t1`, one H200). Its local code archive matches `git archive 94a945f1`. The post-output Mistral protocol correction is in `34cfc5c6`. The process gate failed. The recorded job ran 11:52:04 to 12:33:53 UTC on Dec 5, 2026.

## Contents

- `code/`: sanitized copies of the scorers and job plan; original private bytes are preserved separately. The substitutions below affect paths and private identifiers, not the measured rows.
- The original R7 scorer was changed after output to skip an absent provider; `code/r7-change.diff` describes the private original, before path sanitization.
- `code/hosted.py`: sanitized copy of the last runner. The two worker-count changes occurred after output. There are 900 recorded Nebius answers and 176 Mistral answers; only Nebius is used for test R7. Hosted collection needs credentials in the process environment.
- `records/final/` and `records/base/`: the job's `run_eval` output for each arm. This is one row per item, seed and sample (`responses-seed*.jsonl`), the graded rows (`graded-seed*.jsonl`) and `summary.json`.
- `records/pyes-*.jsonl`: P(yes) of the trained check adapter and of the two untrained readers on the final arm's Pass 1 answers.
- `records/timing.json` and `env.json` are selected job metadata. Step logs, including the original panel-hash check, are in the private evidence archive and are not tracked here.
- `records/jobs.json`: stage-keyed, redacted HF Jobs receipts. Times, image, billed minutes and per-job credits are retained; private job and source locators are omitted.
- `records/front/frontier_nebius_test.jsonl`: the hosted Nebius answers reduced to `id`, `model`, `cost` and `correct`, the only fields the scripts read. The answer text is not committed. The full file has SHA-256 `76938bab4b037e9d26a1f69d008f7ecf613dc458d3d3c1ee1d50297fe8cf6322`.
- `records/gates.json`, `testscore.json`, `testscore.txt`, `r7.txt`, `r8.json`: the outputs as first computed.

## Recompute

Run from the root of the checkout with Python 3.12 and NumPy. The scoring scripts import the shared code from this checkout. Archived plans refer to the private checkpoint through `CHECKPOINT_REPO` and `CHECKPOINT_REV`; neither is needed for CPU scoring.

```bash
D=scripts/calibrated_cascade/results/testset-v2-run
# G1, G2, G3, G6, G8: rewrites records/gates.json
uv run --no-project --python 3.12 python $D/code/gates.py $D/records
# G4, G5a, G5b, ungated G7 and the readers: rewrites records/testscore.json
PYTHONPATH=. uv run --no-project --python 3.12 --with numpy python $D/code/devscore.py \
  --graded $D/records/final --front $D/records/front/frontier_nebius_test.jsonl \
  --trained $D/records/pyes-trained.jsonl --reader base=$D/records/pyes-base.jsonl \
  --reader stage1=$D/records/pyes-stage1.jsonl --draws 2000 --out $D/records/testscore.json > /tmp/testscore.txt
# R7 (Nebius only): compare with records/r7.txt
PYTHONPATH=. uv run --no-project --python 3.12 python $D/code/r7.py $D/records/final $D/records/pyes-trained.jsonl $D/records/front test
git diff --exit-code $D/records
```

R8 also needs the panel files and the base tokenizer. Build the panel with the command in `../testset-v2-manifest.json`, which downloads Mintaka. Then run:

```bash
V=data/calibrated_cascade/v2
PYTHONPATH=. uv run --no-project --python 3.12 --with numpy --with tokenizers --with huggingface_hub python $D/code/r8.py \
  --graded $D/records/final --front $D/records/front/frontier_nebius_test.jsonl \
  --items $V/test_orders.jsonl $V/fresh_orders.jsonl $V/qa_test.jsonl \
  --trained $D/records/pyes-trained.jsonl --draws 2000 --out $D/records/r8.json
```

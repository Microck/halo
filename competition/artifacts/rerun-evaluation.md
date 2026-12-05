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

`report.json` in the output directory holds per-seed values and the mean and standard deviation over seeds for each model and item file, and each episode is saved with its grade. On one H200, `run.command` took 197 seconds for the held-out split with one seed. This included the base model download. The fixtures and adapter files were already cached. The full evaluation reused the cached base model and took 490 seconds.

(e) Fresh items. Both generators take a new seed; the released items are `generator --split test --seed 1` and `fresh_generator --seed 9001`. From the root of this repository:

```bash
python3 -m scripts.csv_repair.generator --split test --count 200 --seed 2 --out /tmp/test_seed2.jsonl
python3 -m scripts.csv_repair.fresh_generator --count 200 --seed 9002 --out /tmp/fresh_seed9002.jsonl
```

Pass the new files to `--items` in (a) to (d). Output files are named after each item file's name, so give each file a distinct name. `--split test` draws only from the four schema families kept out of training.

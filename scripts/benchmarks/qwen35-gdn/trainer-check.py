"""Measure the representative point through Halo's own SFT trainer on two trees, judged with the kit's rules.

Run from the head checkout inside the Halo image, on an idle GPU:
    python scripts/benchmarks/qwen35-gdn/trainer-check.py --base <base tree> --head <head tree> --out <dir>

The canonical rows are built once with the kit's data.py from trainer-lora.yaml and read by every launch. Each launch
runs the tree's unchanged scripts/training/sft.py under the kit's recording.py, which records step times, losses and
batch digests; throughput counts steps 6 onward, as on a reference row. Launches alternate base and head.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "trainer-lora.yaml"
ROW = {
    "id": "qwen3.5-0.8b-sft-lora-1gpu-trainer-check",
    "method": "sft",
    "config": str(CONFIG.relative_to(HERE.parents[2])),
    "model": {"id": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"},
    "dataset": {
        "id": "HuggingFaceH4/ultrachat_200k",
        "config": None,
        "split": "train_sft",
        "revision": "8049631c405ae6576f93f445c6b8166f76f5505a",
    },
    "nproc": 1,
    # One fixed point, so the kit sizes the canonical rows for exactly its batch.
    "max_batch_probe": 1,
}
ORDER = ("base", "head", "head", "base", "base", "head")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "head", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seq", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    trees = {"base": args.base.resolve(), "head": args.head.resolve()}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(trees["head"]))
    # Resolve the reference kit from the checkout selected by --head.
    from scripts.benchmarks.reference import data, judging  # noqa: PLC0415
    from scripts.benchmarks.reference.launching import render_config  # noqa: PLC0415
    from scripts.benchmarks.reference.rows import CANONICAL_FILE, data_dir  # noqa: PLC0415

    row = {**ROW, "steps": args.steps, "points": [{"seq": args.seq, "batch": args.batch}]}
    run_config = data._run_config(row)
    digest = data._build_token_rows(row, run_config, out, [args.seq], 1)[args.seq]
    rows_dir = data_dir(out, row["id"], args.seq)
    result = {"row": row, "canonical_sha256": digest, "launches": [], "commits": {}}
    for side, tree in trees.items():
        result["commits"][side] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
        assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=tree)

    runs = {"base": [], "head": []}
    for index, side in enumerate(ORDER[: 2 * args.repeats]):
        launch_dir = out / f"launch-{index + 1}-{side}"
        launch_dir.mkdir()
        values = {
            "REF_SEQ": str(args.seq),
            "REF_BATCH": str(args.batch),
            "REF_STEPS": str(args.steps),
            "REF_DATA": str(rows_dir / "halo"),
            "REF_OUTPUT_DIR": str(launch_dir / "output"),
        }
        config = launch_dir / "config.yaml"
        config.write_text(render_config(CONFIG.read_text(), values))
        env = {
            **os.environ,
            **values,
            "REF_OUT": str(launch_dir / "recording.json"),
            "REF_CANON": str(rows_dir / CANONICAL_FILE),
            "HF_DATASETS_CACHE": str(launch_dir / "datasets-cache"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": str(trees[side]),
        }
        script = trees[side] / "scripts/benchmarks/reference/recording.py"
        command = [sys.executable, str(script), "scripts/training/sft.py", str(config)]
        started = time.monotonic()
        with (launch_dir / "launch.log").open("w") as log:
            code = subprocess.run(command, cwd=trees[side], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        seconds = time.monotonic() - started
        if code:
            raise RuntimeError(f"{launch_dir.name} exited {code}; see its launch.log")
        recording = json.loads((launch_dir / "recording.json").read_text())
        runs[side].append(recording)
        result["launches"].append({"side": side, "dir": launch_dir.name, "launch_seconds": seconds})
        print(f"{launch_dir.name}: {recording['tokens_per_second_per_gpu']:.1f} tokens/s, {seconds:.0f} s", flush=True)
        (out / "result.json").write_text(json.dumps({**result, "runs": runs}, indent=1))

    rates = {side: [r["tokens_per_second_per_gpu"] for r in runs[side]] for side in runs}
    losses = {side: [r["losses"] for r in runs[side]] for side in runs}
    checks = {
        "batch_digests": [
            judging.compare_digests(runs["base"][0]["batch_digests"], r["batch_digests"])
            for r in runs["base"][1:] + runs["head"]
        ],
        "step1_loss": judging.check_step1_loss([x[0] for x in losses["base"]], [x[0] for x in losses["head"]]),
        "loss_band": [judging.check_loss_band(losses["base"], x, None) for x in losses["head"]],
    }
    if args.repeats >= 3:
        checks["loss_mean"] = judging.check_loss_mean(losses["base"], losses["head"])
        result["gain"] = judging.speedup(rates["base"], rates["head"])
        result["noise_margin"] = judging.noise_margin(rates["base"], rates["head"])
    result.update(
        runs=runs,
        tokens_per_second=rates,
        raw_gain=statistics.median(rates["head"]) / statistics.median(rates["base"]),
        checks=checks,
    )
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("TRAINER_CHECK", json.dumps({k: result.get(k) for k in ("raw_gain", "gain", "noise_margin")}), flush=True)


if __name__ == "__main__":
    main()

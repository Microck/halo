"""Run three interleaved pairs on one H100. Each launch loads the specified checkout once for all twelve labels."""

import argparse
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEAD = HERE.parents[2]
CONFIG = json.loads((HERE / "workload.json").read_text())
BASE_KERNEL = "ae60c3084be51be828aae030673aa6f74ecb8493e7cffa322737c82ef3668063"


def summarize(arms, judging):
    assert [a["side"] for a in arms] == CONFIG["sides"]
    assert len({a["initial"] for a in arms}) == len({a["gpu"] for a in arms}) == 1
    summaries = []
    for group in zip(*(a["points"] for a in arms), strict=True):
        label = ("seq", "batch", "kind")
        assert len({tuple(p[k] for k in label) for p in group}) == 1
        assert all(len(p["samples"]) == CONFIG["steps"] for p in group)
        digests = [{"0": [s["digest"] for s in p["samples"]]} for p in group]
        losses, rates = {}, {}
        for side in ("base", "head"):
            points = [p for a, p in zip(arms, group, strict=True) if a["side"] == side]
            losses[side] = [[s["loss"] for s in p["samples"]] for p in points]
            rates[side] = [p["tokens_per_second"] for p in points]
        checks = {
            "batch_digests": all(not judging.compare_digests(digests[0], d) for d in digests),
            "step1_loss": judging.check_step1_loss([x[0] for x in losses["base"]], [x[0] for x in losses["head"]])[
                "pass"
            ],
            "loss_band": all(judging.check_loss_band(losses["base"], x, None)["pass"] for x in losses["head"]),
            "loss_mean": judging.check_loss_mean(losses["base"], losses["head"])["pass"],
        }
        base, head = rates["base"], rates["head"]
        summaries.append(
            {
                **{k: group[0][k] for k in label},
                "checks": checks,
                "update_digests_equal": len({p["updated"] for p in group}) == 1,
                "median_tps": {s: statistics.median(v) for s, v in rates.items()},
                "raw_gain": statistics.median(head) / statistics.median(base),
                "noise": judging.noise_margin(base, head),
                "gain": judging.speedup(base, head),
                "cached_bytes": max(s["cached_bytes"] for p in group for s in p["samples"]),
            }
        )
    labels = [(p["seq"], p["kind"]) for p in summaries]
    assert labels == [(s, k) for s in CONFIG["lengths"] for k in ("batch1", "max")]
    return {
        "points": summaries,
        "checks_pass": all(all(p["checks"].values()) for p in summaries),
        "raw_geomean": judging.geometric_mean([p["raw_gain"] for p in summaries]),
        "geomean": judging.geometric_mean([p["gain"] for p in summaries]),
    }


def sweep(base, out):
    start = time.monotonic()
    trees = {"base": base, "head": HEAD}
    kernels = {
        s: hashlib.sha256((t / "halo/kernels/grouped_mm.py").read_bytes()).hexdigest() for s, t in trees.items()
    }
    if kernels["base"] != BASE_KERNEL or kernels["head"] == BASE_KERNEL:
        raise ValueError("Expected the pinned base grouped_mm.py and a distinct optimized checkout")
    out.mkdir(parents=True, exist_ok=False)
    num_proc = min(4, len(os.sched_getaffinity(0)), int(os.environ.get("HALO_DATASET_NUM_PROC", "4")))
    os.environ.update(HALO_DATASET_NUM_PROC=str(num_proc), TOKENIZERS_PARALLELISM="false")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "HALO_TORCH_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    ):
        os.environ[key] = "1"
    arms = []
    for index, side in enumerate(CONFIG["sides"]):
        tree = trees[side]
        log = out / f"arm-{index}.log"
        print(f"Starting {index} {side}, log {log}", flush=True)
        with log.open("w") as stream:
            subprocess.run(
                [sys.executable, str(HERE / "measure.py"), str(out), str(index)],
                cwd=tree,
                env={**os.environ, "PYTHONPATH": str(tree)},
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=max(1, 4150 - (time.monotonic() - start)),
            )
        arms.append(json.loads((out / f"arm-{index}.json").read_text()))
        print(f"Completed {side} after {time.monotonic() - start:.1f} s", flush=True)

    sys.path.insert(0, str(base))
    judging = importlib.import_module("scripts.benchmarks.reference.judging")

    result = summarize(arms, judging)
    result.update(config=CONFIG, kernel_sha256=kernels, wall_seconds=time.monotonic() - start)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    if not result["checks_pass"] or not any(p["cached_bytes"] for p in result["points"]):
        raise RuntimeError("Loss, batch matching or checkpoint activation failed")
    print(f"Noise-adjusted geometric mean {result['geomean']:.5f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sweep(args.base.resolve(), args.out.resolve())

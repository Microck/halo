"""Measure dense-measure.py against two Halo trees on one idle H200."""

import argparse
import hashlib
import importlib
import json
import os
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
ORDER = ("base", "head", "head", "base", "base", "head")


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def largest_batch(seq, probe, initial):
    """Bracket and bisect until the largest fitting batch is adjacent to a measured OOM."""
    lo, hi = 1, max(2, initial)
    while probe(seq, hi):
        lo, hi = hi, 2 * hi
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if probe(seq, mid):
            lo = mid
        else:
            hi = mid
    return lo


def summarize(arms, judging):
    losses = {side: [[s["loss"] for s in r["samples"]] for r in runs] for side, runs in arms.items()}
    rates = {side: [r["tokens_per_second"] for r in runs] for side, runs in arms.items()}
    medians = {side: statistics.median(values) for side, values in rates.items()}
    lengths = [len(r["samples"]) for runs in arms.values() for r in runs]
    checks = {
        "batch_digests": len({r["batch_sha256"] for runs in arms.values() for r in runs}) == 1,
        "trainable_parameters": len({r["trainable"] for runs in arms.values() for r in runs}) == 1,
        "eight_steps_per_launch": lengths == [8] * 6,
        "step1_loss": judging.check_step1_loss([x[0] for x in losses["base"]], [x[0] for x in losses["head"]]),
        "loss_band": [judging.check_loss_band(losses["base"], x, None) for x in losses["head"]],
        "loss_mean": judging.check_loss_mean(losses["base"], losses["head"]),
    }
    passed = all(
        [
            checks["batch_digests"],
            checks["trainable_parameters"],
            checks["eight_steps_per_launch"],
            checks["step1_loss"]["pass"],
            checks["loss_mean"]["pass"],
            all(c["pass"] for c in checks["loss_band"]),
        ]
    )
    return {
        "runs": arms,
        "checks": checks,
        "pass": passed,
        "tokens_per_second": medians,
        "raw_gain": medians["head"] / medians["base"],
        "gain": judging.speedup(rates["base"], rates["head"]),
        "noise_margin": judging.noise_margin(rates["base"], rates["head"]),
    }


def sweep(args):
    config = json.loads(args.config.read_text())
    model, revision = config["model"], config["revision"]
    trees = {"base": args.base.resolve(), "head": args.head.resolve()}
    sys.path.insert(0, str(trees["base"]))
    judging = importlib.import_module("scripts.benchmarks.reference.judging")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bench = Path(__file__).with_name("dense-measure.py").resolve()
    if args.corpus is None:
        corpus = out / "corpus.npy"
        build_corpus = runpy.run_path(str(bench))["build_corpus"]
        np.save(corpus, build_corpus(model, revision))
    else:
        corpus = args.corpus.resolve()
    deadline = time.monotonic() + args.minutes * 60
    result = {
        "model": model,
        "model_revision": revision,
        "seed": 4263,
        "gpu": "H200",
        "gpus": 1,
        "repeats": 3,
        "steps_per_launch": 8,
        "timed_steps": [3, 8],
        "commits": {
            s: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=t, text=True).strip()
            for s, t in trees.items()
        },
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(bench.read_bytes()).hexdigest(),
        "probes": [],
        "points": [],
        "pass": False,
    }
    assert result["corpus_sha256"] == config["corpus_sha256"]
    for tree in trees.values():
        assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=tree)

    def launch(seq, batch, side, tag):
        remaining = deadline - time.monotonic()
        if remaining <= 45:
            raise TimeoutError("sweep deadline reached")
        key = f"{seq}-{batch}-{tag}-{side}"
        argv = [sys.executable, str(bench), model, revision, str(seq), str(batch), "--corpus", str(corpus)]
        log = out / (key + ".log")
        start = time.monotonic()
        with log.open("w") as stream:
            proc = subprocess.run(
                argv,
                cwd=trees[side],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": str(trees[side])},
                timeout=min(720, remaining - 30),
            )
        elapsed = time.monotonic() - start
        lines = log.read_text().splitlines()
        if proc.returncode == 75 and any(line.startswith("CUDA_OOM ") for line in lines):
            return None
        if proc.returncode:
            raise RuntimeError(f"{key} exited {proc.returncode}; see {log.name}")
        record = json.loads(
            next(line.removeprefix("SFT_RESULT ") for line in reversed(lines) if line.startswith("SFT_RESULT "))
        )
        assert record["seq"] == seq and record["batch"] == batch and record["revision"] == revision
        print(f"{key}: {record['seconds']:.4f} s/step, {elapsed:.1f} s/launch", flush=True)
        return {**record, "wall_seconds": elapsed, "log": log.name}

    def probe(seq, batch):
        record = launch(seq, batch, "base", "probe")
        result["probes"].append({"seq": seq, "batch": batch, "fits": record is not None, "measurement": record})
        save(out / "result.json", result)
        return record is not None

    def point(seq, batch, kind):
        arms = {"base": [], "head": []}
        failed_fits = []
        for rep, side in enumerate(ORDER, start=1):
            tag = f"{kind}-{rep}"
            record = launch(seq, batch, side, tag)
            if record is None:
                failed_fits.append({"checkout": side, "log": f"{seq}-{batch}-{tag}-{side}.log"})
            else:
                arms[side].append(record)
        evidence = {"runs": arms, "oom": failed_fits, "pass": False} if failed_fits else summarize(arms, judging)
        result["points"].append({"seq": seq, "batch": batch, "kind": kind, **evidence})
        save(out / "result.json", result)
        print(f"POINT {seq}x{batch} {kind} pass={evidence['pass']}", flush=True)
        return bool(arms["base"])

    initial = 8
    for seq in LENGTHS:
        fits_one = point(seq, 1, "batch1")
        maximum = largest_batch(seq, probe, initial) if fits_one else 1
        point(seq, maximum, "max")
        initial = maximum // 2 + 1
    result["pass"] = len(result["points"]) == 12 and all(p["pass"] for p in result["points"])
    if all("gain" in p for p in result["points"]):
        result["raw_geomean"] = judging.geometric_mean([p["raw_gain"] for p in result["points"]])
        result["geomean"] = judging.geometric_mean([p["gain"] for p in result["points"]])
    save(out / "result.json", result)
    if not result["pass"]:
        raise RuntimeError("One or more point checks failed; inspect result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "head", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--corpus", type=Path, help="Prebuilt corpus; by default build from the pinned public split")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("workload.json"))
    parser.add_argument("--minutes", type=float, required=True)
    sweep(parser.parse_args())

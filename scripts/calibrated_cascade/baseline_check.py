"""Post-hoc check: compare the trained check's confidence with no-skill baselines on the sealed v3 outputs.

ECE alone can be gamed: a confidence that never changes scores near 0 when it matches the base rate. This script
scores the trained check, the two untrained readers and two constant confidences on the same 900 task items and
three seeds that `paired_eval.py` used, with the same rounding and the same `metrics` functions, then bootstraps
the Brier gap. It reads only files already committed under `results/confirm-v3/full/` and spends nothing.

It is not part of the frozen gates. Run from `scripts/calibrated_cascade/`:

    python baseline_check.py
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import metrics

RESULTS = Path("results/confirm-v3/full")
SEEDS = (1, 2, 3)
# Share of "yes" labels in the 3,000 check-stage training rows (1,179 yes, 1,821 no), training file SHA-256
# 3dd53c9888436892b31fbfb2d7652a7473727942d214d431795db8912dce5216. A constant at this value uses no eval data.
TRAIN_RATE = 1179 / 3000
mean = statistics.fmean


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load(seed: int) -> tuple[list[bool], dict[str, list[float]]]:
    """Task-item correctness and each reader's confidence, ordered and rounded as in `paired_eval.score`."""
    graded = {r["id"]: r for r in read_jsonl(RESULTS / "final" / f"graded-seed{seed}.jsonl")}
    task = sorted(i for i, r in graded.items() if r["kind"] != "control")
    correct = [graded[i]["correct"] for i in task]
    arms = {}
    for name in ("trained", "base-reader", "stage1-reader"):
        rows = {r["id"]: r for r in read_jsonl(RESULTS / f"{name}-seed{seed}.jsonl")}
        arms[name] = [round(rows[i]["p_yes"], 2) for i in task]
    arms["constant, eval accuracy (peeks)"] = [mean(correct)] * len(task)
    arms["constant, training label rate"] = [TRAIN_RATE] * len(task)
    return correct, arms


def main() -> None:
    data = {s: load(s) for s in SEEDS}
    names = list(data[1][1])
    print(f"{'confidence source':34s} {'ECE':>6s} {'Brier':>6s} {'AUROC':>6s}")
    for name in names:
        ece = mean(metrics.ece(data[s][1][name], data[s][0]) for s in SEEDS)
        brier = mean(metrics.brier(data[s][1][name], data[s][0]) for s in SEEDS)
        auroc = mean(metrics.auroc(data[s][1][name], data[s][0]) for s in SEEDS)
        print(f"{name:34s} {ece:6.3f} {brier:6.3f} {auroc:6.3f}")

    # Paired item bootstrap with all three seeds kept together, as in the AUROC interval.
    n = len(data[1][0])
    rng = random.Random(0)
    gaps = {"constant, training label rate": [], "base-reader": []}
    for _ in range(2000):
        sample = [rng.randrange(n) for _ in range(n)]

        def brier(name: str) -> float:
            return mean(
                mean((data[s][1][name][j] - float(data[s][0][j])) ** 2 for j in sample) for s in SEEDS
            )

        trained = brier("trained")
        for other, draws in gaps.items():
            draws.append(brier(other) - trained)
    for other, draws in gaps.items():
        draws.sort()
        print(f"Brier gap, {other} minus trained: 95% interval [{draws[50]:.3f}, {draws[1949]:.3f}]")


if __name__ == "__main__":
    main()

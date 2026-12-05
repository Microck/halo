"""Compare evaluated arms of the calibrated-cascade task and price a local-first cascade against a hosted model.

    python -m scripts.calibrated_cascade.report --arm base=results/base --arm tuned=results/tuned \\
        --frontier nebius=frontier_nebius.jsonl --frontier mistral=frontier_mistral.jsonl --out results/report

Each ``--arm`` is a ``run_eval`` output directory (``graded-seed<N>.jsonl``); the first one is the baseline the
others are compared with. Each ``--frontier`` is a ``frontier answer`` file for the same items.

For every arm the report gives ECE, Brier score, error-detection AUROC and strict accuracy per item group, as the
mean and the spread over the eval seeds, and the control suites. Against the baseline it gives paired bootstrap
95% intervals: items are resampled with replacement and each drawn item brings all of its seeds in both arms, so
the interval covers which items were asked, not only the sampling noise of one seed.

The cascade answers locally and sends a request to the hosted model when the local confidence is below a
threshold. The threshold is cross-fitted: items are split in two halves by a hash of their id, the cheapest
threshold that reaches the target accuracy is picked on one half and its accuracy and cost are read on the other,
and the two directions are averaged. The target is the hosted model's own accuracy (``matched``) or that minus
two points (``within_2pt``). The full curve over all items is written beside it for plotting. Costs are in the
currency the hosted model's answer file was priced in (dollars for Nebius, euros for Mistral).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from scripts.calibrated_cascade import metrics
from scripts.calibrated_cascade.common import read_jsonl

HEADLINE = ("ece", "brier", "auroc", "accuracy")
# Thresholds between the eight grid values, plus local only (0) and hosted only (1.01, added by cascade_curve).
TAUS = (0.0, 0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.97)


def load_arm(directory: str) -> dict[int, dict[str, dict]]:
    """Graded rows of one arm as ``{seed: {item id: row}}``."""
    seeds = {}
    for path in sorted(Path(directory).glob("graded-seed*.jsonl")):
        seeds[int(path.stem.removeprefix("graded-seed"))] = {row["id"]: row for row in read_jsonl(path)}
    if not seeds:
        raise SystemExit(f"no graded-seed*.jsonl in {directory}")
    return seeds


def groups_of(row: dict) -> list[str]:
    if row["kind"] == "control":
        return [f"control/{row['suite']}"]
    return ["task", f"{row['kind']}/{row['split']}", f"{row['kind']}/{row['split']}/{row['lang']}"]


def arm_table(arm: dict[int, dict[str, dict]]) -> dict:
    """Per group: the mean and the population spread over seeds of each headline number, and the per-seed values."""
    per_seed: dict[str, dict[int, dict]] = {}
    for seed, rows in arm.items():
        members: dict[str, list[dict]] = {}
        for row in rows.values():
            for group in groups_of(row):
                members.setdefault(group, []).append(row)
        for group, found in members.items():
            scored = metrics.summarize([r["confidence"] for r in found], [r["correct"] for r in found])
            if group.startswith("control/"):
                scored = {"n": scored["n"], "accuracy": scored["accuracy"]}
            else:
                scored["parsed"] = sum(r["parsed"] for r in found) / len(found)
            per_seed.setdefault(group, {})[seed] = scored
    table = {}
    for group, by_seed in sorted(per_seed.items()):
        keys = [key for key in next(iter(by_seed.values())) if key != "n"]
        table[group] = {
            "n": next(iter(by_seed.values()))["n"],
            "mean": {key: statistics.fmean(s[key] for s in by_seed.values()) for key in keys},
            "std": {key: statistics.pstdev(s[key] for s in by_seed.values()) for key in keys},
            "per_seed": {str(seed): by_seed[seed] for seed in sorted(by_seed)},
        }
    return table


def paired_bootstrap(base: dict, other: dict, group: str, draws: int, seed: int) -> dict:
    """95% intervals of ``other - base`` for ECE, Brier and accuracy on one group, resampling items."""
    seeds = sorted(set(base) & set(other))
    ids = sorted(i for i, row in base[seeds[0]].items() if group in groups_of(row) and i in other[seeds[0]])
    pairs = {i: [(base[s][i], other[s][i]) for s in seeds] for i in ids}

    def deltas(picks: list[str]) -> tuple[float, float, float]:
        a = [pair[0] for i in picks for pair in pairs[i]]
        b = [pair[1] for i in picks for pair in pairs[i]]
        conf_a, right_a = [r["confidence"] for r in a], [r["correct"] for r in a]
        conf_b, right_b = [r["confidence"] for r in b], [r["correct"] for r in b]
        return (
            metrics.ece(conf_b, right_b) - metrics.ece(conf_a, right_a),
            metrics.brier(conf_b, right_b) - metrics.brier(conf_a, right_a),
            sum(right_b) / len(right_b) - sum(right_a) / len(right_a),
        )

    rng = random.Random(seed)
    point = deltas(ids)
    drawn = [deltas([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(draws)]
    result = {"items": len(ids), "seeds": seeds, "draws": draws}
    for index, name in enumerate(("ece", "brier", "accuracy")):
        ordered = sorted(d[index] for d in drawn)
        result[name] = {
            "delta": point[index],
            "low": ordered[int(0.025 * draws)],
            "high": ordered[int(0.975 * draws) - 1],
        }
    return result


def _half(item_id: str) -> int:
    return int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 2


def cascade(arm: dict[int, dict[str, dict]], frontier: dict[str, dict], group: str) -> dict:
    """The cascade of one arm with one hosted model on one item group, averaged over the eval seeds."""
    ids = sorted(i for i, row in next(iter(arm.values())).items() if group in groups_of(row) and i in frontier)
    hosted_right = [bool(frontier[i]["correct"]) for i in ids]
    hosted_cost = [float(frontier[i]["cost"]) for i in ids]
    hosted = {"accuracy": sum(hosted_right) / len(ids), "cost_per_1k": 1000 * sum(hosted_cost) / len(ids)}

    def curve(rows: dict[str, dict], picks: list[int]) -> list[dict]:
        return metrics.cascade_curve(
            [rows[ids[k]]["confidence"] for k in picks],
            [bool(rows[ids[k]]["correct"]) for k in picks],
            [hosted_right[k] for k in picks],
            [hosted_cost[k] for k in picks],
            TAUS,
        )

    halves = [[k for k, i in enumerate(ids) if _half(i) == side] for side in (0, 1)]
    everything = list(range(len(ids)))
    curves, points = [], {"matched": [], "within_2pt": []}
    for rows in arm.values():
        curves.append(curve(rows, everything))
        for name, slack in (("matched", 0.0), ("within_2pt", 0.02)):
            for fit, test in (halves, halves[::-1]):
                # The target is the hosted model's accuracy on the half the threshold is fitted on.
                target = sum(hosted_right[k] for k in fit) / len(fit) - slack
                chosen = metrics.cheapest_at_accuracy(curve(rows, fit), target)
                tau = chosen["tau"] if chosen else 1.01
                held_out = next(row for row in curve(rows, test) if row["tau"] == tau)
                test_cost = 1000 * sum(hosted_cost[k] for k in test) / len(test)
                points[name].append({
                    "tau": tau,
                    "escalated": held_out["escalated"],
                    "accuracy": held_out["accuracy"],
                    "hosted_accuracy": sum(hosted_right[k] for k in test) / len(test),
                    "cost_per_1k": held_out["cost_per_1k"],
                    "saving": 1 - held_out["cost_per_1k"] / test_cost,
                })  # fmt: skip
    mean_curve = [
        {key: statistics.fmean(c[index][key] for c in curves) for key in curves[0][index]}
        for index in range(len(curves[0]))
    ]
    operating = {
        name: {
            **{key: statistics.fmean(p[key] for p in found) for key in found[0] if key != "tau"},
            "taus": sorted({p["tau"] for p in found}),
        }
        for name, found in points.items()
    }
    return {"items": len(ids), "hosted_only": hosted, "local_only": mean_curve[0], "operating": operating,
            "curve": mean_curve}  # fmt: skip


def markdown(report: dict) -> str:
    """The tables of the report as GitHub markdown."""
    arms = list(report["arms"])
    lines = ["| group | n | arm | ECE | Brier | AUROC | accuracy |", "|---|---|---|---|---|---|---|"]
    for group in report["groups"]:
        for arm in arms:
            row = report["arms"][arm].get(group)
            if not row:
                continue
            mean, std = row["mean"], row["std"]
            if group.startswith("control/"):
                cells = ["", "", "", f"{mean['accuracy']:.3f} ± {std['accuracy']:.3f}"]
            else:
                cells = [f"{mean[key]:.3f} ± {std[key]:.3f}" for key in HEADLINE]
            lines.append(f"| {group} | {row['n']} | {arm} | " + " | ".join(cells) + " |")
    lines += ["", "| vs baseline | group | ECE delta [95% CI] | Brier delta [95% CI] | accuracy delta [95% CI] |",
              "|---|---|---|---|---|"]  # fmt: skip
    for arm, by_group in report["paired"].items():
        for group, found in by_group.items():
            cells = [f"{found[k]['delta']:+.3f} [{found[k]['low']:+.3f}, {found[k]['high']:+.3f}]"
                     for k in ("ece", "brier", "accuracy")]  # fmt: skip
            lines.append(f"| {arm} | {group} | " + " | ".join(cells) + " |")
    lines += ["", "| hosted model | group | arm | target | escalated | accuracy | hosted-only accuracy | cost/1k | "
              "hosted-only cost/1k | saving |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, by_group in report["cascade"].items():
        for group, by_arm in by_group.items():
            for arm, found in by_arm.items():
                for target, point in found["operating"].items():
                    lines.append(
                        f"| {name} | {group} | {arm} | {target} | {point['escalated']:.3f} | {point['accuracy']:.3f} "
                        f"| {point['hosted_accuracy']:.3f} | {point['cost_per_1k']:.2f} "
                        f"| {found['hosted_only']['cost_per_1k']:.2f} | {point['saving']:.1%} |"
                    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", action="append", required=True, help="name=directory; the first is the baseline")
    parser.add_argument("--frontier", action="append", default=[], help="name=frontier answer file")
    parser.add_argument("--groups", nargs="+", default=["task", "workorder/test", "workorder/fresh", "qa/test"],
                        help="item groups of the paired intervals and the cascade")  # fmt: skip
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="path prefix; writes <out>.json and <out>.md")
    args = parser.parse_args()

    arms = {name: load_arm(path) for name, path in (spec.split("=", 1) for spec in args.arm)}
    frontiers = {name: {row["id"]: row for row in read_jsonl(path)}
                 for name, path in (spec.split("=", 1) for spec in args.frontier)}  # fmt: skip
    baseline = next(iter(arms))
    tables = {name: arm_table(arm) for name, arm in arms.items()}
    report = {
        "baseline": baseline,
        "groups": sorted({group for table in tables.values() for group in table}),
        "arms": tables,
        "paired": {
            name: {group: paired_bootstrap(arms[baseline], arm, group, args.draws, args.seed) for group in args.groups}
            for name, arm in arms.items() if name != baseline
        },
        "cascade": {
            name: {group: {arm_name: cascade(arm, frontier, group) for arm_name, arm in arms.items()}
                   for group in args.groups}
            for name, frontier in frontiers.items()
        },
    }  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=2))
    Path(f"{args.out}.md").write_text(markdown(report))
    print(markdown(report))  # noqa: T201


if __name__ == "__main__":
    main()

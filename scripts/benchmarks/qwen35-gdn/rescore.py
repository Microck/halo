"""Rescore the dense sweep from its launch logs with the median of updates 3 to 8, and print the manifest's result.

    python scripts/benchmarks/qwen35-gdn/rescore.py competition/artifacts/dense-sft

The sweep ran dense-measure.py when it scored each launch by the mean of updates 3 to 8. Every launch log keeps the
per-update times of its SFT_RESULT line, so this script rebuilds each launch's rate as dense-measure.py now scores it,
then judges each point with the kit's rules exactly as dense-sweep.py does. It checks that the logs reproduce the
mean-scored result.json, writes rescored.json beside it and prints the points block.
"""

import json
import math
import re
import statistics
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.benchmarks.reference import judging  # noqa: E402

NAME = re.compile(r"(?P<seq>\d+)-(?P<batch>\d+)-(?P<kind>batch1|max)-(?P<rep>\d)-(?P<side>base|head)\.log")


def read_launches(archive: Path) -> dict:
    """Every measured launch's SFT_RESULT record, keyed by point, in launch order per side."""
    points = {}
    with tarfile.open(archive) as tar:
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            match = NAME.fullmatch(Path(member.name).name)
            if not match:
                continue
            lines = tar.extractfile(member).read().decode().splitlines()
            record = json.loads(next(line[11:] for line in reversed(lines) if line.startswith("SFT_RESULT ")))
            key = (int(match["seq"]), int(match["batch"]), match["kind"])
            points.setdefault(key, {"base": [], "head": []})[match["side"]].append((int(match["rep"]), record))
    return {key: {side: [r for _, r in sorted(runs)] for side, runs in arms.items()} for key, arms in points.items()}


def rate(record: dict, center) -> float:
    return record["seq"] * record["batch"] / center([sample["seconds"] for sample in record["samples"][2:]])


def judge(arms: dict, center) -> dict:
    rates = {side: [rate(r, center) for r in runs] for side, runs in arms.items()}
    medians = {side: statistics.median(values) for side, values in rates.items()}
    return {
        "tokens_per_second": medians,
        "raw_gain": medians["head"] / medians["base"],
        "gain": judging.speedup(rates["base"], rates["head"]),
        "noise_margin": judging.noise_margin(rates["base"], rates["head"]),
        "launch_rates": rates,
    }


def main(directory: Path) -> None:
    launches = read_launches(directory / "launch-logs.tar.gz")
    swept = json.loads((directory / "result.json").read_text())
    assert len(launches) == len(swept["points"]) == 12
    points = []
    for point in swept["points"]:
        arms = launches[(point["seq"], point["batch"], point["kind"])]
        assert [len(arms[side]) for side in ("base", "head")] == [3, 3]
        # The logs must hold the launches result.json scored: same samples, same mean-scored gain.
        assert all(
            r["samples"] == s["samples"] for side in arms for r, s in zip(arms[side], point["runs"][side], strict=True)
        )
        assert math.isclose(judge(arms, statistics.mean)["gain"], point["gain"], rel_tol=1e-12)
        losses = {side: [[s["loss"] for s in r["samples"]] for r in runs] for side, runs in arms.items()}
        checks_pass = (
            judging.check_step1_loss([x[0] for x in losses["base"]], [x[0] for x in losses["head"]])["pass"]
            and judging.check_loss_mean(losses["base"], losses["head"])["pass"]
            and all(judging.check_loss_band(losses["base"], x, None)["pass"] for x in losses["head"])
            and len({r["batch_sha256"] for runs in arms.values() for r in runs}) == 1
        )
        points.append(
            {
                "seq": point["seq"],
                "batch": point["batch"],
                "kind": point["kind"],
                "checks_pass": checks_pass,
                "median_scored": judge(arms, statistics.median),
                "mean_scored": judge(arms, statistics.mean),
            }
        )
    summary = {
        "scoring": "median of updates 3 to 8 per launch, median of 3 launches per side, kit noise rule",
        "geomean_median_scored": judging.geometric_mean([p["median_scored"]["gain"] for p in points]),
        "geomean_mean_scored": judging.geometric_mean([p["mean_scored"]["gain"] for p in points]),
        "baseline": judging.geometric_mean([p["median_scored"]["tokens_per_second"]["base"] for p in points]),
        "value": judging.geometric_mean([p["median_scored"]["tokens_per_second"]["head"] for p in points]),
        "all_checks_pass": all(p["checks_pass"] for p in points),
        "points": points,
    }
    (directory / "rescored.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"geomean {summary['geomean_median_scored']!r} (mean-scored {summary['geomean_mean_scored']!r})")
    print(f"  baseline: {summary['baseline']!r}\n  value: {summary['value']!r}\n  points:")
    for p in points:
        label = f"{p['seq']} tokens, batch {p['batch']} ({p['kind']})"
        rates = p["median_scored"]["tokens_per_second"]
        print(f'    - {{"label": "{label}", "baseline": {rates["base"]!r}, "value": {rates["head"]!r}}}')


if __name__ == "__main__":
    main(Path(sys.argv[1]))

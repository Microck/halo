"""Fill the two submission templates from a passing job and check the release against the frozen Git tree."""

import argparse
import hashlib
import json
import math
import re
import stat
import subprocess
from pathlib import Path

import yaml

YAML = "competition/submission.yaml"
MD = "competition/SUBMISSION.md"
RECORDS = "scripts/calibrated_cascade/results/confirm-v3/"
FILES = (
    "receipt.json",
    "full/result.json",
    "smoke/responses-seed1.jsonl",
    "smoke/check.jsonl",
    *(
        f"full/{arm}/{kind}-seed{s}.jsonl"
        for arm in ("final", "base")
        for kind in ("responses", "graded")
        for s in (1, 2, 3)
    ),
    *(f"full/{name}-seed{s}.jsonl" for name in ("base-reader", "stage1-reader", "trained") for s in (1, 2, 3)),
)


def git(*args):
    return subprocess.check_output(["git", *args])


def fields(job, frozen, command):
    r = json.loads((job / "full/result.json").read_bytes())
    receipt = json.loads((job / "receipt.json").read_bytes())
    auc = r["auroc"]
    stronger = max(auc["base-reader"], auc["stage1-reader"])
    gain = auc["trained"] - stronger
    checks = {
        "G1": r["final_accuracy"] >= r["base_accuracy"] + 0.050,
        "G2": r["final_accuracy"] >= r["stage1_accuracy"] - 0.014,
        "G3": r["held_accuracy"] >= r["stage1_held_accuracy"] - 0.030,
        "G4": r["ece"] <= 0.20,
        "G5a": auc["trained"] >= 0.65,
        "G5b": gain >= 0.030 and r["ci"][0] > 0,
        "G6": r["final_dates"] >= r["base_dates"] - 0.050,
    }
    if checks != r["numerical_gates"] or not all(checks.values()) or gain != r["g5b"]:
        raise ValueError("Numerical gate failure or inconsistent result; no fields may be filled")
    if (
        receipt["head"] != frozen
        or "H200" not in receipt["gpu"]
        or receipt["seeds"] != [1, 2, 3]
        or receipt["smoke"]["items"] != 32
        or not 0 <= receipt["smoke"]["max_abs_diff"] < 0.02
    ):
        raise ValueError("Wrong source, hardware, seeds or smoke receipt")
    t = receipt["short"]
    if (
        not t
        or t["command_sha256"] != hashlib.sha256(command.encode()).hexdigest()
        or not (0 < t["wall_ns"] <= 50 * 60 * 10**9)
    ):
        raise ValueError("Missing or inconsistent exact-command timing")
    for arm, digests in r["prediction_sha256"].items():
        for seed in ("1", "2", "3"):
            name = f"{arm}/responses-seed{seed}" if arm in ("base", "final") else f"{arm}-seed{seed}"
            if hashlib.sha256((job / f"full/{name}.jsonl").read_bytes()).hexdigest() != digests[seed]:
                raise ValueError(f"Prediction hash mismatch: {name}")
    if set(r["prediction_sha256"]) != {"base", "final", "trained", "base-reader", "stage1-reader"}:
        raise ValueError("Missing per-seed prediction hashes")
    values = {
        k: r[k]
        for k in (
            "base_ece",
            "ece",
            "base_accuracy",
            "final_accuracy",
            "stage1_accuracy",
            "stage1_held_accuracy",
            "held_accuracy",
            "base_dates",
            "final_dates",
            "g5b",
        )
    }
    values.update(stronger_auroc=stronger, trained_auroc=auc["trained"], low=r["ci"][0], high=r["ci"][1])
    if not all(math.isfinite(x) for x in values.values()):
        raise ValueError("Nonfinite metric")
    text = {k: f"{v:.6f}" for k, v in values.items()}
    text["short_seconds"] = f"{t['wall_ns'] / 1e9:.3f}"
    text["short_minutes"] = str(math.ceil(t["wall_ns"] / (60 * 10**9)))
    return text


def render(name, original, values):
    if name == MD:
        return re.sub(r"\{\{v3:(\w+)\}\}", lambda m: values[m[1]], original)
    lines = []
    for line in original.splitlines(keepends=True):
        if "  # v3:" in line:
            content, marker = line.split("  # v3:")
            keys = marker.strip().split(",")
            if content.count("null") != len(keys):
                raise ValueError(f"Malformed measurement slots: {keys}")
            for k in keys:
                content = content.replace("null", values[k], 1)
            line = content + "  # v3:" + marker
        lines.append(line)
    return "".join(lines)


def verify(frozen, expected):
    changed = set()
    for args in [
        ("diff", "--name-only", "--no-renames", frozen),
        ("diff", "--cached", "--name-only", "--no-renames", frozen),
        ("diff", "--name-only", "--no-renames", frozen, "HEAD"),
        ("ls-files", "--others", "--exclude-standard"),
    ]:
        changed.update(git(*args).decode().splitlines())
    if changed != set(expected):
        raise ValueError(f"Release path mismatch: {sorted(changed.symmetric_difference(expected))}")
    for name, blob in expected.items():
        path = Path(name)
        if (
            path.is_symlink()
            or not stat.S_ISREG(path.stat().st_mode)
            or path.stat().st_mode & 0o111
            or path.read_bytes() != blob
        ):
            raise ValueError(f"Unexpected file content or mode: {name}")
    for ref, args in [
        ("HEAD:", ("diff", "--name-only", "--no-renames", frozen, "HEAD")),
        (":", ("diff", "--cached", "--name-only", "--no-renames", frozen)),
    ]:
        for name in git(*args).decode().splitlines():
            mode = (git("ls-files", "-s", "--", name) if ref == ":" else git("ls-tree", "HEAD", "--", name)).split()[0]
            if mode != b"100644" or git("show", ref + name) != expected[name]:
                raise ValueError(f"Unexpected committed or staged content: {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["fill", "verify"])
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--job-output", type=Path, required=True, help="Independent, read-only copy of the job output")
    args = ap.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.frozen):
        ap.error("--frozen needs the full commit hash")
    templates = {p: git("show", f"{args.frozen}:{p}").decode() for p in (YAML, MD)}
    values = fields(args.job_output, args.frozen, yaml.safe_load(templates[YAML])["run"]["command"])
    docs = {p: render(p, t, values).encode() for p, t in templates.items()}
    if args.action == "fill":
        for p in templates:
            if Path(p).read_bytes() not in (templates[p].encode(), docs[p]):
                raise ValueError(f"Unsanctioned edit in {p}")
        for p, blob in docs.items():
            Path(p).write_bytes(blob)
    else:
        records = {RECORDS + p: (args.job_output / p).read_bytes() for p in FILES}
        verify(args.frozen, docs | records)
        print(f"Only frozen numeric slots and {len(records)} byte-identical result files differ.")


if __name__ == "__main__":
    main()

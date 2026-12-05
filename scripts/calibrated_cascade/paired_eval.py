"""Run the frozen check-turn evaluation, or the short two-arm check on dev items."""

import argparse
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from scripts.calibrated_cascade import metrics
from scripts.calibrated_cascade.build_data import grade
from scripts.calibrated_cascade.common import BASE_REVISION, read_jsonl, write_jsonl

ADAPTER_REPO = "Microck/ministral3-8b-calibrated-cascade-lora"
ADAPTER_REVISION = "3d417ad071019dc53dd4642e19c8397bdb4e0ca6"
DATASET = "Microck/ministral3-8b-calibrated-cascade-v3"
WEIGHTS = {
    "stage1": "3b3552c27e4a541eefe6b5025ecca3bbe74c956c6d4205ad08ddbd0529698b84",
    "check": "c4b3bca0dcf89ac9b2cfa96e45f9d78bd0501e379f30c1224fe64110d575f75f",
}
PANEL = {
    "test_orders.jsonl": "9ac7bf4723327ed6798952e852312472d18a073ad7b79d6fc6799163f884a2d7",
    "fresh_orders.jsonl": "cb3d7d8db8dba935029a1c078e431df58bee60196bf4fc70523f1f6fa5f94c4d",
    "qa_test.jsonl": "c8bb74f0c10954c99fe55208460ef2968611d6faeeb4ecadbb45e2197296c456",
    "controls.jsonl": "7c341871146f6fe9e594f9be61185d452466ac67e18d8313b2cbf862fd5dd54d",
}
SHORT = {"short-dev.jsonl": "4c0dbd1960a365235f70933bb087ddce62ab6004e0ee938d31c111564d3bde18"}
SEEDS = (1, 2, 3)


def verified(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path.name}")
    return path


def inputs(files, root):
    if root is not None:
        return [verified(root / "eval" / name, digest) for name, digest in files.items()]
    result = []
    for name, digest in files.items():
        path = cache_input(name, digest)
        if not path.exists():
            source = hf_hub_download(DATASET, filename=f"eval/{name}", revision="v3", repo_type="dataset")
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(verified(Path(source), digest), path)
        result.append(verified(path, digest))
    return result


def cache_input(name, digest):
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "halo-cascade" / digest / name


def prepare_inputs(mode, root):
    paths = inputs(SHORT if mode == "short" else PANEL, root)
    rows = [r for p in paths for r in read_jsonl(p)]
    items = {r["id"]: r for r in rows}
    if len(items) != len(rows) or len(items) != {"short": 18, "full": 1440}[mode]:
        raise ValueError("Unexpected item count")
    return paths, items


def weights(root):
    if root is None:
        root = Path(
            snapshot_download(
                ADAPTER_REPO, revision=ADAPTER_REVISION, allow_patterns=["stage1/adapter_*", "check/adapter_*"]
            )
        )
    for sub, digest in WEIGHTS.items():
        verified(root / sub / "adapter_model.safetensors", digest)
        config_sha = {
            "stage1": "4a9433e65ebc0fe3e244798622ddaf31bd71b9de293b6554c3a5eebb55091c59",
            "check": "0e3698013cad662967ee4fa30f8df594a6b346727cd37326cbf8a670fe61af38",
        }
        verified(root / sub / "adapter_config.json", config_sha[sub])
    return root


def indexed(rows, expected, seed):
    by_id = {r["id"]: r for r in rows}
    if (
        len(by_id) != len(rows)
        or by_id.keys() != expected
        or any(r["seed"] != seed or r.get("sample", 0) != 0 for r in rows)
    ):
        raise ValueError(f"Seed {seed}: incomplete, duplicate, or wrong-seed predictions")
    return by_id


def score(out, items):
    task = sorted(i for i, it in items.items() if it["kind"] != "control")
    held = [i for i in task if items[i]["kind"] == "workorder" and items[i]["split"] == "test"]
    dates = [i for i, it in items.items() if it.get("suite") == "dates"]
    grades, hashes = {}, {}
    for arm in ("base", "final"):
        grades[arm], hashes[arm] = {}, {}
        for seed in SEEDS:
            path = out / arm / f"responses-seed{seed}.jsonl"
            raw = indexed(read_jsonl(path), items.keys(), seed)
            gr = indexed(read_jsonl(out / arm / f"graded-seed{seed}.jsonl"), items.keys(), seed)
            if any(raw[i]["response"] != gr[i]["response"] for i in items):
                raise ValueError("Graded responses do not match raw records")
            grades[arm][seed] = gr
            hashes[arm][str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
    conf = {name: {} for name in ("trained", "base-reader", "stage1-reader")}
    for name in conf:
        hashes[name] = {}
        for seed in SEEDS:
            path = out / f"{name}-seed{seed}.jsonl"
            if name == "trained":
                write_jsonl(path, [{"id": i, "seed": seed, "p_yes": grades["final"][seed][i]["p_yes"]} for i in task])
            rows = indexed(read_jsonl(path), set(task), seed)
            conf[name][seed] = [round(rows[i]["p_yes"], 2) for i in task]
            hashes[name][str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
    y = {s: [grades["final"][s][i]["correct"] for i in task] for s in SEEDS}
    mean = statistics.fmean

    def accuracy(arm, ids):
        return mean(mean(grades[arm][s][i]["correct"] for i in ids) for s in SEEDS)

    def auc(name, indices):
        return mean(metrics.auroc([conf[name][s][j] for j in indices], [y[s][j] for j in indices]) for s in SEEDS)

    aurocs = {k: auc(k, range(len(task))) for k in conf}
    stronger = max(("base-reader", "stage1-reader"), key=aurocs.get)
    gain = aurocs["trained"] - aurocs[stronger]
    rng = random.Random(0)
    draws = []
    fold = sum(int(hashlib.sha256(i.encode()).hexdigest(), 16) % 2 == 0 for i in task)
    for _ in range(2000):
        sample = [rng.randrange(len(task)) for _ in task]
        draws.append(auc("trained", sample) - auc(stronger, sample))
        # Preserve the frozen v2 bootstrap stream, which interleaved two within-fold routing resamples.
        for size in (fold, len(task) - fold):
            for _j in range(size):
                rng.randrange(size)
    draws.sort()
    ece = mean(metrics.ece(conf["trained"][s], y[s]) for s in SEEDS)
    base, final = accuracy("base", task), accuracy("final", task)
    base_dates, final_dates = accuracy("base", dates), accuracy("final", dates)
    # Pass 1 verdicts must agree, not merely aggregate to the same accuracy.

    pass1 = {s: {i: grade(items[i], grades["final"][s][i]["pass1_response"])["correct"] for i in task} for s in SEEDS}
    if any(pass1[s][i] != grades["final"][s][i]["correct"] for s in SEEDS for i in task):
        raise ValueError("Pass 2 changed a Pass 1 verdict")
    wo = accuracy("final", held)
    stage1 = mean(mean(pass1[s][i] for i in task) for s in SEEDS)
    stage1_wo = mean(mean(pass1[s][i] for i in held) for s in SEEDS)
    return {
        "base_accuracy": base,
        "final_accuracy": final,
        "stage1_accuracy": stage1,
        "held_accuracy": wo,
        "stage1_held_accuracy": stage1_wo,
        "base_dates": base_dates,
        "final_dates": final_dates,
        "base_ece": mean(
            metrics.ece(
                [grades["base"][s][i]["confidence"] for i in task], [grades["base"][s][i]["correct"] for i in task]
            )
            for s in SEEDS
        ),
        "ece": ece,
        "auroc": aurocs,
        "stronger": stronger,
        "g5b": gain,
        "ci": [draws[50], draws[1949]],
        "brier": mean(metrics.brier(conf["trained"][s], y[s]) for s in SEEDS),
        "prediction_sha256": hashes,
        "numerical_gates": {
            "G1": final >= base + 0.050,
            "G2": final >= stage1 - 0.014,
            "G3": wo >= stage1_wo - 0.030,
            "G4": ece <= 0.20,
            "G5a": aurocs["trained"] >= 0.65,
            "G5b": gain >= 0.03 and draws[50] > 0,
            "G6": final_dates >= base_dates - 0.050,
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["short", "full"], default="short", nargs="?")
    ap.add_argument("--inputs", type=Path, default=os.environ.get("CASCADE_INPUTS"))
    ap.add_argument("--weights", type=Path, default=os.environ.get("CASCADE_WEIGHTS"))
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify real inputs and weights and print the model commands without executing them.",
    )
    args = ap.parse_args()
    short = args.mode == "short"
    if not short and args.out is None:
        ap.error("full confirmation requires a new --out directory")
    start = time.monotonic()
    paths, items = prepare_inputs(args.mode, args.inputs)
    w = weights(args.weights)
    out = args.out or Path(tempfile.mkdtemp(prefix="cascade-short-")) / "output"
    if not args.prepare_only:
        out.mkdir(exist_ok=False, parents=True)
    cmd = [
        sys.executable,
        "-m",
        "scripts.calibrated_cascade.run_eval",
        "--backend",
        "transformers",
        "--revision",
        BASE_REVISION,
        "--temperature",
        "0.3",
        "--max-tokens",
        "640",
        "--seeds",
        "1",
        "2",
        "3",
        "--items",
        *map(str, paths),
    ]
    for arm, flags in [
        ("final", ["--adapters", str(w / "stage1"), "--check-adapter", str(w / "check")]),
        ("base", []),
    ]:
        invocation = [*cmd, *flags, "--out", str(out / arm)]
        if args.prepare_only:
            print(json.dumps({"mode": args.mode, "arm": arm, "items": len(items), "seeds": SEEDS, "argv": invocation}))
        else:
            subprocess.run(invocation, check=True)
    if args.prepare_only:
        return
    if short:
        result = {arm: json.loads((out / arm / "summary.json").read_text())["mean"] for arm in ("base", "final")}
    else:
        # Feed the readers the original Stage 1 text. The check-token field in the delivered text is never their input.
        for s in SEEDS:
            raw = read_jsonl(out / "final" / f"responses-seed{s}.jsonl")
            write_jsonl(
                out / f"pass1-{s}.jsonl",
                [
                    {"id": r["id"], "seed": s, "response": r["pass1_response"]}
                    for r in raw
                    if items[r["id"]]["kind"] != "control"
                ],
            )
        for name, flags in [("base-reader", []), ("stage1-reader", ["--adapters", str(w / "stage1")])]:
            all_rows = out / f"{name}.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.calibrated_cascade.check",
                    "score",
                    "--items",
                    *map(str, paths),
                    "--responses",
                    *(str(out / f"pass1-{s}.jsonl") for s in SEEDS),
                    "--revision",
                    BASE_REVISION,
                    *flags,
                    "--out",
                    str(all_rows),
                ],
                check=True,
            )
            reader = read_jsonl(all_rows)
            if len(reader) != 2700 or any(r["seed"] not in SEEDS for r in reader):
                raise ValueError(f"{name}: unexpected reader rows")
            for s in SEEDS:
                write_jsonl(out / f"{name}-seed{s}.jsonl", [r for r in reader if r["seed"] == s])
        result = score(out, items)
    result["seconds"] = time.monotonic() - start
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

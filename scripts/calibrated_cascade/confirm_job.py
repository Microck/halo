"""Prepare the pinned artifacts, then run the confirmation in a separate offline process."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from scripts.calibrated_cascade import paired_eval
from scripts.calibrated_cascade.common import BASE_MODEL, BASE_REVISION, read_jsonl, write_jsonl

SMOKE = {"smoke-dev.jsonl": "70c773284129daa1db4fda5faa0a07136aa5c26e17d78cb0e0dcd466ec3c6b93"}
DATASET = "Microck/ministral3-8b-calibrated-cascade-data"
REVISION = "e89b3d387731e911d04899e8edc9b7d2308e9586"
MANIFEST_SHA256 = "c0af8622ff782163efc90defbbe7b37d5e2e8db2d8991ed741704176a47fb594"


def resolve_inputs(revision, offline):
    root = Path(
        snapshot_download(
            DATASET,
            revision=revision,
            repo_type="dataset",
            ignore_patterns=[".gitattributes"],
            local_files_only=offline,
        )
    )
    if root.name != REVISION:
        raise ValueError("Dataset snapshot does not match the pinned revision")
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != root / ".gitattributes":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(root)}\n")
    listing = "".join(lines)
    if hashlib.sha256(listing.encode()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Dataset snapshot differs from the 17-file manifest")
    return root, listing


def prepare_models():
    snapshot_download(
        BASE_MODEL,
        revision=BASE_REVISION,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "model*.safetensors"],
    )
    paired_eval.weights(None)


def smoke(out, root):
    w = paired_eval.weights(None)
    (path,) = paired_eval.inputs(SMOKE, root)
    subprocess.run(
        [
            sys.executable,
            "-EB",
            "-m",
            "scripts.calibrated_cascade.run_eval",
            "--items",
            str(path),
            "--seeds",
            "1",
            "--adapters",
            str(w / "stage1"),
            "--check-adapter",
            str(w / "check"),
            "--no-score",
            "--out",
            str(out / "smoke"),
        ],
        cwd=root,
        check=True,
    )
    items = {r["id"] for r in read_jsonl(path)}
    raw = paired_eval.indexed(read_jsonl(out / "smoke/responses-seed1.jsonl"), items, 1)
    write_jsonl(
        out / "smoke/pass1.jsonl", [{"id": i, "seed": 1, "response": r["pass1_response"]} for i, r in raw.items()]
    )
    subprocess.run(
        [
            sys.executable,
            "-EB",
            "-m",
            "scripts.calibrated_cascade.check",
            "score",
            "--items",
            str(path),
            "--responses",
            str(out / "smoke/pass1.jsonl"),
            "--adapters",
            str(w / "stage1"),
            "--check-adapter",
            str(w / "check"),
            "--out",
            str(out / "smoke/check.jsonl"),
        ],
        cwd=root,
        check=True,
    )
    other = paired_eval.indexed(read_jsonl(out / "smoke/check.jsonl"), items, 1)
    delta = max(abs(raw[i]["p_yes"] - other[i]["p_yes"]) for i in items)
    if len(items) != 32 or not delta < 0.02:
        raise ValueError(f"Smoke failed on {len(items)} items: max difference {delta}")
    return {"items": len(items), "max_abs_diff": delta}


def offline(out, revision):
    if (
        os.environ.get("HF_HUB_OFFLINE") != "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
        or os.environ.get("HF_TOKEN")
    ):
        raise ValueError("Confirmation requires an offline child with no Hub token")
    root, _ = resolve_inputs(revision, offline=True)
    out.mkdir(exist_ok=False, parents=True)
    smoke_result = smoke(out, root)
    subprocess.run(
        [
            sys.executable,
            "-EB",
            "-m",
            "scripts.calibrated_cascade.paired_eval",
            "full",
            "--inputs",
            ".",
            "--out",
            str(out / "full"),
        ],
        cwd=root,
        check=True,
    )
    result = json.loads((out / "full/result.json").read_text())
    receipt = {
        "head": os.environ["EXPECTED_HEAD"],
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip(),
        "smoke": smoke_result,
        "panel": paired_eval.PANEL,
        "model_revision": paired_eval.ADAPTER_REVISION,
        "dataset_revision": revision,
        "seeds": paired_eval.SEEDS,
        "short": None,
    }
    if all(result["numerical_gates"].values()):
        command = yaml.safe_load(Path("competition/submission.yaml").read_text())["run"]["command"]
        start = time.monotonic_ns()
        measured = subprocess.run(["bash", "-ec", command], stdout=subprocess.PIPE, text=True, check=True)
        elapsed = time.monotonic_ns() - start
        receipt["short"] = {
            "wall_ns": elapsed,
            "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
            "result": json.loads(measured.stdout.splitlines()[-1]),
        }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["resolve", "prepare-and-run", "offline"])
    parser.add_argument("--dataset-revision", required=True, choices=[REVISION])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.stage == "resolve":
        _, listing = resolve_inputs(args.dataset_revision, offline=os.environ.get("HF_HUB_OFFLINE") == "1")
        print(listing, end="")
    elif args.out is None:
        parser.error(f"{args.stage} requires --out")
    elif args.stage == "offline":
        offline(args.out.resolve(), args.dataset_revision)
    else:
        resolve_inputs(args.dataset_revision, offline=False)
        prepare_models()
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
                "HUGGINGFACE_HUB_TOKEN",
                "CASCADE_INPUTS",
                "CASCADE_WEIGHTS",
                "PYTHONPATH",
            )
        }
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            WANDB_MODE="offline",
            PYTHONDONTWRITEBYTECODE="1",
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "scripts.calibrated_cascade.confirm_job",
                "offline",
                "--dataset-revision",
                args.dataset_revision,
                "--out",
                str(args.out),
            ],
            env=env,
            check=True,
        )

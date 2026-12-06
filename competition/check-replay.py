"""Compare every published replay input with its source in this checkout."""

import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "competition/api-worlds/cohorts.py",
    "competition/api-worlds/controls.py",
    "competition/api-worlds/episodes.py",
    "competition/api-worlds/evaluate.py",
    "competition/api-worlds/fresh.py",
    "competition/api-worlds/handbooks.py",
    "competition/api-worlds/native.py",
    "competition/api-worlds/pilot.py",
    "competition/api-worlds/rollout.py",
    "competition/api-worlds/smoke.py",
    "competition/api-worlds/worlds.py",
    "competition/api-worlds/resolve-eval.py",
    "competition/artifacts/resolve-protocol.json",
)


def main():
    manifest = yaml.safe_load((ROOT / "competition/submission.yaml").read_text())
    snapshot = snapshot_download(
        "Microck/dated-api-policy-worlds-v2",
        repo_type="dataset",
        revision=manifest["extra"]["dataset_revision"],
        allow_patterns="replay/*",
    )
    release = Path(snapshot) / "replay"
    for filename in FILES:
        if (release / filename).read_bytes() != (ROOT / filename).read_bytes():
            raise SystemExit(f"Released bytes differ in {filename}")
    sys.stdout.write(f"Matched {len(FILES)} files.\n")


if __name__ == "__main__":
    main()

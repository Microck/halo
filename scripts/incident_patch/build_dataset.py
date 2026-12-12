"""Build complete contamination-audited IncidentPatch dataset splits (train/dev/test/fresh).

Supports optional Nebius Token Factory narrative augmentation (keeping all configs,
events, guardrails, and ground-truth labels untouched) and optional mixing of
verified self-distilled general reasoning replay anchors to prevent capability collapse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from scripts.incident_patch.audit_splits import audit_splits
from scripts.incident_patch.fresh_generator import generate_fresh_items
from scripts.incident_patch.generator import generate_split
from scripts.incident_patch.nebius_narratives import DEFAULT_NEBIUS_MODEL, augment_items_with_nebius


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def _to_sft_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "source": "incident_patch",
        "family": item["family"],
        "domain": item["domain"],
        "messages": item["messages"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IncidentPatch train/dev/test/fresh dataset files.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-n", type=int, default=2400)
    parser.add_argument("--dev-n", type=int, default=128)
    parser.add_argument("--test-n", type=int, default=160)
    parser.add_argument("--fresh-n", type=int, default=160)
    parser.add_argument("--train-seed", type=int, default=1001)
    parser.add_argument("--dev-seed", type=int, default=2002)
    parser.add_argument("--test-seed", type=int, default=3003)
    parser.add_argument("--fresh-seed", type=int, default=9901)
    parser.add_argument("--use-nebius", action="store_true")
    parser.add_argument("--nebius-model", default=DEFAULT_NEBIUS_MODEL)
    parser.add_argument("--nebius-fraction", type=float, default=0.6)
    parser.add_argument("--replay-jsonl", default=None, help="Optional verified replay anchors JSONL to mix into SFT.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating splits: train={args.train_n}, dev={args.dev_n}, test={args.test_n}, fresh={args.fresh_n}...", flush=True)
    train = generate_split("train", count=args.train_n, seed=args.train_seed)
    dev = generate_split("dev", count=args.dev_n, seed=args.dev_seed)
    test = generate_split("test", count=args.test_n, seed=args.test_seed)
    fresh = generate_fresh_items(count=args.fresh_n, seed=args.fresh_seed)

    nebius_stats: dict[str, Any] = {}
    if args.use_nebius:
        print(f"Augmenting train/dev/test with Nebius Token Factory ({args.nebius_model})...", flush=True)
        train, nebius_stats["train"] = augment_items_with_nebius(
            train, fraction=args.nebius_fraction, model=args.nebius_model
        )
        dev, nebius_stats["dev"] = augment_items_with_nebius(
            dev, fraction=args.nebius_fraction, model=args.nebius_model
        )
        test, nebius_stats["test"] = augment_items_with_nebius(
            test, fraction=args.nebius_fraction, model=args.nebius_model
        )
        # Keep fresh strictly offline/unmodified so organizer-fresh runs match exactly!

    audit = audit_splits({"train": train, "dev": dev, "test": test, "fresh": fresh})
    if not audit["ok"]:
        raise RuntimeError(f"Contamination audit FAILED:\n{json.dumps(audit, indent=2)}")

    # Save raw splits for full auditability and standalone eval
    hashes = {
        "train_raw": _write_jsonl(out_dir / "raw" / "train_items.jsonl", train),
        "dev_eval": _write_jsonl(out_dir / "eval" / "dev_items.jsonl", dev),
        "test_eval": _write_jsonl(out_dir / "eval" / "test_items.jsonl", test),
        "fresh_eval": _write_jsonl(out_dir / "eval" / "fresh_items.jsonl", fresh),
    }

    # Task-only SFT file (used for ablation A)
    rng = random.Random(args.train_seed + 77)
    task_sft_rows = [_to_sft_row(it) for it in train]
    rng.shuffle(task_sft_rows)
    hashes["sft_task_only"] = _write_jsonl(out_dir / "train" / "sft_task_only.jsonl", task_sft_rows)

    # Full SFT file (task + replay anchors if provided)
    full_sft_rows = list(task_sft_rows)
    replay_count = 0
    if args.replay_jsonl and Path(args.replay_jsonl).exists():
        with open(args.replay_jsonl, encoding="utf-8") as f:
            replay_rows = [json.loads(line) for line in f if line.strip()]
        replay_count = len(replay_rows)
        full_sft_rows.extend(replay_rows)
        rng.shuffle(full_sft_rows)
    hashes["sft_full"] = _write_jsonl(out_dir / "train" / "sft_full.jsonl", full_sft_rows)

    manifest = {
        "counts": {
            "train_task": len(train),
            "replay_anchors": replay_count,
            "sft_full": len(full_sft_rows),
            "dev": len(dev),
            "test": len(test),
            "fresh": len(fresh),
        },
        "seeds": {
            "train": args.train_seed,
            "dev": args.dev_seed,
            "test": args.test_seed,
            "fresh": args.fresh_seed,
        },
        "nebius": nebius_stats,
        "audit": audit,
        "sha256": hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

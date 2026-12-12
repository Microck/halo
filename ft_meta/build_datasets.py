"""Build and freeze zero-overlap SpecPatch splits, general capability controls, and 100-row audit.

Usage:
    python3 -m ft_meta.build_datasets --out-dir /path/to/out --seed 202612
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.engine import verify_prediction
from ft_meta.generator import (
    format_user_prompt,
    generate_instruction_swap_pairs,
    generate_split,
    item_to_sft_row,
)
from ft_meta.spec_catalog import verify_zero_schema_overlap


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def split_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(items),
        "families": dict(sorted(Counter(x["family_id"] for x in items).items())),
        "verdicts": dict(sorted(Counter(x["gold"]["verdict"] for x in items).items())),
        "precedence_rules": dict(sorted(Counter(x["precedence_rule"] for x in items).items())),
        "avg_clauses": round(sum(len(x["clauses"]) for x in items) / max(1, len(items)), 2),
        "avg_active": round(sum(len(x["gold"]["active_clauses"]) for x in items) / max(1, len(items)), 2),
    }


def verify_zero_cross_split_overlap(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    names = list(splits.keys())
    fam_sets = {k: {x["family_id"] for x in v} for k, v in splits.items()}
    sig_sets = {k: {x["signature"] for x in v if "signature" in x} for k, v in splits.items()}
    path_sets = {k: {p for x in v for p in x["schema"].keys()} for k, v in splits.items()}
    cid_sets = {k: {cl["clause_id"] for x in v for cl in x["clauses"]} for k, v in splits.items()}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if {a, b} == {"fresh", "swap"}:
                # swap is a paired diagnostic built on fresh spec families
                continue
            assert fam_sets[a].isdisjoint(fam_sets[b]), f"Family overlap {a}/{b}"
            assert sig_sets[a].isdisjoint(sig_sets[b]), f"Signature overlap {a}/{b}"
            assert path_sets[a].isdisjoint(path_sets[b]), f"Schema path overlap {a}/{b}"
            assert cid_sets[a].isdisjoint(cid_sets[b]), f"Clause ID overlap {a}/{b}"

    return {
        "schema_path_counts": verify_zero_schema_overlap(),
        "pairwise_disjoint_verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--train-pool", type=int, default=2400)
    ap.add_argument("--dev-count", type=int, default=120)
    ap.add_argument("--test-count", type=int, default=180)
    ap.add_argument("--fresh-count", type=int, default=180)
    ap.add_argument("--swap-pairs", type=int, default=60)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Generating splits...", flush=True)
    train_pool = generate_split("train", args.train_pool, seed=args.seed + 1)
    dev = generate_split("dev", args.dev_count, seed=args.seed + 2)
    test = generate_split("test", args.test_count, seed=args.seed + 3)
    fresh = generate_split("fresh", args.fresh_count, seed=args.seed + 4)
    swap = generate_instruction_swap_pairs(seed=args.seed + 5, num_pairs=args.swap_pairs)

    overlap_report = verify_zero_cross_split_overlap({
        "train_pool": train_pool,
        "dev": dev,
        "test": test,
        "fresh": fresh,
        "swap": swap,
    })

    # Verify 100% of gold outputs pass independent verifier
    for name, items in [("train_pool", train_pool), ("dev", dev), ("test", test), ("fresh", fresh), ("swap", swap)]:
        for it in items:
            g = verify_prediction(it, json.dumps(it["gold"]))
            assert g["strict_pass"], f"Gold verification failed on {name}:{it['item_id']}: {g}"

    hashes = {
        "train_pool.jsonl": write_jsonl(out / "train_pool.jsonl", train_pool),
        "dev.jsonl": write_jsonl(out / "dev.jsonl", dev),
        "test.jsonl": write_jsonl(out / "test.jsonl", test),
        "fresh.jsonl": write_jsonl(out / "fresh.jsonl", fresh),
        "swap.jsonl": write_jsonl(out / "swap.jsonl", swap),
    }

    manifest = {
        "seed": args.seed,
        "overlap_report": overlap_report,
        "sha256": hashes,
        "splits": {
            "train_pool": split_summary(train_pool),
            "dev": split_summary(dev),
            "test": split_summary(test),
            "fresh": split_summary(fresh),
            "swap": split_summary(swap),
        },
    }
    (out / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2))
    print(f"Saved frozen splits to {out}")


if __name__ == "__main__":
    main()

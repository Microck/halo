"""Build and freeze zero-overlap SpecCode-RFC splits across all 16 Firecrawl-harvested RFC/W3C families."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.spec_catalog import verify_zero_schema_overlap
from ft_meta.speccode import (
    generate_speccode_split,
    generate_speccode_swap_pairs,
)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(items),
        "families": dict(sorted(Counter(x["family_id"] for x in items).items())),
        "waiver_modes": dict(sorted(Counter(x["profile"]["waiver_mode"] for x in items).items())),
        "strict_upper_open": dict(sorted(Counter(str(x["profile"]["strict_upper_open"]) for x in items).items())),
        "tests_per_item": len(items[0]["tests"]) if items else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--train-pool", type=int, default=1600)
    ap.add_argument("--dev-count", type=int, default=120)
    ap.add_argument("--test-count", type=int, default=150)
    ap.add_argument("--fresh-count", type=int, default=150)
    ap.add_argument("--swap-pairs", type=int, default=60)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Generating SpecCode-RFC splits...", flush=True)
    train_pool = generate_speccode_split("train", args.train_pool, seed=args.seed + 1)
    dev = generate_speccode_split("dev", args.dev_count, seed=args.seed + 2)
    test = generate_speccode_split("test", args.test_count, seed=args.seed + 3)
    fresh = generate_speccode_split("fresh", args.fresh_count, seed=args.seed + 4)
    swap = generate_speccode_swap_pairs(seed=args.seed + 5, num_pairs=args.swap_pairs)

    # Assert strict zero overlap across splits
    splits = {"train_pool": train_pool, "dev": dev, "test": test, "fresh": fresh}
    fams = {k: {x["family_id"] for x in v} for k, v in splits.items()}
    sigs = {k: {x["signature"] for x in v} for k, v in splits.items()}
    paths = {k: {p for x in v for p in x["profile"]["schema"].keys()} for k, v in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert fams[a].isdisjoint(fams[b]), f"Family overlap {a}/{b}"
            assert sigs[a].isdisjoint(sigs[b]), f"Sig overlap {a}/{b}"
            assert paths[a].isdisjoint(paths[b]), f"Path overlap {a}/{b}"

    hashes = {
        "train_pool.jsonl": write_jsonl(out / "train_pool.jsonl", train_pool),
        "dev.jsonl": write_jsonl(out / "dev.jsonl", dev),
        "test.jsonl": write_jsonl(out / "test.jsonl", test),
        "fresh.jsonl": write_jsonl(out / "fresh.jsonl", fresh),
        "swap.jsonl": write_jsonl(out / "swap.jsonl", swap),
    }

    manifest = {
        "benchmark": "SpecCode-RFC",
        "seed": args.seed,
        "schema_path_counts": verify_zero_schema_overlap(),
        "pairwise_disjoint_verified": True,
        "sha256": hashes,
        "splits": {
            "train_pool": summarize(train_pool),
            "dev": summarize(dev),
            "test": summarize(test),
            "fresh": summarize(fresh),
            "swap": summarize(swap),
        },
    }
    (out / "speccode_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2))
    print(f"Saved frozen SpecCode-RFC splits to {out}")


if __name__ == "__main__":
    main()

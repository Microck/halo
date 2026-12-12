"""100-random-row data, label, and zero-overlap audit for SpecCode-RFC training data."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.speccode import verify_speccode_prediction


def run_speccode_audit(
    train_sft_jsonl: Path,
    train_pool_jsonl: Path,
    eval_jsonls: list[Path],
    out_json: Path,
    sample_n: int = 100,
    seed: int = 20261212,
) -> dict[str, Any]:
    sft_rows = [json.loads(l) for l in train_sft_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool_map = {
        x["item_id"]: x
        for x in (json.loads(l) for l in train_pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    eval_families: set[str] = set()
    eval_sigs: set[str] = set()
    eval_paths: set[str] = set()
    for ep in eval_jsonls:
        for l in ep.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            ex = json.loads(l)
            eval_families.add(ex["family_id"])
            if "signature" in ex:
                eval_sigs.add(ex["signature"])
            eval_paths.update(ex["profile"]["schema"].keys())

    rng = random.Random(seed)
    sample = rng.sample(sft_rows, min(sample_n, len(sft_rows)))

    records = []
    passed = 0
    failed = 0
    leaks = 0
    fam_counts: Counter[str] = Counter()
    baseten_guarded = 0

    for row in sample:
        iid = row["item_id"]
        fam = row.get("family_id", "unknown")
        fam_counts[fam] += 1
        msgs = row["messages"]
        assert len(msgs) == 3 and msgs[2]["role"] == "assistant"
        reasoning = msgs[2].get("reasoning_content", "")
        content = msgs[2].get("content", "")
        if row.get("baseten_hard_negative"):
            baseten_guarded += 1

        if fam.startswith("replay_"):
            if "mmlu" in fam:
                ok = bool(reasoning.strip()) and bool(content.strip())
            else:
                ok = bool(reasoning.strip()) and "####" in content
            status = "replay_ok" if ok else "replay_malformed"
            leaked = False
            tests_passed = None
        else:
            it = pool_map.get(iid)
            if it is None:
                ok = False
                status = "missing_pool_item"
                leaked = False
                tests_passed = 0
            else:
                grade = verify_speccode_prediction(it, content)
                leaked = (
                    it["family_id"] in eval_families
                    or it.get("signature") in eval_sigs
                    or bool(set(it["profile"]["schema"].keys()) & eval_paths)
                )
                ok = grade["strict_pass"] and bool(reasoning.strip()) and not leaked
                status = "ok" if ok else f"fail:{grade['failure_reason']}:leaked={leaked}"
                tests_passed = grade["passed"]

        if ok:
            passed += 1
        else:
            failed += 1
        if leaked:
            leaks += 1

        records.append({
            "item_id": iid,
            "family_id": fam,
            "baseten_hard_negative": bool(row.get("baseten_hard_negative", False)),
            "reasoning_chars": len(reasoning),
            "answer_chars": len(content),
            "tests_passed_of_24": tests_passed,
            "verified": ok,
            "status": status,
        })

    report = {
        "benchmark": "SpecCode-RFC",
        "audit_seed": seed,
        "total_train_rows": len(sft_rows),
        "audited_sample_size": len(sample),
        "verified_pass_count": passed,
        "verified_fail_count": failed,
        "cross_split_leak_hits": leaks,
        "baseten_hard_negatives_in_sample": baseten_guarded,
        "family_distribution": dict(sorted(fam_counts.items())),
        "sample_records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sft", required=True)
    ap.add_argument("--train-pool", required=True)
    ap.add_argument("--eval-jsonls", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--sample-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    rep = run_speccode_audit(
        Path(args.train_sft),
        Path(args.train_pool),
        [Path(p) for p in args.eval_jsonls],
        Path(args.out_json),
        sample_n=args.sample_n,
        seed=args.seed,
    )
    print(f"Audit: {rep['verified_pass_count']}/{rep['audited_sample_size']} passed, leaks={rep['cross_split_leak_hits']}")


if __name__ == "__main__":
    main()

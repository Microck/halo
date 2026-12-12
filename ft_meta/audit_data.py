"""Automated + inspectable 100-random-row data & label audit for SpecPatch training data."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.engine import solve_item, verify_prediction


def _five_grams(text: str) -> set[tuple[str, ...]]:
    toks = text.lower().split()
    if len(toks) < 5:
        return set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def run_audit(
    train_sft_jsonl: Path,
    train_items_jsonl: Path,
    eval_jsonls: list[Path],
    out_json: Path,
    sample_n: int = 100,
    seed: int = 202612,
) -> dict[str, Any]:
    sft_rows = [json.loads(l) for l in train_sft_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    item_map = {
        x["item_id"]: x
        for x in (json.loads(l) for l in train_items_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    eval_families: set[str] = set()
    eval_sigs: set[str] = set()
    eval_paths: set[str] = set()
    eval_cids: set[str] = set()
    for ep in eval_jsonls:
        for l in ep.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            ex = json.loads(l)
            eval_families.add(ex["family_id"])
            if "signature" in ex:
                eval_sigs.add(ex["signature"])
            eval_paths.update(ex["schema"].keys())
            for cl in ex["clauses"]:
                eval_cids.add(cl["clause_id"])

    rng = random.Random(seed)
    sample = rng.sample(sft_rows, min(sample_n, len(sft_rows)))

    audited_records = []
    passed = 0
    failed = 0
    leak_hits = 0
    verdict_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()

    for row in sample:
        iid = row["item_id"]
        fam = row.get("family_id", "unknown")
        family_counts[fam] += 1
        verdict_counts[row.get("verdict", "UNKNOWN")] += 1

        msgs = row["messages"]
        assert len(msgs) == 3 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user" and msgs[2]["role"] == "assistant"
        reasoning = msgs[2].get("reasoning_content", "")
        content = msgs[2].get("content", "")

        if fam.startswith("replay_"):
            ok = bool(reasoning.strip()) and "####" in content
            reason = "replay_ok" if ok else "replay_malformed"
            leaked = False
        else:
            it = item_map.get(iid)
            if it is None:
                ok = False
                reason = "missing_source_item"
                leaked = False
            else:
                re_gold = solve_item(it)
                grade = verify_prediction(it, content)
                leaked = (
                    it["family_id"] in eval_families
                    or it.get("signature") in eval_sigs
                    or bool(set(it["schema"].keys()) & eval_paths)
                    or bool({cl["clause_id"] for cl in it["clauses"]} & eval_cids)
                )
                ok = grade["strict_pass"] and (re_gold == it["gold"]) and bool(reasoning.strip()) and not leaked
                reason = "ok" if ok else f"fail:{grade['failure_reason']}:leaked={leaked}"

        if ok:
            passed += 1
        else:
            failed += 1
        if leaked:
            leak_hits += 1

        audited_records.append({
            "item_id": iid,
            "family_id": fam,
            "verdict": row.get("verdict"),
            "precedence_rule": row.get("precedence_rule"),
            "reasoning_chars": len(reasoning),
            "answer_chars": len(content),
            "verified": ok,
            "status": reason,
        })

    report = {
        "audit_seed": seed,
        "total_train_rows": len(sft_rows),
        "audited_sample_size": len(sample),
        "verified_pass_count": passed,
        "verified_fail_count": failed,
        "cross_split_leak_hits": leak_hits,
        "verdict_distribution": dict(sorted(verdict_counts.items())),
        "family_distribution": dict(sorted(family_counts.items())),
        "sample_records": audited_records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sft", required=True)
    ap.add_argument("--train-items", required=True)
    ap.add_argument("--eval-jsonls", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--sample-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()
    rep = run_audit(
        Path(args.train_sft),
        Path(args.train_items),
        [Path(p) for p in args.eval_jsonls],
        Path(args.out_json),
        sample_n=args.sample_n,
        seed=args.seed,
    )
    print(f"Audit complete: {rep['verified_pass_count']}/{rep['audited_sample_size']} passed, leaks={rep['cross_split_leak_hits']}")


if __name__ == "__main__":
    main()

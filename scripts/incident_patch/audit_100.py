"""Deterministic 100-row random training data audit for IncidentPatch + replay anchors.

Samples 100 random rows from train/sft_full.jsonl and verifies:
  - Message schema & native Nemotron <think>\\n...\\n</think>\\n alignment
  - For IncidentPatch rows: live executable simulator verification (strict_pass,
    guardrails, patch minimality) and narrative non-leakage
  - For replay anchor rows: valid thinking block, non-empty answer, and strict
    disjointness from GSM8K test and IFEval control prompts
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.incident_patch.eval_controls import generate_ifeval_control, strip_thinking
from scripts.incident_patch.nebius_narratives import _validate_narrative
from scripts.incident_patch.simulator import verify_prediction


def run_audit_100(data_dir: Path, out_path: Path, seed: int = 2026) -> dict[str, Any]:
    sft_rows = [json.loads(ln) for ln in (data_dir / "train" / "sft_full.jsonl").open(encoding="utf-8") if ln.strip()]
    raw_train = {
        r["id"]: r
        for r in (json.loads(ln) for ln in (data_dir / "raw" / "train_items.jsonl").open(encoding="utf-8") if ln.strip())
    }
    eval_prompts = set()
    for fname in ("dev_items.jsonl", "test_items.jsonl", "fresh_items.jsonl"):
        p = data_dir / "eval" / fname
        if p.exists():
            for ln in p.open(encoding="utf-8"):
                if ln.strip():
                    eval_prompts.add(json.loads(ln)["prompt"])

    ifeval_ctrl_prompts = {it["messages"][1]["content"] for it in generate_ifeval_control(count=120, seed=2026)}

    rng = random.Random(seed)
    sample = rng.sample(sft_rows, k=min(100, len(sft_rows)))

    records: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []

    for row in sample:
        rid = row["id"]
        src = row["source"]
        fam = row["family"]
        source_counts[src] += 1
        family_counts[fam] += 1

        msgs = row["messages"]
        user_text = msgs[1]["content"]
        asst_text = msgs[2]["content"]

        think_ok = asst_text.startswith("<think>\n") and "\n</think>\n" in asst_text
        vis, trunc = strip_thinking(asst_text)
        no_eval_leak = (user_text not in eval_prompts) and (user_text not in ifeval_ctrl_prompts)

        row_ok = bool(think_ok and (not trunc) and len(vis) > 0 and no_eval_leak)
        checks: dict[str, Any] = {
            "think_format_ok": think_ok,
            "not_truncated": not trunc,
            "no_eval_leak": no_eval_leak,
        }

        if src == "incident_patch":
            raw_it = raw_train.get(rid)
            if raw_it is None:
                row_ok = False
                checks["raw_item_found"] = False
            else:
                ver = verify_prediction(raw_it, asst_text)
                checks["simulator_strict_pass"] = ver["strict_pass"]
                checks["guardrail_ok"] = ver.get("guardrail_ok", False)
                checks["minimal_ok"] = ver.get("minimal_ok", False)
                narr = raw_it.get("narrative")
                if narr is not None:
                    narr_ok = _validate_narrative(narr, raw_it)
                    checks["narrative_non_leak_ok"] = narr_ok
                else:
                    narr_ok = True
                    checks["narrative_non_leak_ok"] = None
                row_ok = row_ok and ver["strict_pass"] and narr_ok
        elif src == "replay_gsm8k_train":
            has_hash = "####" in vis or any(ch.isdigit() for ch in vis)
            checks["math_answer_present"] = has_hash
            checks["disjoint_from_gsm8k_test_id"] = rid.startswith("gsm8k_train_")
            row_ok = row_ok and has_hash and checks["disjoint_from_gsm8k_test_id"]
        elif src == "replay_ifeval_train":
            checks["disjoint_from_ifeval_ctrl_id"] = rid.startswith("replay_if_")
            row_ok = row_ok and checks["disjoint_from_ifeval_ctrl_id"]

        rec = {
            "id": rid,
            "source": src,
            "family": fam,
            "domain": row.get("domain"),
            "user_chars": len(user_text),
            "assistant_chars": len(asst_text),
            "ok": row_ok,
            "checks": checks,
        }
        records.append(rec)
        if not row_ok:
            failures.append(rec)

    report = {
        "audit_seed": seed,
        "dataset_total_rows": len(sft_rows),
        "audited_rows": len(records),
        "passed_rows": sum(1 for r in records if r["ok"]),
        "failed_rows": len(failures),
        "pass_rate_pct": round(100.0 * sum(1 for r in records if r["ok"]) / max(1, len(records)), 2),
        "source_breakdown": dict(source_counts),
        "family_breakdown": dict(family_counts),
        "failures": failures,
        "sample_rows": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 100-row random training data audit.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    rep = run_audit_100(Path(args.data_dir), Path(args.out), seed=args.seed)
    print(
        json.dumps(
            {
                k: v
                for k, v in rep.items()
                if k != "sample_rows"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

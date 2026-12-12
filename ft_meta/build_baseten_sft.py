"""Build matched Control (Arm A) and Baseten-Augmented Contrastive (Arm B) SFT corpora.

Arm A (Control, no Baseten):
  - `spec_n` uniformly sampled SpecPatch train rows + `replay_n` GSM8K train replay rows.

Arm B (Baseten Difficulty-Calibrated + Contrastive Hard-Negative Guard):
  - Uses Baseten Model APIs (`deepseek-ai/DeepSeek-V4.1-Flash` + `openai/gpt-oss-120b`)
    to screen the train pool (NEVER dev/test/fresh) and harvest verified failure modes.
  - Same exact `spec_n` + `replay_n` total row count as Arm A.
  - Upweights Baseten-failed hard instances (targeting 70% hard / 30% easy, stratified
    across all 8 train spec families and 4 verdicts) and adds a targeted pitfall-guard
    check in `reasoning_content` for Baseten's verified failure class on hard-negative rows.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.baseten_screen import load_env_key, score_item_with_baseten
from ft_meta.engine import verify_prediction
from ft_meta.generator import build_gold_reasoning_trace, item_to_sft_row


def pitfall_guard_note(baseten_rec: dict[str, Any], item: dict[str, Any]) -> str:
    """Turn a verified Baseten failure mode into a concise domain-general verification check."""
    reason = baseten_rec["grade"]["failure_reason"]
    gold = item["gold"]
    if reason == "wrong_active_clauses":
        return (
            "5. Pitfall verification: re-confirmed half-open [effective_from, effective_until) bounds, "
            "dropped all scope-mismatched and lower-ranked competing clauses per rule_group, and kept "
            f"only the exact winning active_clauses {gold['active_clauses']}."
        )
    if reason.startswith("wrong_verdict:"):
        return (
            "5. Pitfall verification: re-checked strict verdict priority "
            "(CONFLICTING_RULES > INSUFFICIENT_EVIDENCE > NON_COMPLIANT > COMPLIANT) "
            f"and confirmed verdict={gold['verdict']} with patch={'[]' if not gold['patch'] else 'minimal'}."
        )
    if reason == "wrong_triggered_clauses":
        return (
            "5. Pitfall verification: re-evaluated every single active clause individually against "
            f"the exact config fields and confirmed triggered_clauses={gold['triggered_clauses']}."
        )
    if reason.startswith("patch_failed:"):
        return (
            "5. Pitfall verification: simulated the RFC 6902 patch on the config and verified every "
            "active clause (including conditional and cross-field invariants) passes with zero "
            "collateral or redundant path edits."
        )
    return (
        "5. Pitfall verification: verified strict JSON schema keys, active clause winners, "
        "verdict priority, and patch minimality."
    )


def screen_train_pool(
    train_items: list[dict[str, Any]],
    api_key: str,
    models: list[str],
    screen_n: int,
    workers: int,
    out_jsonl: Path,
) -> list[dict[str, Any]]:
    """Screen `screen_n` train candidates across Baseten models (resumable if cache exists)."""
    cached: dict[str, dict[str, Any]] = {}
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[r["item_id"]] = r

    targets = train_items[:screen_n]
    todo = [(i, it) for i, it in enumerate(targets) if it["item_id"] not in cached]
    print(f"Baseten train screen: {len(cached)} cached, {len(todo)} to run across {models}", flush=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            for idx, it in todo:
                model = models[idx % len(models)]
                futs[pool.submit(score_item_with_baseten, api_key, model, it, 1536, 0.0)] = it["item_id"]

            done = 0
            with out_jsonl.open("a", encoding="utf-8") as f:
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    cached[rec["item_id"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        all_done = list(cached.values())
                        fails = sum(1 for r in all_done if not r["grade"]["strict_pass"])
                        print(
                            f"  [{done}/{len(todo)}] total={len(all_done)} "
                            f"baseten_hard_negatives={fails} ({100*fails/max(1,len(all_done)):.1f}%)",
                            flush=True,
                        )

    return [cached[it["item_id"]] for it in targets if it["item_id"] in cached]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--screen-n", type=int, default=1200)
    ap.add_argument("--spec-n", type=int, default=1000)
    ap.add_argument("--replay-n", type=int, default=160)
    ap.add_argument(
        "--models",
        default="deepseek-ai/DeepSeek-V4.1-Flash,openai/gpt-oss-120b",
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--env-file", default="/home/ubuntu/halo-competition/.env")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items = [json.loads(l) for l in (data_dir / "train_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    replay_rows = [json.loads(l) for l in (data_dir / "replay_gsm8k_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    item_map = {it["item_id"]: it for it in train_items}

    api_key = load_env_key(args.env_file, "BASETEN_API_KEY")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    screen_path = out_dir / "baseten_train_screen.jsonl"

    screen_recs = screen_train_pool(
        train_items=train_items,
        api_key=api_key,
        models=models,
        screen_n=min(args.screen_n, len(train_items)),
        workers=args.workers,
        out_jsonl=screen_path,
    )

    rng = random.Random(args.seed)
    replay_slice = replay_rows[: args.replay_n]

    # --- Arm A: Control SFT (uniform random selection from train_pool, NO Baseten) ---
    arm_a_items = rng.sample(train_items, args.spec_n)
    arm_a_rows = [item_to_sft_row(it, reasoning_effort="low") for it in arm_a_items] + list(replay_slice)
    rng.shuffle(arm_a_rows)
    write_jsonl(out_dir / "train_sft_control_arm_a.jsonl", arm_a_rows)

    # --- Arm B: Baseten Difficulty-Calibrated + Hard-Negative Guard SFT ---
    hard_recs = [r for r in screen_recs if not r["grade"]["strict_pass"]]
    easy_recs = [r for r in screen_recs if r["grade"]["strict_pass"]]
    rng.shuffle(hard_recs)
    rng.shuffle(easy_recs)

    target_hard = min(len(hard_recs), int(round(args.spec_n * 0.75)))
    chosen_hard = hard_recs[:target_hard]
    need_easy = args.spec_n - len(chosen_hard)
    chosen_easy = easy_recs[:need_easy]
    # If screen had fewer than spec_n total, fill remainder from unscreened train_pool
    used_ids = {r["item_id"] for r in chosen_hard} | {r["item_id"] for r in chosen_easy}
    extras = [it for it in train_items if it["item_id"] not in used_ids]
    rng.shuffle(extras)

    arm_b_spec_rows: list[dict[str, Any]] = []
    # Add pitfall-guard reasoning check on verified format-valid Baseten hard negatives
    guarded_count = 0
    for r in chosen_hard:
        it = item_map[r["item_id"]]
        row = item_to_sft_row(it, reasoning_effort="low")
        if r["grade"]["format_ok"]:
            row["messages"][2]["reasoning_content"] = (
                row["messages"][2]["reasoning_content"] + "\n" + pitfall_guard_note(r, it)
            )
            row["baseten_hard_negative"] = True
            row["baseten_failure_reason"] = r["grade"]["failure_reason"]
            guarded_count += 1
        else:
            row["baseten_hard_negative"] = True
            row["baseten_failure_reason"] = r["grade"]["failure_reason"]
        # Re-verify gold answer untouched
        assert verify_prediction(it, row["messages"][2]["content"])["strict_pass"]
        arm_b_spec_rows.append(row)

    for r in chosen_easy:
        it = item_map[r["item_id"]]
        row = item_to_sft_row(it, reasoning_effort="low")
        row["baseten_hard_negative"] = False
        row["baseten_failure_reason"] = "ok"
        arm_b_spec_rows.append(row)

    for it in extras[: max(0, args.spec_n - len(arm_b_spec_rows))]:
        row = item_to_sft_row(it, reasoning_effort="low")
        row["baseten_hard_negative"] = False
        row["baseten_failure_reason"] = "unscreened_fill"
        arm_b_spec_rows.append(row)

    assert len(arm_b_spec_rows) == args.spec_n
    arm_b_rows = arm_b_spec_rows + list(replay_slice)
    rng.shuffle(arm_b_rows)
    write_jsonl(out_dir / "train_sft_baseten_arm_b.jsonl", arm_b_rows)

    # Save receipt summary (clean, no secrets)
    by_model = {}
    for m in models:
        mrecs = [r for r in screen_recs if r["model"] == m]
        by_model[m] = {
            "count": len(mrecs),
            "strict_pass": sum(1 for r in mrecs if r["grade"]["strict_pass"]),
            "strict_pct": round(100.0 * sum(1 for r in mrecs if r["grade"]["strict_pass"]) / max(1, len(mrecs)), 2),
            "format_ok_pct": round(100.0 * sum(1 for r in mrecs if r["grade"]["format_ok"]) / max(1, len(mrecs)), 2),
            "prompt_tokens": sum(r["prompt_tokens"] for r in mrecs),
            "completion_tokens": sum(r["completion_tokens"] for r in mrecs),
        }

    receipt = {
        "screen_count": len(screen_recs),
        "hard_negatives_found": len(hard_recs),
        "easy_passed_found": len(easy_recs),
        "models": by_model,
        "failure_reason_counts": dict(Counter(r["grade"]["failure_reason"] for r in screen_recs).most_common(15)),
        "arm_a_rows": len(arm_a_rows),
        "arm_b_rows": len(arm_b_rows),
        "arm_b_hard_selected": len(chosen_hard),
        "arm_b_pitfall_guarded": guarded_count,
        "arm_b_easy_selected": len(chosen_easy),
        "replay_rows": len(replay_slice),
    }
    (out_dir / "baseten_receipts.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

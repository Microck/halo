"""Build matched Control (Arm A) vs Baseten-Augmented Contrastive (Arm B) SFT corpora for SpecCode-RFC.

Uses Baseten Model APIs (`deepseek-ai/DeepSeek-V4.1-Flash` + `openai/gpt-oss-120b`) to:
1. Screen the frozen `train_pool` (NEVER dev/test/fresh/swap!) by synthesizing Python
   validators and executing our 24-test adversarial sandbox harness against every Baseten output.
2. Harvest verified hard-negative engineering failure modes (e.g. `bool`-as-`int`, `suboptimal_cost`,
   `post_patch_violation`, `vacuous_cond_null_then`, `conflict_fields_mismatch`, `mutated_input`).
3. Build TWO strictly matched training sets (exact same `spec_n` + `replay_n` total row count,
   identical Halo LoRA config, steps, batch size, and learning rate):
   - Arm A (`train_sft_control_arm_a.jsonl`): uniform random SpecCode train rows + GSM8K replay.
   - Arm B (`train_sft_baseten_arm_b.jsonl`): Baseten difficulty-calibrated hard rows +
     Baseten-derived failure-taxonomy pre-flight guard notes in `reasoning_content` + identical GSM8K replay.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.baseten_screen import call_baseten_chat, load_env_key
from ft_meta.speccode import (
    build_reference_python_code,
    format_speccode_prompt,
    speccode_item_to_sft_row,
    verify_speccode_prediction,
)
from ft_meta.speccode_eval import SPECCODE_SYSTEM


def bug_guard_note(baseten_rec: dict[str, Any]) -> str:
    """Turn a verified Baseten sandbox failure into a concise pre-flight engineering checklist note."""
    reason = baseten_rec["grade"]["failure_reason"]
    if "bool_for_int" in reason or "int_for_bool" in reason or "bad_type" in reason:
        return (
            "6. Baseten-surfaced defect guard (type safety): verify `_is_int(v)` explicitly excludes "
            "`bool`, check `type(v) is type(cur_v)` when comparing `1` vs `True` (so `True` is always "
            "patched to a real `int` instead of treated as a no-op), and validate every field type."
        )
    if "suboptimal_cost" in reason or "wrong_reported_cost" in reason:
        return (
            "6. Baseten-surfaced defect guard (optimality): do NOT use a greedy single-field repair; "
            "run exact branch-and-bound over unary-filtered candidate domains (including coupled linear "
            "and conditional boundary values) to guarantee exact `min_cost`."
        )
    if "post_patch_violation" in reason or "empty_patch" in reason:
        return (
            "6. Baseten-surfaced defect guard (coupled invariants): after constructing candidate "
            "patches, re-check EVERY active rule (including `cond_*` and `linear_lte`) on a deep copy "
            "of the patched config before accepting."
        )
    if "vacuous_cond" in reason or "missing_fields" in reason:
        return (
            "6. Baseten-surfaced defect guard (missing evidence): treat `None`, missing keys, and "
            "case-insensitive `'UNVERIFIED'` as missing, EXCEPT skip `then_path` when a conditional "
            "rule's `if_path` is known and not equal to `if_value`."
        )
    if "conflict" in reason or "amend_" in reason:
        return (
            "6. Baseten-surfaced defect guard (amendments & conflicts): enforce half-open "
            "`effective_from <= eval_date < effective_until` and wildcard scope matching, respect "
            "`override` vs `additive_conflict` mode, and check unary satisfiability before config eval."
        )
    return (
        "6. Baseten-surfaced defect guard: ensure self-contained Python syntax, zero input mutation "
        "(`copy.deepcopy`), exact strict-vs-closed bounds, and full 24-case compliance."
    )


def score_speccode_with_baseten(
    api_key: str,
    model: str,
    item: dict[str, Any],
    max_tokens: int = 8192,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SPECCODE_SYSTEM},
        {"role": "user", "content": format_speccode_prompt(item)},
    ]
    extra: dict[str, Any] = {}
    if "DeepSeek" in model:
        extra["chat_template_kwargs"] = {"thinking": False}
    else:
        extra["reasoning_effort"] = "low"
    resp = call_baseten_chat(api_key, model, messages, max_tokens=max_tokens, temperature=0.0, extra_body=extra)
    choice = resp["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    grade = verify_speccode_prediction(item, content, timeout_s=4.0)
    usage = resp.get("usage", {})
    return {
        "item_id": item["item_id"],
        "family_id": item["family_id"],
        "waiver_mode": item["profile"]["waiver_mode"],
        "model": model,
        "request_id": resp.get("id"),
        "latency_s": resp.get("_latency_s"),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "grade": grade,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--screen-n", type=int, default=900)
    ap.add_argument("--spec-n", type=int, default=800)
    ap.add_argument("--replay-n", type=int, default=320)
    ap.add_argument("--replay-jsonl", default="")
    ap.add_argument("--models", default="deepseek-ai/DeepSeek-V4.1-Flash,openai/gpt-oss-120b")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--env-file", default="/home/ubuntu/halo-competition/.env")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items = [json.loads(l) for l in (data_dir / "train_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    replay_src = Path(args.replay_jsonl) if args.replay_jsonl else (data_dir / "replay_gsm8k_train.jsonl")
    replay_rows = [json.loads(l) for l in replay_src.read_text(encoding="utf-8").splitlines() if l.strip()]
    item_map = {it["item_id"]: it for it in train_items}

    api_key = load_env_key(args.env_file, "BASETEN_API_KEY")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    screen_path = out_dir / "baseten_train_screen.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if screen_path.is_file():
        for line in screen_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[r["item_id"]] = r

    targets = train_items[: min(args.screen_n, len(train_items))]
    todo = [(i, it) for i, it in enumerate(targets) if it["item_id"] not in cached]
    print(f"Baseten SpecCode train screen: {len(cached)} cached, {len(todo)} to run across {models}", flush=True)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for idx, it in todo:
                model = models[idx % len(models)]
                futs[pool.submit(score_speccode_with_baseten, api_key, model, it, 8192)] = it["item_id"]

            done = 0
            errors = 0
            with screen_path.open("a", encoding="utf-8") as f:
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        errors += 1
                        print(f"  WARN Baseten call error ({errors}): {exc}", flush=True)
                        continue
                    cached[rec["item_id"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        all_done = list(cached.values())
                        fails = sum(1 for r in all_done if not r["grade"]["strict_pass"])
                        fmt = sum(1 for r in all_done if r["grade"]["format_ok"])
                        print(
                            f"  [{done}/{len(todo)}] screened={len(all_done)} "
                            f"hard_neg={fails} ({100*fails/max(1,len(all_done)):.1f}%) "
                            f"fmt_ok={100*fmt/max(1,len(all_done)):.1f}%",
                            flush=True,
                        )

    screen_recs = [cached[it["item_id"]] for it in targets if it["item_id"] in cached]
    rng = random.Random(args.seed)
    replay_slice = replay_rows[: args.replay_n]

    # --- Arm A: Control SFT (uniform random train rows, NO Baseten) ---
    arm_a_items = rng.sample(train_items, args.spec_n)
    arm_a_rows = [speccode_item_to_sft_row(it, reasoning_effort="low") for it in arm_a_items] + list(replay_slice)
    rng.shuffle(arm_a_rows)

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train_sft_control_arm_a.jsonl", arm_a_rows)

    # --- Arm B: Baseten Difficulty-Calibrated + Hard-Negative Defect-Guard SFT ---
    hard_recs = [r for r in screen_recs if not r["grade"]["strict_pass"]]
    easy_recs = [r for r in screen_recs if r["grade"]["strict_pass"]]
    rng.shuffle(hard_recs)
    rng.shuffle(easy_recs)

    target_hard = min(len(hard_recs), int(round(args.spec_n * 0.75)))
    chosen_hard = hard_recs[:target_hard]
    chosen_easy = easy_recs[: args.spec_n - len(chosen_hard)]
    used = {r["item_id"] for r in chosen_hard} | {r["item_id"] for r in chosen_easy}
    extras = [it for it in train_items if it["item_id"] not in used]
    rng.shuffle(extras)

    arm_b_spec: list[dict[str, Any]] = []
    guarded = 0
    for r in chosen_hard:
        it = item_map[r["item_id"]]
        row = speccode_item_to_sft_row(it, reasoning_effort="low")
        row["messages"][2]["reasoning_content"] = row["messages"][2]["reasoning_content"] + "\n" + bug_guard_note(r)
        row["baseten_hard_negative"] = True
        row["baseten_failure_reason"] = r["grade"]["failure_reason"]
        guarded += 1
        arm_b_spec.append(row)

    for r in chosen_easy:
        it = item_map[r["item_id"]]
        row = speccode_item_to_sft_row(it, reasoning_effort="low")
        row["baseten_hard_negative"] = False
        row["baseten_failure_reason"] = "ok"
        arm_b_spec.append(row)

    for it in extras[: max(0, args.spec_n - len(arm_b_spec))]:
        row = speccode_item_to_sft_row(it, reasoning_effort="low")
        row["baseten_hard_negative"] = False
        row["baseten_failure_reason"] = "unscreened_fill"
        arm_b_spec.append(row)

    assert len(arm_b_spec) == args.spec_n
    arm_b_rows = arm_b_spec + list(replay_slice)
    rng.shuffle(arm_b_rows)
    write_jsonl(out_dir / "train_sft_baseten_arm_b.jsonl", arm_b_rows)

    by_model = {}
    for m in models:
        mr = [r for r in screen_recs if r["model"] == m]
        by_model[m] = {
            "count": len(mr),
            "strict_pass": sum(1 for r in mr if r["grade"]["strict_pass"]),
            "strict_pct": round(100.0 * sum(1 for r in mr if r["grade"]["strict_pass"]) / max(1, len(mr)), 2),
            "format_ok_pct": round(100.0 * sum(1 for r in mr if r["grade"]["format_ok"]) / max(1, len(mr)), 2),
            "prompt_tokens": sum(r["prompt_tokens"] for r in mr),
            "completion_tokens": sum(r["completion_tokens"] for r in mr),
        }

    receipt = {
        "screen_count": len(screen_recs),
        "hard_negatives_found": len(hard_recs),
        "easy_passed_found": len(easy_recs),
        "models": by_model,
        "top_failure_reasons": dict(Counter(r["grade"]["failure_reason"] for r in screen_recs).most_common(15)),
        "arm_a_rows": len(arm_a_rows),
        "arm_b_rows": len(arm_b_rows),
        "arm_b_hard_selected": len(chosen_hard),
        "arm_b_defect_guarded": guarded,
        "arm_b_easy_selected": len(chosen_easy),
        "replay_rows": len(replay_slice),
    }
    (out_dir / "baseten_receipts.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

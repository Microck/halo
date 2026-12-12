"""Standalone paired vLLM evaluator for SpecPatch (base vs LoRA adapter in one engine).

Runs inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1x H200/B200 with
`meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) and
`jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`.

Evaluates SpecPatch splits (`dev`, `test`, `fresh`, `swap`) and general capability
controls (`control_gsm8k`, `control_mmlu`) under identical decoding across 3 seeds,
and computes paired per-item bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.controls import grade_gsm8k, grade_mmlu
from ft_meta.engine import verify_prediction
from ft_meta.generator import SYSTEM_PROMPT, format_user_prompt


BASE_MODEL_ID = "meta-models/Muse-Glimmer-30B"
BASE_MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def split_muse_channels(raw_text: str) -> tuple[str, str]:
    """Split Muse Glimmer raw completion into (reasoning_content, final_user_content).

    Muse Glimmer emits:
      to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>
    or directly:
      to=user<|message|>...<|eot|>
    """
    if not raw_text:
        return "", ""
    # Find the final `to=user<|message|>` segment if present
    user_marker = "to=user<|message|>"
    idx = raw_text.rfind(user_marker)
    if idx != -1:
        reasoning = raw_text[:idx]
        answer = raw_text[idx + len(user_marker):]
        # Clean channel delimiters
        reasoning = re.sub(r"^.*?to=self<\|message\|>", "", reasoning, flags=re.S)
        reasoning = reasoning.replace("<|eom|>", "").replace("<|start|>assistant", "").strip()
        answer = answer.split("<|eot|>")[0].split("<|end_of_text|>")[0].strip()
        return reasoning, answer
    # If model never closed to=self (e.g. hit max_tokens), keep empty answer
    if "to=self<|message|>" in raw_text:
        reasoning = raw_text.split("to=self<|message|>", 1)[1].split("<|eom|>")[0].strip()
        return reasoning, ""
    # Fallback: strip special tokens
    cleaned = raw_text.split("<|eot|>")[0].split("<|end_of_text|>")[0].strip()
    return "", cleaned


def render_muse_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    reasoning_effort: str = "low",
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )


def paired_bootstrap_ci(
    base_scores: list[float],
    tuned_scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired mean difference (tuned - base) in percentage points + 95% bootstrap CI."""
    assert len(base_scores) == len(tuned_scores) and len(base_scores) > 0
    n = len(base_scores)
    diffs = [(t - b) * 100.0 for b, t in zip(base_scores, tuned_scores)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "base_pct": round(100.0 * sum(base_scores) / n, 2),
        "tuned_pct": round(100.0 * sum(tuned_scores) / n, 2),
        "delta_pp": round(mean_diff, 2),
        "ci95_low_pp": round(lo, 2),
        "ci95_high_pp": round(hi, 2),
        "n_items": n,
    }


def summarize_specpatch_predictions(
    items: list[dict[str, Any]],
    preds_by_seed: dict[int, list[dict[str, Any]]],
    is_swap: bool = False,
) -> dict[str, Any]:
    seeds = sorted(preds_by_seed.keys())
    per_seed = {}
    item_means: list[float] = []
    n = len(items)

    # Aggregate per-seed stats
    fail_counter: Counter[str] = Counter()
    total_gen_tokens = 0
    total_truncated = 0

    for sd in seeds:
        recs = preds_by_seed[sd]
        assert len(recs) == n
        sp = sum(1 for r in recs if r["grade"]["strict_pass"])
        fmt = sum(1 for r in recs if r["grade"]["format_ok"])
        act = sum(1 for r in recs if r["grade"]["active_exact"])
        vrd = sum(1 for r in recs if r["grade"]["verdict_exact"])
        trg = sum(1 for r in recs if r["grade"]["triggered_exact"])
        ptc = sum(1 for r in recs if r["grade"]["patch_ok"])
        for r in recs:
            fail_counter[r["grade"]["failure_reason"]] += 1
            total_gen_tokens += r.get("completion_tokens", 0)
            if r.get("finish_reason") == "length":
                total_truncated += 1
        entry: dict[str, Any] = {
            "strict_pass": sp,
            "strict_pct": round(100.0 * sp / max(1, n), 2),
            "format_ok_pct": round(100.0 * fmt / max(1, n), 2),
            "active_exact_pct": round(100.0 * act / max(1, n), 2),
            "verdict_exact_pct": round(100.0 * vrd / max(1, n), 2),
            "triggered_exact_pct": round(100.0 * trg / max(1, n), 2),
            "patch_ok_pct": round(100.0 * ptc / max(1, n), 2),
        }
        if is_swap:
            both = 0
            n_pairs = n // 2
            for i in range(0, n, 2):
                if recs[i]["grade"]["strict_pass"] and recs[i + 1]["grade"]["strict_pass"]:
                    both += 1
            entry["swap_both_pass"] = both
            entry["swap_both_pct"] = round(100.0 * both / max(1, n_pairs), 2)
        per_seed[str(sd)] = entry

    # Per-item mean across seeds (or per-pair mean for swap)
    if is_swap:
        n_pairs = n // 2
        for p in range(n_pairs):
            score = sum(
                1.0
                for sd in seeds
                if preds_by_seed[sd][2 * p]["grade"]["strict_pass"]
                and preds_by_seed[sd][2 * p + 1]["grade"]["strict_pass"]
            ) / len(seeds)
            item_means.append(score)
    else:
        for i in range(n):
            score = sum(
                1.0 for sd in seeds if preds_by_seed[sd][i]["grade"]["strict_pass"]
            ) / len(seeds)
            item_means.append(score)

    # Breakdown by verdict and by precedence rule
    by_verdict: dict[str, list[float]] = {}
    by_rule: dict[str, list[float]] = {}
    for i, it in enumerate(items):
        v = it["gold"]["verdict"]
        r_name = it["precedence_rule"]
        sc = sum(1.0 for sd in seeds if preds_by_seed[sd][i]["grade"]["strict_pass"]) / len(seeds)
        by_verdict.setdefault(v, []).append(sc)
        by_rule.setdefault(r_name, []).append(sc)

    total_calls = n * len(seeds)
    return {
        "n_items": n,
        "seeds": seeds,
        "mean_strict_pct": round(
            sum(per_seed[str(sd)]["strict_pct"] for sd in seeds) / len(seeds), 2
        ),
        "mean_format_ok_pct": round(
            sum(per_seed[str(sd)]["format_ok_pct"] for sd in seeds) / len(seeds), 2
        ),
        "mean_active_exact_pct": round(
            sum(per_seed[str(sd)]["active_exact_pct"] for sd in seeds) / len(seeds), 2
        ),
        "mean_verdict_exact_pct": round(
            sum(per_seed[str(sd)]["verdict_exact_pct"] for sd in seeds) / len(seeds), 2
        ),
        "mean_patch_ok_pct": round(
            sum(per_seed[str(sd)]["patch_ok_pct"] for sd in seeds) / len(seeds), 2
        ),
        "swap_both_mean_pct": (
            round(sum(per_seed[str(sd)]["swap_both_pct"] for sd in seeds) / len(seeds), 2)
            if is_swap
            else None
        ),
        "avg_completion_tokens": round(total_gen_tokens / max(1, total_calls), 1),
        "truncated_count": total_truncated,
        "by_verdict_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_verdict.items())},
        "by_precedence_rule_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_rule.items())},
        "top_failure_reasons": dict(fail_counter.most_common(12)),
        "per_seed": per_seed,
        "_item_means": item_means,
    }


def run_vllm_eval(
    manifests: dict[str, Path],
    out_dir: Path,
    chat_template_path: Path,
    adapter_paths: dict[str, str] | None = None,
    arms: list[str] | None = None,
    seeds: list[int] | None = None,
    reasoning_effort: str = "low",
    temperature: float = 0.15,
    top_p: float = 0.95,
    max_tokens: int = 3072,
    max_model_len: int = 10240,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
    model_path: str = BASE_MODEL_ID,
    model_revision: str = BASE_MODEL_REV,
) -> dict[str, Any]:
    """Run paired evaluation of base and any LoRA adapters in ONE vLLM engine."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    seeds = seeds or [42, 101, 2026]
    adapter_paths = adapter_paths or {}
    arms = arms or (["base"] + list(adapter_paths.keys()))
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    template_text = chat_template_path.read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=model_revision, trust_remote_code=True)
    tokenizer.chat_template = template_text

    enable_lora = any(a != "base" for a in arms)
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "revision": model_revision,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
        "disable_log_stats": True,
    }
    if enable_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = max_lora_rank
        llm_kwargs["max_loras"] = max(1, len(adapter_paths))

    print(f"Loading vLLM engine: model={model_path} rev={model_revision} enable_lora={enable_lora}", flush=True)
    llm = LLM(**llm_kwargs)
    load_sec = round(time.time() - t_start, 2)
    print(f"vLLM loaded in {load_sec}s", flush=True)

    lora_requests: dict[str, LoRARequest | None] = {"base": None}
    for idx, (arm_name, apath) in enumerate(adapter_paths.items(), start=1):
        lora_requests[arm_name] = LoRARequest(arm_name, idx, apath)

    report: dict[str, Any] = {
        "base_model": model_path,
        "base_revision": model_revision,
        "chat_template": str(chat_template_path),
        "reasoning_effort": reasoning_effort,
        "decoding": {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seeds": seeds,
        },
        "arms": arms,
        "vllm_load_seconds": load_sec,
        "splits": {},
        "paired_comparisons": {},
    }

    stop_strings = ["<|eot|>", "<|end_of_text|>"]

    for split_name, mpath in manifests.items():
        items = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        is_gsm8k = split_name.startswith("control_gsm8k")
        is_mmlu = split_name.startswith("control_mmlu")
        is_swap = split_name == "swap"

        # Pre-render exact identical prompts for every arm
        prompts = []
        for it in items:
            if is_gsm8k or is_mmlu:
                msgs = it["messages"]
            else:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_user_prompt(it)},
                ]
            prompts.append(render_muse_prompt(tokenizer, msgs, reasoning_effort=reasoning_effort))

        # Use single seed 42 for general controls if desired, or all seeds
        split_seeds = [seeds[0]] if (is_gsm8k or is_mmlu) else seeds
        split_max_tokens = 1024 if is_gsm8k else (512 if is_mmlu else max_tokens)

        split_arm_results: dict[str, Any] = {}
        arm_item_means: dict[str, list[float]] = {}

        for arm in arms:
            lreq = lora_requests[arm]
            preds_by_seed: dict[int, list[dict[str, Any]]] = {}
            t_arm = time.time()
            for sd in split_seeds:
                sp = SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=split_max_tokens,
                    seed=sd,
                    stop=stop_strings,
                    skip_special_tokens=False,
                )
                outs = llm.generate(prompts, sp, lora_request=lreq)
                recs = []
                for it, out in zip(items, outs):
                    comp = out.outputs[0]
                    raw_text = comp.text
                    reasoning, answer = split_muse_channels(raw_text)
                    n_toks = len(comp.token_ids)
                    if is_gsm8k:
                        ok = grade_gsm8k(answer or raw_text, it["gold_answer"])
                        recs.append({
                            "item_id": it["item_id"],
                            "seed": sd,
                            "correct": ok,
                            "answer": answer[:400],
                            "reasoning_chars": len(reasoning),
                            "completion_tokens": n_toks,
                            "finish_reason": comp.finish_reason,
                        })
                    elif is_mmlu:
                        ok = grade_mmlu(answer or raw_text, it["gold_letter"])
                        recs.append({
                            "item_id": it["item_id"],
                            "seed": sd,
                            "correct": ok,
                            "answer": answer[:200],
                            "reasoning_chars": len(reasoning),
                            "completion_tokens": n_toks,
                            "finish_reason": comp.finish_reason,
                        })
                    else:
                        grade = verify_prediction(it, answer)
                        recs.append({
                            "item_id": it["item_id"],
                            "seed": sd,
                            "grade": grade,
                            "answer": answer,
                            "reasoning_chars": len(reasoning),
                            "completion_tokens": n_toks,
                            "finish_reason": comp.finish_reason,
                        })
                preds_by_seed[sd] = recs

            elapsed_arm = round(time.time() - t_arm, 2)
            # Save per-arm raw predictions
            pred_file = out_dir / f"preds_{split_name}_{arm}.jsonl"
            with pred_file.open("w", encoding="utf-8") as f:
                for sd in split_seeds:
                    for r in preds_by_seed[sd]:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

            if is_gsm8k or is_mmlu:
                sd0 = split_seeds[0]
                recs0 = preds_by_seed[sd0]
                acc = round(100.0 * sum(1 for r in recs0 if r["correct"]) / max(1, len(recs0)), 2)
                summary = {
                    "n_items": len(recs0),
                    "seed": sd0,
                    "accuracy_pct": acc,
                    "correct": sum(1 for r in recs0 if r["correct"]),
                    "avg_completion_tokens": round(
                        sum(r["completion_tokens"] for r in recs0) / max(1, len(recs0)), 1
                    ),
                    "elapsed_seconds": elapsed_arm,
                }
                split_arm_results[arm] = summary
                arm_item_means[arm] = [1.0 if r["correct"] else 0.0 for r in recs0]
                print(f"[{split_name}][{arm}] acc={acc:.2f}% ({summary['correct']}/{len(recs0)}) in {elapsed_arm}s", flush=True)
            else:
                summary = summarize_specpatch_predictions(items, preds_by_seed, is_swap=is_swap)
                item_means = summary.pop("_item_means")
                summary["elapsed_seconds"] = elapsed_arm
                split_arm_results[arm] = summary
                arm_item_means[arm] = item_means
                extra = f" swap_both={summary['swap_both_mean_pct']:.2f}%" if is_swap else ""
                print(
                    f"[{split_name}][{arm}] strict={summary['mean_strict_pct']:.2f}% "
                    f"fmt={summary['mean_format_ok_pct']:.2f}% "
                    f"active={summary['mean_active_exact_pct']:.2f}% "
                    f"verdict={summary['mean_verdict_exact_pct']:.2f}%{extra} ({elapsed_arm}s)",
                    flush=True,
                )

        report["splits"][split_name] = split_arm_results
        if "base" in arm_item_means:
            comps = {}
            for arm in arms:
                if arm != "base" and arm in arm_item_means:
                    comps[f"{arm}_vs_base"] = paired_bootstrap_ci(
                        arm_item_means["base"], arm_item_means[arm]
                    )
            if comps:
                report["paired_comparisons"][split_name] = comps

    report["total_seconds"] = round(time.time() - t_start, 2)
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation summary to {summary_path} (total {report['total_seconds']}s)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits", default="dev", help="Comma-separated split names (without .jsonl)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--chat-template",
        default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    )
    ap.add_argument("--adapter", action="append", default=[], help="name=path pairs for LoRA adapters")
    ap.add_argument("--arms", default="", help="Comma-separated arms to evaluate (default: base + adapters)")
    ap.add_argument("--seeds", default="42,101,2026")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--model", default=BASE_MODEL_ID)
    ap.add_argument("--revision", default=BASE_MODEL_REV)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    manifests = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        p = data_dir / f"{s}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing manifest {p}")
        manifests[s] = p

    adapters = {}
    for spec in args.adapter:
        if "=" not in spec:
            raise ValueError(f"Expected --adapter name=path, got {spec}")
        k, v = spec.split("=", 1)
        adapters[k.strip()] = v.strip()

    arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    run_vllm_eval(
        manifests=manifests,
        out_dir=Path(args.out_dir),
        chat_template_path=Path(args.chat_template),
        adapter_paths=adapters,
        arms=arms,
        seeds=seeds,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        max_lora_rank=args.max_lora_rank,
        model_path=args.model,
        model_revision=args.revision,
    )


if __name__ == "__main__":
    main()

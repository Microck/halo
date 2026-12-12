"""Standalone paired vLLM 0.32.0 evaluator for SpecCode-RFC + GSM8K/MMLU controls.

Runs base `meta-models/Muse-Glimmer-30B` and any LoRA adapters inside ONE vLLM engine
under identical prompts, chat template, and decoding settings across 3 seeds, and
computes per-item paired 95% bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.controls import grade_gsm8k, grade_mmlu
from ft_meta.speccode import format_speccode_prompt, verify_speccode_prediction
from ft_meta.vllm_eval import (
    BASE_MODEL_ID,
    BASE_MODEL_REV,
    paired_bootstrap_ci,
    render_muse_prompt,
    split_muse_channels,
)


SPECCODE_SYSTEM = (
    "You are an expert protocol compliance engineer. Write clean, bug-free, "
    "self-contained Python 3 compliance validators and optimal RFC 6902 patchers "
    "using only the Python standard library. Output ONLY one ```python code block."
)


def summarize_speccode_split(
    items: list[dict[str, Any]],
    preds_by_seed: dict[int, list[dict[str, Any]]],
    is_swap: bool = False,
) -> dict[str, Any]:
    seeds = sorted(preds_by_seed.keys())
    n = len(items)
    per_seed = {}
    fail_counter: Counter[str] = Counter()
    total_tokens = 0
    total_trunc = 0

    for sd in seeds:
        recs = preds_by_seed[sd]
        assert len(recs) == n
        sp = sum(1 for r in recs if r["grade"]["strict_pass"])
        fmt = sum(1 for r in recs if r["grade"]["format_ok"])
        avg_pr = sum(r["grade"].get("pass_rate", 0.0) for r in recs) / max(1, n)
        for r in recs:
            fail_counter[r["grade"]["failure_reason"]] += 1
            total_tokens += r.get("completion_tokens", 0)
            if r.get("finish_reason") == "length":
                total_trunc += 1
        entry: dict[str, Any] = {
            "strict_pass": sp,
            "strict_pct": round(100.0 * sp / max(1, n), 2),
            "format_ok_pct": round(100.0 * fmt / max(1, n), 2),
            "mean_unit_test_pass_pct": round(100.0 * avg_pr, 2),
        }
        if is_swap:
            both = sum(
                1 for i in range(0, n, 2)
                if recs[i]["grade"]["strict_pass"] and recs[i + 1]["grade"]["strict_pass"]
            )
            entry["swap_both_pass"] = both
            entry["swap_both_pct"] = round(100.0 * both / max(1, n // 2), 2)
        per_seed[str(sd)] = entry

    item_means: list[float] = []
    if is_swap:
        for p in range(n // 2):
            sc = sum(
                1.0
                for sd in seeds
                if preds_by_seed[sd][2 * p]["grade"]["strict_pass"]
                and preds_by_seed[sd][2 * p + 1]["grade"]["strict_pass"]
            ) / len(seeds)
            item_means.append(sc)
    else:
        for i in range(n):
            sc = sum(1.0 for sd in seeds if preds_by_seed[sd][i]["grade"]["strict_pass"]) / len(seeds)
            item_means.append(sc)

    by_family: dict[str, list[float]] = {}
    by_mode: dict[str, list[float]] = {}
    for i, it in enumerate(items):
        sc = sum(1.0 for sd in seeds if preds_by_seed[sd][i]["grade"]["strict_pass"]) / len(seeds)
        by_family.setdefault(it["family_id"], []).append(sc)
        by_mode.setdefault(it["profile"]["waiver_mode"], []).append(sc)

    total_calls = n * len(seeds)
    return {
        "n_items": n,
        "seeds": seeds,
        "mean_strict_pct": round(sum(per_seed[str(sd)]["strict_pct"] for sd in seeds) / len(seeds), 2),
        "mean_format_ok_pct": round(sum(per_seed[str(sd)]["format_ok_pct"] for sd in seeds) / len(seeds), 2),
        "mean_unit_test_pass_pct": round(
            sum(per_seed[str(sd)]["mean_unit_test_pass_pct"] for sd in seeds) / len(seeds), 2
        ),
        "swap_both_mean_pct": (
            round(sum(per_seed[str(sd)]["swap_both_pct"] for sd in seeds) / len(seeds), 2)
            if is_swap
            else None
        ),
        "avg_completion_tokens": round(total_tokens / max(1, total_calls), 1),
        "truncated_count": total_trunc,
        "by_family_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_family.items())},
        "by_waiver_mode_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_mode.items())},
        "top_failure_reasons": dict(fail_counter.most_common(12)),
        "per_seed": per_seed,
        "_item_means": item_means,
    }


def _resolve_local_or_hf_dir(path_or_repo: str, repo_type: str = "model") -> str:
    """Resolve a local directory or download a Hugging Face repo (`id` or `id@rev`)."""
    p = Path(path_or_repo)
    if p.exists():
        return str(p)
    from huggingface_hub import snapshot_download

    if "@" in path_or_repo:
        repo_id, rev = path_or_repo.split("@", 1)
    else:
        repo_id, rev = path_or_repo, None
    return snapshot_download(repo_id=repo_id, revision=rev, repo_type=repo_type)


def run_speccode_vllm_eval(
    manifests: dict[str, Path],
    out_dir: Path,
    chat_template_path: Path,
    adapter_paths: dict[str, str] | None = None,
    arms: list[str] | None = None,
    seeds: list[int] | None = None,
    reasoning_effort: str = "low",
    temperature: float = 0.15,
    top_p: float = 0.95,
    max_tokens: int = 5120,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
    model_path: str = BASE_MODEL_ID,
    model_revision: str = BASE_MODEL_REV,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    seeds = seeds or [42, 101, 2026]
    adapter_paths = adapter_paths or {}
    arms = arms or (["base"] + list(adapter_paths.keys()))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=model_revision, trust_remote_code=True)
    tokenizer.chat_template = chat_template_path.read_text(encoding="utf-8")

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

    print(f"Loading vLLM engine: {model_path}@{model_revision} enable_lora={enable_lora}", flush=True)
    llm = LLM(**llm_kwargs)
    load_sec = round(time.time() - t0, 2)
    print(f"vLLM loaded in {load_sec}s", flush=True)

    lora_requests: dict[str, LoRARequest | None] = {"base": None}
    for idx, (arm_name, apath) in enumerate(adapter_paths.items(), start=1):
        resolved_dir = _resolve_local_or_hf_dir(apath, repo_type="model")
        lora_requests[arm_name] = LoRARequest(arm_name, idx, resolved_dir)

    report: dict[str, Any] = {
        "benchmark": "SpecCode-RFC",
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

        prompts = []
        for it in items:
            if is_gsm8k or is_mmlu:
                msgs = it["messages"]
            else:
                msgs = [
                    {"role": "system", "content": SPECCODE_SYSTEM},
                    {"role": "user", "content": format_speccode_prompt(it)},
                ]
            prompts.append(render_muse_prompt(tokenizer, msgs, reasoning_effort=reasoning_effort))

        split_seeds = seeds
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
                            "answer": answer[:300],
                            "completion_tokens": n_toks,
                            "finish_reason": comp.finish_reason,
                        })
                    elif is_mmlu:
                        ok = grade_mmlu(answer or raw_text, it["gold_letter"])
                        recs.append({
                            "item_id": it["item_id"],
                            "seed": sd,
                            "correct": ok,
                            "answer": answer[:120],
                            "completion_tokens": n_toks,
                            "finish_reason": comp.finish_reason,
                        })
                    else:
                        grade = verify_speccode_prediction(it, answer)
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
            pred_file = out_dir / f"preds_{split_name}_{arm}.jsonl"
            with pred_file.open("w", encoding="utf-8") as f:
                for sd in split_seeds:
                    for r in preds_by_seed[sd]:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

            if is_gsm8k or is_mmlu:
                per_seed_ctrl = {}
                all_recs = []
                for sd in split_seeds:
                    rs = preds_by_seed[sd]
                    all_recs.extend(rs)
                    c_sd = sum(1 for r in rs if r["correct"])
                    per_seed_ctrl[str(sd)] = {
                        "correct": c_sd,
                        "accuracy_pct": round(100.0 * c_sd / max(1, len(rs)), 2),
                    }
                acc = round(sum(v["accuracy_pct"] for v in per_seed_ctrl.values()) / len(split_seeds), 2)
                summary = {
                    "n_items": len(items),
                    "seeds": split_seeds,
                    "accuracy_pct": acc,
                    "per_seed": per_seed_ctrl,
                    "avg_completion_tokens": round(sum(r["completion_tokens"] for r in all_recs) / max(1, len(all_recs)), 1),
                    "elapsed_seconds": elapsed_arm,
                }
                split_arm_results[arm] = summary
                arm_item_means[arm] = [
                    sum(1.0 for sd in split_seeds if preds_by_seed[sd][i]["correct"]) / len(split_seeds)
                    for i in range(len(items))
                ]
                print(f"[{split_name}][{arm}] acc={acc:.2f}% (seeds={split_seeds}) in {elapsed_arm}s", flush=True)
            else:
                summary = summarize_speccode_split(items, preds_by_seed, is_swap=is_swap)
                item_means = summary.pop("_item_means")
                summary["elapsed_seconds"] = elapsed_arm
                split_arm_results[arm] = summary
                arm_item_means[arm] = item_means
                extra = f" swap_both={summary['swap_both_mean_pct']:.2f}%" if is_swap else ""
                print(
                    f"[{split_name}][{arm}] strict={summary['mean_strict_pct']:.2f}% "
                    f"fmt={summary['mean_format_ok_pct']:.2f}% "
                    f"unit_pass={summary['mean_unit_test_pass_pct']:.2f}% "
                    f"avg_tok={summary['avg_completion_tokens']} trunc={summary['truncated_count']}{extra} ({elapsed_arm}s)",
                    flush=True,
                )

        report["splits"][split_name] = split_arm_results
        comps = {}
        if "base" in arm_item_means:
            for arm in arms:
                if arm != "base" and arm in arm_item_means:
                    comps[f"{arm}_vs_base"] = paired_bootstrap_ci(arm_item_means["base"], arm_item_means[arm])
        non_base = [a for a in arms if a != "base" and a in arm_item_means]
        for i in range(len(non_base)):
            for j in range(i + 1, len(non_base)):
                a0, a1 = non_base[i], non_base[j]
                comps[f"{a1}_vs_{a0}"] = paired_bootstrap_ci(arm_item_means[a0], arm_item_means[a1])
        if comps:
            report["paired_comparisons"][split_name] = comps

    report["total_seconds"] = round(time.time() - t0, 2)
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation summary to {summary_path} (total {report['total_seconds']}s)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--hf-dataset", default="", help="Optional HF dataset repo (`id` or `id@rev`) holding eval JSONLs")
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--arms", default="")
    ap.add_argument("--seeds", default="42,101,2026")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=5120)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--model", default=BASE_MODEL_ID)
    ap.add_argument("--revision", default=BASE_MODEL_REV)
    args = ap.parse_args()

    if args.hf_dataset:
        data_dir = Path(_resolve_local_or_hf_dir(args.hf_dataset, repo_type="dataset"))
    elif args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        raise ValueError("Specify either --data-dir or --hf-dataset")

    manifests = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        p = data_dir / f"{s}.jsonl"
        if not p.is_file():
            alt = data_dir / "eval" / f"{s}.jsonl"
            if alt.is_file():
                p = alt
            else:
                raise FileNotFoundError(f"Missing {p}")
        manifests[s] = p

    adapters = {}
    for spec in args.adapter:
        k, v = spec.split("=", 1)
        adapters[k.strip()] = v.strip()

    arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    run_speccode_vllm_eval(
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

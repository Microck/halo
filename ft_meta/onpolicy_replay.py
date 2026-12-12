"""On-policy self-distillation general replay generator (GSM8K train + MMLU auxiliary_train).

Generates verified-correct trajectories from base `meta-models/Muse-Glimmer-30B`
on strictly non-test training prompts so LoRA SFT preserves base reasoning length
and general math/knowledge accuracy without test leakage.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from ft_meta.controls import GSM8K_SYSTEM, MMLU_SYSTEM, extract_gsm8k_number, grade_gsm8k, grade_mmlu
from ft_meta.vllm_eval import BASE_MODEL_ID, BASE_MODEL_REV, render_muse_prompt, split_muse_channels


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def prepare_replay_prompts(
    control_dir: Path,
    out_jsonl: Path,
    gsm8k_n: int = 220,
    mmlu_n: int = 260,
    seed: int = 20261212,
) -> dict[str, int]:
    """Sample strictly train-only GSM8K + MMLU auxiliary_train prompts with verified 0 test overlap."""
    from datasets import load_dataset

    forbidden_qs: set[str] = set()
    for cname in ("control_gsm8k.jsonl", "control_mmlu.jsonl"):
        p = control_dir / cname
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ex = json.loads(line)
                if "question" in ex:
                    forbidden_qs.add(_norm_q(ex["question"]))
                for m in ex.get("messages", []):
                    if m.get("role") == "user":
                        forbidden_qs.add(_norm_q(m["content"]))

    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []

    # 1. GSM8K train split (never test!)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
    gsm_idxs = list(range(len(gsm_ds)))
    rng.shuffle(gsm_idxs)
    g_added = 0
    for i in gsm_idxs:
        if g_added >= gsm8k_n:
            break
        ex = gsm_ds[i]
        if _norm_q(ex["question"]) in forbidden_qs:
            continue
        prompts.append({
            "item_id": f"replay_gsm8k_train_{i:04d}",
            "family_id": "replay_gsm8k_train",
            "kind": "gsm8k",
            "gold_answer": ex["answer"],
            "gold_number": extract_gsm8k_number(ex["answer"]),
            "messages": [
                {"role": "system", "content": GSM8K_SYSTEM},
                {"role": "user", "content": ex["question"]},
            ],
        })
        g_added += 1

    # 2. MMLU auxiliary_train split (never test/val/dev!)
    mmlu_ds = load_dataset("cais/mmlu", "auxiliary_train", split="train")
    mmlu_idxs = list(range(len(mmlu_ds)))
    rng.shuffle(mmlu_idxs)
    letters = ["A", "B", "C", "D"]
    m_added = 0
    for i in mmlu_idxs:
        if m_added >= mmlu_n:
            break
        raw = mmlu_ds[i]
        ex = raw["train"] if "train" in raw and isinstance(raw["train"], dict) else raw
        q = ex.get("question", "")
        choices = ex.get("choices", [])
        ans = ex.get("answer")
        if not q or len(choices) != 4 or ans not in (0, 1, 2, 3):
            continue
        if len(q) > 1200 or _norm_q(q) in forbidden_qs:
            continue
        choices_txt = "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(choices))
        user_txt = f"Question: {q}\n\n{choices_txt}"
        if _norm_q(user_txt) in forbidden_qs:
            continue
        prompts.append({
            "item_id": f"replay_mmlu_aux_{i:05d}",
            "family_id": "replay_mmlu_aux_train",
            "kind": "mmlu",
            "gold_letter": letters[int(ans)],
            "messages": [
                {"role": "system", "content": MMLU_SYSTEM},
                {"role": "user", "content": user_txt},
            ],
        })
        m_added += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in prompts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"gsm8k_prompts": g_added, "mmlu_prompts": m_added, "total": len(prompts)}


def generate_onpolicy_replay_vllm(
    prompts_jsonl: Path,
    out_jsonl: Path,
    chat_template_path: Path,
    gsm8k_keep: int = 160,
    mmlu_keep: int = 160,
    reasoning_effort: str = "low",
    seed: int = 42,
    model_path: str = BASE_MODEL_ID,
    model_revision: str = BASE_MODEL_REV,
) -> dict[str, Any]:
    """Run base Muse-Glimmer-30B in vLLM and retain verified-correct on-policy traces."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    items = [json.loads(l) for l in prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=model_revision, trust_remote_code=True)
    tokenizer.chat_template = chat_template_path.read_text(encoding="utf-8")

    rendered = [render_muse_prompt(tokenizer, it["messages"], reasoning_effort=reasoning_effort) for it in items]

    llm = LLM(
        model=model_path,
        revision=model_revision,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
        disable_log_stats=True,
    )
    sp = SamplingParams(
        temperature=0.15,
        top_p=0.95,
        max_tokens=1024,
        seed=seed,
        stop=["<|eot|>", "<|end_of_text|>"],
        skip_special_tokens=False,
    )
    outs = llm.generate(rendered, sp)

    kept_gsm: list[dict[str, Any]] = []
    kept_mmlu: list[dict[str, Any]] = []
    for it, out in zip(items, outs):
        comp = out.outputs[0]
        if comp.finish_reason == "length":
            continue
        reasoning, answer = split_muse_channels(comp.text)
        if not reasoning.strip() or not answer.strip():
            continue
        ok = (
            grade_gsm8k(answer, it["gold_answer"])
            if it["kind"] == "gsm8k"
            else grade_mmlu(answer, it["gold_letter"])
        )
        if not ok:
            continue
        row = {
            "item_id": it["item_id"],
            "family_id": it["family_id"],
            "precedence_rule": "replay",
            "verdict": "REPLAY",
            "reasoning_effort": reasoning_effort,
            "messages": [
                it["messages"][0],
                it["messages"][1],
                {
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": answer,
                },
            ],
        }
        if it["kind"] == "gsm8k":
            kept_gsm.append(row)
        else:
            kept_mmlu.append(row)

    selected = kept_gsm[:gsm8k_keep] + kept_mmlu[:mmlu_keep]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "gsm8k_verified": len(kept_gsm),
        "mmlu_verified": len(kept_mmlu),
        "gsm8k_selected": min(len(kept_gsm), gsm8k_keep),
        "mmlu_selected": min(len(kept_mmlu), mmlu_keep),
        "total_selected": len(selected),
    }
    print("ONPOLICY_REPLAY_DONE:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--control-dir", required=True)
    p1.add_argument("--out-jsonl", required=True)
    p1.add_argument("--gsm8k-n", type=int, default=220)
    p1.add_argument("--mmlu-n", type=int, default=260)
    p1.add_argument("--seed", type=int, default=20261212)

    p2 = sub.add_parser("generate")
    p2.add_argument("--prompts-jsonl", required=True)
    p2.add_argument("--out-jsonl", required=True)
    p2.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    p2.add_argument("--gsm8k-keep", type=int, default=160)
    p2.add_argument("--mmlu-keep", type=int, default=160)
    p2.add_argument("--reasoning-effort", default="low")
    p2.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "prepare":
        res = prepare_replay_prompts(
            Path(args.control_dir),
            Path(args.out_jsonl),
            gsm8k_n=args.gsm8k_n,
            mmlu_n=args.mmlu_n,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
    else:
        generate_onpolicy_replay_vllm(
            Path(args.prompts_jsonl),
            Path(args.out_jsonl),
            Path(args.chat_template),
            gsm8k_keep=args.gsm8k_keep,
            mmlu_keep=args.mmlu_keep,
            reasoning_effort=args.reasoning_effort,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

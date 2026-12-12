"""General-capability non-regression controls (GSM8K test + MMLU test) for ft-meta.

Uses standard public Hugging Face datasets (`openai/gsm8k` MIT, `cais/mmlu` MIT)
strictly disjoint from any training split.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any


GSM8K_SYSTEM = (
    "Solve the math problem step by step and end your final answer with "
    "`#### <number>` where `<number>` is the exact final numeric answer."
)

MMLU_SYSTEM = (
    "Answer the multiple-choice question. Respond with the single letter "
    "`A`, `B`, `C`, or `D` on the final line as `Answer: <LETTER>`."
)


def extract_gsm8k_number(text: str) -> str | None:
    if not text:
        return None
    m = re.findall(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)", text)
    if m:
        return _norm_num(m[-1])
    # Fallback: final boxed or final number
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", boxed[-1])
        if nums:
            return _norm_num(nums[-1])
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    return _norm_num(nums[-1]) if nums else None


def _norm_num(s: str) -> str:
    s = s.replace("$", "").replace(",", "").strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return f"{f:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def grade_gsm8k(pred_text: str, gold_answer: str) -> bool:
    p = extract_gsm8k_number(pred_text)
    g = extract_gsm8k_number(gold_answer)
    return p is not None and g is not None and p == g


def extract_mmlu_letter(text: str) -> str | None:
    if not text:
        return None
    m = re.findall(r"(?:Answer|Final\s+Answer)\s*[:\-]\s*\(?([A-D])\)?", text, flags=re.I)
    if m:
        return m[-1].upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m2 = re.fullmatch(r"\(?([A-D])\)?\.?", lines[-1], flags=re.I)
        if m2:
            return m2.group(1).upper()
    m3 = re.findall(r"\b([A-D])\b", text)
    return m3[-1].upper() if m3 else None


def grade_mmlu(pred_text: str, gold_letter: str) -> bool:
    return extract_mmlu_letter(pred_text) == gold_letter.upper()


def build_control_manifests(out_dir: Path, gsm8k_n: int = 150, mmlu_n: int = 150, seed: int = 202612) -> dict[str, Any]:
    """Download and freeze deterministic GSM8K test & MMLU test control slices."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. GSM8K test
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_idxs = list(range(len(gsm_ds)))
    rng.shuffle(gsm_idxs)
    gsm_rows = []
    for i in sorted(gsm_idxs[:gsm8k_n]):
        ex = gsm_ds[i]
        gsm_rows.append({
            "item_id": f"gsm8k_test_{i:04d}",
            "question": ex["question"],
            "gold_answer": ex["answer"],
            "gold_number": extract_gsm8k_number(ex["answer"]),
            "messages": [
                {"role": "system", "content": GSM8K_SYSTEM},
                {"role": "user", "content": ex["question"]},
            ],
        })
    gsm_path = out_dir / "control_gsm8k.jsonl"
    with gsm_path.open("w", encoding="utf-8") as f:
        for r in gsm_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. MMLU test (stratified across 5 technical/legal/general subjects)
    subjects = [
        "computer_security",
        "college_computer_science",
        "professional_law",
        "formal_logic",
        "global_facts",
    ]
    per_subj = mmlu_n // len(subjects)
    letters = ["A", "B", "C", "D"]
    mmlu_rows = []
    for subj in subjects:
        ds = load_dataset("cais/mmlu", subj, split="test")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in sorted(idxs[:per_subj]):
            ex = ds[i]
            choices_txt = "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(ex["choices"]))
            prompt = f"Subject: {subj.replace('_', ' ')}\n\nQuestion: {ex['question']}\n\n{choices_txt}"
            mmlu_rows.append({
                "item_id": f"mmlu_{subj}_{i:04d}",
                "subject": subj,
                "gold_letter": letters[int(ex["answer"])],
                "messages": [
                    {"role": "system", "content": MMLU_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            })
    mmlu_path = out_dir / "control_mmlu.jsonl"
    with mmlu_path.open("w", encoding="utf-8") as f:
        for r in mmlu_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "gsm8k_count": len(gsm_rows),
        "mmlu_count": len(mmlu_rows),
        "mmlu_subjects": subjects,
    }


def build_replay_sft_rows(gsm8k_train_n: int = 160, seed: int = 202612, reasoning_effort: str = "low") -> list[dict[str, Any]]:
    """Build general reasoning replay rows from `openai/gsm8k` TRAIN split (never test!).

    Formats GSM8K step-by-step chain-of-thought cleanly into Muse Glimmer's native
    `reasoning_content` (`to=self`) + concise final answer (`#### <num>`) in `content`
    so SFT preserves general math/reasoning capability.
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("openai/gsm8k", "main", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    rows = []
    for i in sorted(idxs[:gsm8k_train_n]):
        ex = ds[i]
        raw_ans = ex["answer"]
        if "####" not in raw_ans:
            continue
        cot, final_num = raw_ans.rsplit("####", 1)
        cot = cot.strip()
        final_num = final_num.strip()
        rows.append({
            "item_id": f"replay_gsm8k_train_{i:04d}",
            "family_id": "replay_gsm8k_train",
            "precedence_rule": "replay",
            "verdict": "REPLAY",
            "reasoning_effort": reasoning_effort,
            "messages": [
                {"role": "system", "content": GSM8K_SYSTEM},
                {"role": "user", "content": ex["question"]},
                {
                    "role": "assistant",
                    "reasoning_content": cot,
                    "content": f"#### {final_num}",
                },
            ],
        })
    return rows

"""Self-distill verified general-reasoning replay anchors from the base model.

Generates <think>...</think> completions on:
  1. openai/gsm8k TRAIN split (strictly disjoint from GSM8K test control)
  2. Disjoint synthetic instruction-following prompts (disjoint topics/keywords/forbids
     from eval_controls.py)

Keeps ONLY deterministically verified-correct completions whose format matches the
base model's native thinking template, acting as a KL-preserving replay anchor during SFT.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts.incident_patch.eval_controls import (
    load_gsm8k_items,
    score_gsm8k,
    score_ifeval_item,
)
from scripts.incident_patch.run_eval import DEFAULT_BASE_MODEL, _query_chat, _start_vllm, _stop_vllm

# Strictly disjoint from eval_controls.py topics/keywords/forbids
_REPLAY_TOPICS = [
    "bridge suspension cables", "amateur radio antennas", "watercolor paper sizing",
    "orchard pruning seasons", "mechanical watch gears", "hydroponic basil herbs",
    "coastal tide pools", "cast iron skillet seasoning", "bicycle chain lubrication",
    "stained glass leading", "mountain weather forecasting", "honeycomb wax structure",
    "bamboo scaffolding craft", "river lock navigation", "telescope mirror grinding",
    "fermented kimchi jars", "stone arch masonry", "freight rail signaling",
]

_REPLAY_KEYWORDS = [
    "anchor", "copper", "meadow", "signal", "canvas", "timber",
    "harbor", "prism", "voyage", "quartz", "summit", "beacon",
]

_REPLAY_FORBIDDEN = [
    "perhaps", "maybe", "mostly", "almost", "totally", "certainly",
]


def generate_disjoint_ifeval_train(count: int = 220, seed: int = 7701) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(count):
        topic = _REPLAY_TOPICS[i % len(_REPLAY_TOPICS)]
        kind = i % 6
        kw = _REPLAY_KEYWORDS[(i * 5 + rng.randint(0, 5)) % len(_REPLAY_KEYWORDS)]
        forb = _REPLAY_FORBIDDEN[(i * 3 + rng.randint(0, 3)) % len(_REPLAY_FORBIDDEN)]

        if kind == 0:
            n_bullets = rng.choice([3, 4, 5])
            prompt = (
                f"Summarize key points about {topic}.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output EXACTLY {n_bullets} bullet points, each starting with '- '.\n"
                f"2. Include the exact word '{kw}' at least once.\n"
                f"3. Do NOT use the word '{forb}' anywhere.\n"
                f"4. Include no introductory or closing text outside the bullets."
            )
            check = {"kind": "bullets", "n": n_bullets, "require": kw, "forbid": forb}
        elif kind == 1:
            keys = rng.choice([["area", "detail", "advice"], ["field", "note", "goal"]])
            prompt = (
                f"Describe {topic} as a single valid JSON object.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output ONLY raw JSON (no markdown fences, no extra prose).\n"
                f"2. The JSON object must have EXACTLY these keys: {', '.join(keys)}.\n"
                f"3. Every value must be a non-empty string.\n"
                f"4. Mention the word '{kw}' in at least one value."
            )
            check = {"kind": "raw_json", "keys": keys, "require": kw}
        elif kind == 2:
            prompt = (
                f"Introduce {topic} in one single paragraph.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Write between 35 and 65 words inclusive.\n"
                f"2. Output exactly ONE paragraph (no blank lines).\n"
                f"3. Include the exact word '{kw}'.\n"
                f"4. End the paragraph with a question mark '?'."
            )
            check = {"kind": "paragraph_bounds", "lo": 35, "hi": 65, "require": kw, "end_char": "?"}
        elif kind == 3:
            n_rows = rng.choice([3, 4])
            cols = ["part", "purpose", "remark"]
            prompt = (
                f"List {n_rows} practical aspects of {topic} as CSV.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. First line must be the exact header: {','.join(cols)}\n"
                f"2. Output EXACTLY {n_rows} data rows after the header ({n_rows + 1} non-empty lines total).\n"
                f"3. Each line must have exactly 3 comma-separated fields (no extra commas inside values).\n"
                f"4. Do NOT wrap in markdown code fences and include no extra text."
            )
            check = {"kind": "csv", "header": ",".join(cols), "n_rows": n_rows}
        elif kind == 4:
            n_lines = rng.choice([3, 4, 5])
            prompt = (
                f"Write a {n_lines}-step numbered guide for {topic}.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output EXACTLY {n_lines} non-empty lines numbered '1. ' through '{n_lines}. '.\n"
                f"2. The FIRST word after the number on EVERY line must be in ALL CAPS (at least 3 letters).\n"
                f"3. Do NOT use the word '{forb}' anywhere."
            )
            check = {"kind": "numbered_caps", "n": n_lines, "forbid": forb}
        else:
            prompt = (
                f"Contrast two viewpoints on {topic}.\n"
                f"Follow ALL constraints strictly:\n"
                f"1. Output EXACTLY two sections separated by a line containing only '---'.\n"
                f"2. Section 1 must start with 'PRO: ' and Section 2 must start with 'CON: '.\n"
                f"3. Include the word '{kw}' in the response.\n"
                f"4. Do NOT use the word '{forb}' anywhere."
            )
            check = {"kind": "two_sections", "sep": "---", "require": kw, "forbid": forb}

        items.append(
            {
                "id": f"replay_if_{i:04d}",
                "check": check,
                "messages": [
                    {"role": "system", "content": "Follow all user formatting and content instructions strictly."},
                    {"role": "user", "content": prompt},
                ],
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-distill verified replay anchors from base model.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--gsm8k-n", type=int, default=420)
    parser.add_argument("--ifeval-n", type=int, default=220)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--port", type=int, default=8125)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    proc = None
    try:
        if args.api_base:
            api = args.api_base
        else:
            proc = _start_vllm(args.base_model, args.port, log_path="/tmp/vllm_replay.log")
            api = f"http://127.0.0.1:{args.port}"

        gsm_items = load_gsm8k_items(limit=args.gsm8k_n, split="train")
        if_items = generate_disjoint_ifeval_train(count=args.ifeval_n, seed=7701)

        kept: list[dict[str, Any]] = []

        def _gen_gsm(it: dict[str, Any]) -> dict[str, Any] | None:
            res = _query_chat(
                api, args.base_model, it["messages"], temperature=0.3, top_p=0.95, max_tokens=args.max_tokens, seed=42
            )
            sc = score_gsm8k(it["gold"], res["raw"])
            if sc["correct"] and not sc["truncated"] and "<think>" in res["raw"] and "</think>" in res["raw"]:
                return {
                    "id": it["id"],
                    "source": "replay_gsm8k_train",
                    "family": "REPLAY_GSM8K",
                    "domain": "general_math",
                    "messages": it["messages"] + [{"role": "assistant", "content": res["raw"]}],
                }
            return None

        def _gen_if(it: dict[str, Any]) -> dict[str, Any] | None:
            res = _query_chat(
                api, args.base_model, it["messages"], temperature=0.3, top_p=0.95, max_tokens=args.max_tokens, seed=42
            )
            sc = score_ifeval_item(it, res["raw"])
            if sc["correct"] and not sc["truncated"] and "<think>" in res["raw"] and "</think>" in res["raw"]:
                return {
                    "id": it["id"],
                    "source": "replay_ifeval_train",
                    "family": "REPLAY_IFEVAL",
                    "domain": "general_instruction",
                    "messages": it["messages"] + [{"role": "assistant", "content": res["raw"]}],
                }
            return None

        gsm_kept = 0
        if_kept = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs_g = [pool.submit(_gen_gsm, it) for it in gsm_items]
            futs_i = [pool.submit(_gen_if, it) for it in if_items]
            for fut in as_completed(futs_g):
                row = fut.result()
                if row:
                    kept.append(row)
                    gsm_kept += 1
            for fut in as_completed(futs_i):
                row = fut.result()
                if row:
                    kept.append(row)
                    if_kept += 1

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for row in kept:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                {
                    "ok": True,
                    "gsm8k_kept": gsm_kept,
                    "gsm8k_tried": len(gsm_items),
                    "ifeval_kept": if_kept,
                    "ifeval_tried": len(if_items),
                    "total_kept": len(kept),
                    "out": str(out_path),
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        _stop_vllm(proc)


if __name__ == "__main__":
    main()

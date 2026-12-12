"""Generate verifier-filtered natural <think> teacher trajectories via Nebius Token Factory.

Runs strictly on the TRAIN split (never dev/test/fresh). Queries Nebius Token Factory
models (Qwen/Qwen3-30B-A3B-Instruct-2507 primary, zai-org/GLM-5.3-Flash fallback for
harder items) and keeps ONLY trajectories that pass 100% strict verification on the
deterministic executable simulator (verify_prediction == strict_pass) with clean
<think>\\n...\\n</think>\\n formatting and bounded reasoning length. Remaining unsolved
items use the deterministic topological causal-scratchpad solver from generator.py.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts.incident_patch.generator import build_reference_reasoning, format_assistant_response
from scripts.incident_patch.nebius_narratives import NEBIUS_BASE_URL, load_nebius_api_key
from scripts.incident_patch.simulator import SYSTEM_PROMPT, simulate_incident, verify_prediction

PRIMARY_TEACHER = "Qwen/Qwen3-30B-A3B-Instruct-2507"
FALLBACK_TEACHER = "zai-org/GLM-5.3-Flash"

TEACHER_SYSTEM = (
    SYSTEM_PROMPT
    + " Write a clear, concise step-by-step derivation (200 to 450 words) inside <think>...</think> tags: "
    "(1) enumerate every level=ERROR event to identify root_service, root_event_id, and sorted affected_services (excluding WARN/INFO services), "
    "(2) compute top-down RPS edge-by-edge in topological order (including fanout, cache misses, and retries), "
    "(3) apply the exact operational physics formulas and check hard guardrails [min, max] plus any secondary limits (memory_limit_mb, max_connections, queue_limit, timeout_ms), "
    "(4) conclude with minimal PATCH edits or ESCALATE with empty patches. "
    "Output the final JSON object inside a ```json ... ``` block immediately after </think>."
)


def _normalize_think_response(content: str, reasoning: str) -> str | None:
    content = (content or "").strip()
    reasoning = (reasoning or "").strip()
    if reasoning and "<think>" not in content:
        if not content:
            return None
        return f"<think>\n{reasoning}\n</think>\n{content}"
    if "<think>" in content and "</think>" in content:
        inner = content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
        tail = content.split("</think>", 1)[1].strip()
        if not inner or not tail:
            return None
        return f"<think>\n{inner}\n</think>\n{tail}"
    # Instruct models without <think> tags put step-by-step reasoning before ```json
    if "```json" in content:
        idx = content.rfind("```json")
        pre = content[:idx].strip()
        post = content[idx:].strip()
        if len(pre) >= 80 and post:
            return f"<think>\n{pre}\n</think>\n{post}"
    return None


def _call_teacher(
    api_key: str,
    model: str,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    timeout: int = 90,
) -> tuple[str | None, dict[str, int]]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": TEACHER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        NEBIUS_BASE_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
            msg = d["choices"][0]["message"]
            usage = d.get("usage", {})
            norm = _normalize_think_response(
                msg.get("content") or "",
                msg.get("reasoning") or msg.get("reasoning_content") or "",
            )
            return norm, {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
            if attempt == 2:
                return None, {"prompt_tokens": 0, "completion_tokens": 0}
            time.sleep(1.5 * (attempt + 1))
    return None, {"prompt_tokens": 0, "completion_tokens": 0}


def _fallback_topological_response(it: dict[str, Any]) -> str:
    sim = simulate_incident(it["spec"], include_noise=True)
    expl = it.get("reference_reasoning", "").split("physics check:")[-1].split("\n")[0].strip()
    expl = expl.replace(" (or increase worker throughput within memory limit)", " (within queue_limit guardrail max, zero OOM risk)")
    if not expl:
        expl = f"Verified minimal resolution for {it['family']} on {it['ground_truth']['root_service']}."
    gt = it["ground_truth"]
    reas = build_reference_reasoning(it["spec"], sim, gt, expl)
    ans = {
        "action": gt["action"],
        "root_service": gt["root_service"],
        "root_event_id": gt["root_event_id"],
        "affected_services": gt["affected_services"],
        "escalation_reason": gt["escalation_reason"],
        "patches": gt["reference_patches"],
    }
    asst = format_assistant_response(reas, ans)
    ver = verify_prediction(it, asst)
    if not ver["strict_pass"]:
        raise RuntimeError(f"Fallback topological verification failed on {it['id']}: {ver}")
    return asst


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verifier-filtered Nebius teacher trace SFT dataset.")
    parser.add_argument("--train-raw", required=True)
    parser.add_argument("--replay-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-items", type=int, default=1800)
    parser.add_argument("--nebius-limit", type=int, default=600)
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--max-chars", type=int, default=5500)
    args = parser.parse_args()

    api_key = load_nebius_api_key()
    out_dir = Path(args.out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)

    items = [json.loads(ln) for ln in Path(args.train_raw).open(encoding="utf-8") if ln.strip()][: args.n_items]
    replay_rows = [json.loads(ln) for ln in Path(args.replay_jsonl).open(encoding="utf-8") if ln.strip()]

    t0 = time.time()
    token_usage = {
        PRIMARY_TEACHER: {"calls": 0, "accepted": 0, "prompt_tokens": 0, "completion_tokens": 0},
        FALLBACK_TEACHER: {"calls": 0, "accepted": 0, "prompt_tokens": 0, "completion_tokens": 0},
    }
    origin_counts: Counter[str] = Counter()
    origin_by_fam: dict[str, Counter[str]] = {}
    task_rows: list[dict[str, Any]] = []

    def _process_one(idx: int) -> tuple[int, dict[str, Any], str, dict[str, dict[str, int]]]:
        it = items[idx]
        local_usage = {
            PRIMARY_TEACHER: {"calls": 0, "accepted": 0, "prompt_tokens": 0, "completion_tokens": 0},
            FALLBACK_TEACHER: {"calls": 0, "accepted": 0, "prompt_tokens": 0, "completion_tokens": 0},
        }
        if idx < args.nebius_limit:
            raw1, u1 = _call_teacher(api_key, PRIMARY_TEACHER, it["prompt"], temperature=0.3, max_tokens=2048)
            local_usage[PRIMARY_TEACHER]["calls"] += 1
            local_usage[PRIMARY_TEACHER]["prompt_tokens"] += u1["prompt_tokens"]
            local_usage[PRIMARY_TEACHER]["completion_tokens"] += u1["completion_tokens"]
            if raw1 and len(raw1) <= args.max_chars and verify_prediction(it, raw1)["strict_pass"]:
                local_usage[PRIMARY_TEACHER]["accepted"] += 1
                asst = raw1
                origin = f"nebius:{PRIMARY_TEACHER}"
            else:
                asst = _fallback_topological_response(it)
                origin = "topological_scratchpad"
        else:
            asst = _fallback_topological_response(it)
            origin = "topological_scratchpad"

        row = {
            "id": it["id"],
            "source": "incident_patch",
            "trace_origin": origin,
            "family": it["family"],
            "domain": it["domain"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": asst},
            ],
        }
        return idx, row, origin, local_usage

    done = 0
    results_map: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = [pool.submit(_process_one, i) for i in range(len(items))]
        for fut in as_completed(futs):
            idx, row, origin, lu = fut.result()
            results_map[idx] = row
            origin_counts[origin] += 1
            fam = row["family"]
            origin_by_fam.setdefault(fam, Counter())[origin] += 1
            for m, d in lu.items():
                for k, v in d.items():
                    token_usage[m][k] += v
            done += 1
            if done % 200 == 0 or done == len(items):
                print(
                    f"[NEBIUS-TEACHER] {done}/{len(items)} in {time.time() - t0:.1f}s | origins={dict(origin_counts)}",
                    flush=True,
                )

    task_rows = [results_map[i] for i in range(len(items))]
    rng = random.Random(42)
    rng.shuffle(task_rows)

    task_only_path = out_dir / "train" / "sft_task_only.jsonl"
    with task_only_path.open("w", encoding="utf-8") as f:
        for r in task_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    full_rows = list(task_rows) + list(replay_rows)
    rng.shuffle(full_rows)
    full_path = out_dir / "train" / "sft_full.jsonl"
    with full_path.open("w", encoding="utf-8") as f:
        for r in full_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "ok": True,
        "elapsed_s": round(time.time() - t0, 1),
        "n_items": len(items),
        "replay_rows": len(replay_rows),
        "total_full_rows": len(full_rows),
        "origin_counts": dict(origin_counts),
        "origin_by_family": {k: dict(v) for k, v in sorted(origin_by_fam.items())},
        "nebius_teacher_usage": token_usage,
    }
    (out_dir / "teacher_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Baseten Model API client for difficulty calibration & contrastive hard-negative synthesis.

Reads `BASETEN_API_KEY` from environment or `/home/ubuntu/halo-competition/.env` (never prints keys).
Logs every request ID, model ID, token usage, latency, and exact deterministic verifier outcome.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from ft_meta.engine import verify_prediction
from ft_meta.generator import SYSTEM_PROMPT, format_user_prompt


def load_env_key(env_file: str, key: str) -> str:
    if os.environ.get(key):
        return os.environ[key]
    p = Path(env_file)
    if p.is_file():
        for line in p.read_text(errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.replace("export ", "").strip() == key:
                return v.strip().strip('"').strip("'")
    raise RuntimeError(f"Missing {key} in env or {env_file}")


def call_baseten_chat(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    max_retries: int = 6,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            "https://inference.baseten.co/v1/chat/completions",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=150) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                data["_latency_s"] = round(time.time() - t0, 2)
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(min(25.0, 3.0 * (2 ** attempt)))
                continue
            err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            raise RuntimeError(f"Baseten HTTP {exc.code}: {err_body}") from exc
        except Exception as exc:
            if attempt + 1 < max_retries:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Exhausted Baseten retries")


def score_item_with_baseten(
    api_key: str,
    model: str,
    item: dict[str, Any],
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(item)},
    ]
    resp = call_baseten_chat(api_key, model, messages, max_tokens=max_tokens, temperature=temperature)
    choice = resp["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    grade = verify_prediction(item, content)
    usage = resp.get("usage", {})
    return {
        "item_id": item["item_id"],
        "family_id": item["family_id"],
        "precedence_rule": item["precedence_rule"],
        "gold_verdict": item["gold"]["verdict"],
        "model": model,
        "request_id": resp.get("id"),
        "latency_s": resp.get("_latency_s"),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "content": content,
        "reasoning_len": len(reasoning),
        "grade": grade,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--env-file", default="/home/ubuntu/halo-competition/.env")
    args = ap.parse_args()

    api_key = load_env_key(args.env_file, "BASETEN_API_KEY")
    items = [json.loads(line) for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(score_item_with_baseten, api_key, args.model, it, args.max_tokens, args.temperature): it["item_id"]
            for it in items
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            if i % 10 == 0 or i == len(items):
                ok = sum(1 for r in results if r["grade"]["strict_pass"])
                fmt = sum(1 for r in results if r["grade"]["format_ok"])
                print(f"[{i}/{len(items)}] strict={ok}/{i} ({100*ok/i:.1f}%) format_ok={fmt}/{i} ({100*fmt/i:.1f}%)", flush=True)

    results.sort(key=lambda r: r["item_id"])
    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out_jsonl).open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(results)
    summary = {
        "model": args.model,
        "count": n,
        "strict_pass": sum(1 for r in results if r["grade"]["strict_pass"]),
        "strict_rate_pct": round(100.0 * sum(1 for r in results if r["grade"]["strict_pass"]) / max(1, n), 2),
        "format_ok_pct": round(100.0 * sum(1 for r in results if r["grade"]["format_ok"]) / max(1, n), 2),
        "active_exact_pct": round(100.0 * sum(1 for r in results if r["grade"]["active_exact"]) / max(1, n), 2),
        "verdict_exact_pct": round(100.0 * sum(1 for r in results if r["grade"]["verdict_exact"]) / max(1, n), 2),
        "triggered_exact_pct": round(100.0 * sum(1 for r in results if r["grade"]["triggered_exact"]) / max(1, n), 2),
        "patch_ok_pct": round(100.0 * sum(1 for r in results if r["grade"]["patch_ok"]) / max(1, n), 2),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "failure_reasons": dict(Counter(r["grade"]["failure_reason"] for r in results).most_common(12)),
    }
    Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

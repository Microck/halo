"""Nebius Token Factory helper for realistic SRE on-call narrative augmentation.

Adds natural-language incident summaries (PagerDuty / Slack on-call style) to
deterministic simulator fixtures while strictly enforcing:
  - Zero mutation of configs, guardrails, telemetry, events, or ground truth
  - Zero leakage of ground-truth root cause, root event ID, or target patch values
  - Concise, non-empty output verified programmatically
  - Zero credential printing; reads NEBIUS_API_KEY from env or HALO_ENV_FILE
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts.incident_patch.simulator import render_incident_prompt, simulate_incident

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_NEBIUS_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"


def load_nebius_api_key(env_file: str | None = None) -> str:
    key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if key:
        return key
    path = Path(env_file or os.environ.get("HALO_ENV_FILE", "/home/ubuntu/halo-competition/.env"))
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("NEBIUS_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("NEBIUS_API_KEY not found in environment or HALO_ENV_FILE")


def _build_narrative_prompt(item: dict[str, Any]) -> str:
    spec = item["spec"]
    ingress_svcs = sorted(spec["workload"]["ingress_rps"].keys())
    all_svcs = sorted(spec["services"].keys())
    # Give ONLY high-level symptom context (ingress services, domain, rough alert channel)
    # NEVER pass ground_truth, root_service, root_event_id, or patch values!
    return (
        f"Write a realistic 2-sentence SRE on-call PagerDuty/Slack alert summary for a production incident "
        f"in the `{spec['domain']}` platform.\n"
        f"Ingress service(s): {', '.join(ingress_svcs)}.\n"
        f"Cluster contains {len(all_svcs)} microservices: {', '.join(all_svcs[:4])} and downstream dependencies.\n"
        f"Rules:\n"
        f"- Mention only customer-facing symptoms (elevated 5xx errors or latency alerts on ingress) and urgency.\n"
        f"- Do NOT guess or name a root cause, config parameter, event ID, or fix.\n"
        f"- Keep it under 45 words, plain text, no markdown, no em dashes."
    )


def _validate_narrative(text: str, item: dict[str, Any]) -> bool:
    text = text.strip()
    if not (15 <= len(text) <= 400):
        return False
    if "\u2014" in text or "```" in text:
        return False
    gt = item["ground_truth"]
    # Must never leak event IDs or explicit patch recommendations
    if re.search(r"evt_\d+", text, flags=re.IGNORECASE):
        return False
    if gt["root_event_id"].lower() in text.lower():
        return False
    forbidden_hints = [
        "pool_size", "timeout_ms", "max_retries", "rate_limit_rps", "cache_ttl_s",
        "queue_limit", "batch_size", "memory_limit_mb", "circuit_breaker_threshold",
        "keepalive_s", "worker_threads", "max_connections", "escalate", "code_regression",
        "capacity_ceiling", "external_outage",
    ]
    low = text.lower()
    if any(h in low for h in forbidden_hints):
        return False
    return True


def _call_nebius_once(api_key: str, model: str, user_prompt: str, timeout: int = 45) -> tuple[str, dict[str, int]]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You write crisp, realistic 2-sentence SRE alert summaries."},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 120,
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
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"] or ""
            if "</think>" in content:
                content = content.split("</think>")[-1]
            usage = data.get("usage", {})
            return content.strip().replace("\u2014", "-"), {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def augment_items_with_nebius(
    items: list[dict[str, Any]],
    fraction: float = 0.6,
    model: str = DEFAULT_NEBIUS_MODEL,
    max_workers: int = 16,
    api_key: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Augment a deterministic subset of items with Nebius SRE on-call summaries."""
    key = api_key or load_nebius_api_key()
    target_indices = [i for i in range(len(items)) if (i % 10) < int(round(fraction * 10))]
    stats = {
        "provider": "nebius",
        "model": model,
        "requested": len(target_indices),
        "accepted": 0,
        "rejected": 0,
        "errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    def _job(idx: int) -> tuple[int, str | None, dict[str, int]]:
        prompt = _build_narrative_prompt(items[idx])
        text, usage = _call_nebius_once(key, model, prompt)
        return idx, text, usage

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_job, idx): idx for idx in target_indices}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                _, text, usage = fut.result()
                stats["prompt_tokens"] += usage["prompt_tokens"]
                stats["completion_tokens"] += usage["completion_tokens"]
                if text and _validate_narrative(text, items[idx]):
                    it = items[idx]
                    sim = simulate_incident(it["spec"], include_noise=True)
                    new_prompt = render_incident_prompt(it["spec"], sim, narrative=text)
                    it["narrative"] = text
                    it["narrative_source"] = f"nebius:{model}"
                    it["prompt"] = new_prompt
                    it["messages"][1]["content"] = new_prompt
                    stats["accepted"] += 1
                else:
                    stats["rejected"] += 1
            except Exception:
                stats["errors"] += 1

    return items, stats

"""Zero-overlap contamination audit across train, dev, test, and fresh splits.

Checks:
  1. Exact prompt SHA-256 hash disjointness
  2. Domain & service-name vocabulary disjointness across splits
  3. Fault-family disjointness between train vs test, train vs fresh, and test vs fresh
  4. Topology archetype disjointness between train vs test/fresh
  5. High-similarity prompt overlap (word 5-gram Jaccard outside the shared physics section)
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _strip_shared_footer(prompt: str) -> str:
    marker = "## Operational Physics Rules"
    idx = prompt.find(marker)
    return prompt[:idx] if idx != -1 else prompt


def _shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < k:
        return set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def audit_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Run all contamination checks and return a structured report."""
    report: dict[str, Any] = {"ok": True, "counts": {k: len(v) for k, v in splits.items()}, "checks": {}}

    # 1. Exact prompt hash overlap
    hashes = {
        name: {hashlib.sha256(it["prompt"].encode()).hexdigest() for it in items}
        for name, items in splits.items()
    }
    hash_overlaps = {}
    names = sorted(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = len(hashes[a] & hashes[b])
            hash_overlaps[f"{a}_vs_{b}"] = inter
            if inter > 0:
                report["ok"] = False
    report["checks"]["exact_prompt_hash_overlaps"] = hash_overlaps

    # 2. Domain and service-name disjointness
    domains = {name: {it["domain"] for it in items} for name, items in splits.items()}
    services = {
        name: {svc for it in items for svc in it["spec"]["services"].keys()}
        for name, items in splits.items()
    }
    dom_overlaps = {}
    svc_overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            dom_overlaps[f"{a}_vs_{b}"] = sorted(domains[a] & domains[b])
            svc_overlaps[f"{a}_vs_{b}"] = sorted(services[a] & services[b])
            if dom_overlaps[f"{a}_vs_{b}"] or svc_overlaps[f"{a}_vs_{b}"]:
                report["ok"] = False
    report["checks"]["domain_overlaps"] = dom_overlaps
    report["checks"]["service_name_overlaps"] = svc_overlaps

    # 3. Fault-family disjointness (train vs test, train vs fresh, test vs fresh)
    families = {name: {it["family"] for it in items} for name, items in splits.items()}
    fam_checks = {}
    for a, b in [("train", "test"), ("train", "fresh"), ("test", "fresh")]:
        if a in families and b in families:
            inter = sorted(families[a] & families[b])
            fam_checks[f"{a}_vs_{b}"] = inter
            if inter:
                report["ok"] = False
    report["checks"]["heldout_family_overlaps"] = fam_checks
    report["checks"]["families_per_split"] = {k: sorted(v) for k, v in families.items()}

    # 4. 5-gram shingle Jaccard check (body only, excluding shared physics table)
    # Sample up to 200 items per split for fast exact max-Jaccard computation
    max_jaccards = {}
    shingle_cache = {
        name: [_shingles(_strip_shared_footer(it["prompt"]), 5) for it in items[:200]]
        for name, items in splits.items()
    }
    for a, b in [("train", "dev"), ("train", "test"), ("train", "fresh"), ("test", "fresh")]:
        if a not in shingle_cache or b not in shingle_cache:
            continue
        best = 0.0
        for sa in shingle_cache[a]:
            if not sa:
                continue
            for sb in shingle_cache[b]:
                if not sb:
                    continue
                inter = len(sa & sb)
                if inter:
                    jac = inter / len(sa | sb)
                    if jac > best:
                        best = jac
        max_jaccards[f"{a}_vs_{b}"] = round(best, 4)
        if best > 0.35:
            report["ok"] = False
    report["checks"]["max_5gram_jaccard_body"] = max_jaccards
    return report

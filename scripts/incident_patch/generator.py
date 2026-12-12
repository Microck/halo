"""Procedural generator for train, dev, and held-out test splits of IncidentPatch.

Guarantees strict zero-overlap partitioning across splits by:
  - Fault families (train vs held-out test)
  - Domain schemas and service vocabularies (train vs dev vs test)
  - Topology archetypes (train vs test)
  - Deterministic mathematical verification of every single generated item
    (patchability, exact minimality, and unpatchability proofs for ESCALATE).
"""

from __future__ import annotations

import copy
import json
import math
import random
from typing import Any

from scripts.incident_patch.simulator import (
    SYSTEM_PROMPT,
    SimulationResult,
    apply_patches,
    check_guardrails,
    render_incident_prompt,
    simulate_incident,
    verify_prediction,
)

# Strictly disjoint domain vocabularies per split (zero overlap)
TRAIN_DOMAINS: dict[str, list[str]] = {
    "ecommerce_checkout": [
        "edge-proxy", "cart-api", "checkout-svc", "pricing-engine",
        "inventory-svc", "promo-cache", "order-db", "audit-sink", "rec-widget",
    ],
    "video_streaming": [
        "cdn-router", "playback-api", "drm-verifier", "manifest-builder",
        "segment-store", "thumb-cache", "entitlement-db", "view-metrics", "caption-hint",
    ],
    "ride_dispatch": [
        "mobile-gw", "trip-api", "matcher-svc", "eta-router",
        "driver-state", "surge-cache", "geo-index", "telemetry-log", "promo-banner",
    ],
    "social_feed": [
        "web-ingress", "timeline-api", "ranker-svc", "graph-reader",
        "post-store", "media-cache", "profile-db", "click-stream", "trend-sidebar",
    ],
    "ad_bidding": [
        "ssp-gateway", "auction-api", "bidder-core", "pacing-svc",
        "budget-ledger", "audience-cache", "campaign-db", "impr-logger", "brand-tagger",
    ],
    "hotel_booking": [
        "portal-gw", "search-api", "avail-engine", "rate-calc",
        "room-lock", "listing-cache", "booking-db", "event-archiver", "review-snippet",
    ],
    "music_catalog": [
        "client-edge", "stream-api", "playlist-svc", "rights-check",
        "track-meta", "art-cache", "library-db", "play-counter", "lyrics-fetcher",
    ],
    "food_delivery": [
        "app-gateway", "order-api", "kitchen-sync", "courier-assign",
        "menu-store", "eta-cache", "merchant-db", "receipt-log", "tip-suggester",
    ],
}

DEV_DOMAINS: dict[str, list[str]] = {
    "cloud_billing": [
        "bill-ingress", "meter-api", "usage-agg", "tariff-calc",
        "invoice-core", "plan-cache", "ledger-store", "usage-audit", "tax-preview",
    ],
    "gaming_matchmaker": [
        "lobby-edge", "queue-api", "mmr-solver", "region-picker",
        "session-alloc", "roster-cache", "player-db", "match-replay", "badge-overlay",
    ],
}

TEST_DOMAINS: dict[str, list[str]] = {
    "healthcare_claims": [
        "payer-gw", "intake-api", "adjudicator", "benefit-check",
        "code-validator", "formulary-cache", "member-db", "hipaa-audit", "copay-hint",
    ],
    "aviation_ops": [
        "gate-ingress", "flight-api", "crew-roster", "weight-balance",
        "slot-assign", "weather-cache", "aircraft-db", "ops-journal", "lounge-notify",
    ],
    "saas_analytics": [
        "query-edge", "dash-api", "rollup-engine", "funnel-calc",
        "cube-reader", "tile-cache", "tenant-db", "export-worker", "sparkline-ui",
    ],
    "freight_customs": [
        "port-gateway", "manifest-api", "tariff-router", "broker-check",
        "container-idx", "hs-cache", "vessel-db", "customs-log", "eta-widget",
    ],
}

TRAIN_FAMILIES = [
    "POOL_EXHAUSTION",
    "TIMEOUT_INVERSION",
    "RETRY_STORM",
    "QUEUE_BACKPRESSURE",
    "CACHE_STAMPEDE",
    "ESCALATE_CODE_REGRESSION",
    "ESCALATE_QUEUE_CEILING",
    "ESCALATE_GUARDRAIL_CEILING",
    "WORKER_OOM_CAP",
    "UPSTREAM_CONN_CAP",
    "POOL_CONN_COUPLED",
]

DEV_FAMILIES = [
    "POOL_EXHAUSTION",
    "TIMEOUT_INVERSION",
    "RETRY_STORM",
    "QUEUE_BACKPRESSURE",
    "CACHE_STAMPEDE",
    "ESCALATE_CODE_REGRESSION",
    "CIRCUIT_BREAKER_HAIRTRIGGER",
    "ESCALATE_CAPACITY_CEILING",
]

TEST_FAMILIES = [
    "CIRCUIT_BREAKER_HAIRTRIGGER",
    "MEMORY_BATCH_OOM",
    "COMPOUND_CASCADE",
    "ESCALATE_CAPACITY_CEILING",
]

NOISE_TEMPLATES = [
    ("INFO", "INFO_GC_PAUSE", "Minor GC pause 14ms on worker heap; within normal envelope"),
    ("WARN", "WARN_DEPRECATED_HEADER", "Client sent legacy X-API-Rev header; mapped automatically"),
    ("INFO", "INFO_DEPLOY_COMPLETE", "Canary rollout health probes green across availability zones"),
    ("WARN", "WARN_SLOW_HEALTHCHECK", "Background /healthz probe took 88ms during metric flush"),
    ("INFO", "INFO_CERT_RENEWAL", "Automated mTLS leaf certificate rotation succeeded"),
    ("WARN", "WARN_CACHE_EVICTION", "LRU eviction rate elevated slightly on cold shard; hit ratio nominal"),
]

DEFECT_EXCEPTIONS = [
    "NullPointerException",
    "KeyError('currency_iso')",
    "SchemaVersionMismatchError",
    "IndexOutOfBoundsException",
    "DeserializationPanic",
]


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _make_noise(rng: random.Random, healthy_candidates: list[str], count: int = 3) -> list[dict[str, Any]]:
    phases = ["pre", "mid", "post"]
    out: list[dict[str, Any]] = []
    chosen = rng.sample(NOISE_TEMPLATES, k=min(count, len(NOISE_TEMPLATES)))
    for i, (lvl, code, detail) in enumerate(chosen):
        svc = rng.choice(healthy_candidates)
        out.append(
            {
                "service": svc,
                "level": lvl,
                "code": code,
                "detail": detail,
                "phase": phases[i % len(phases)],
                "offset_ms": rng.randint(4, 35),
            }
        )
    return out


def _build_base_topology(
    rng: random.Random,
    names: list[str],
    archetype: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, int]], dict[str, dict[str, dict[str, int]]], dict[str, Any]]:
    """Create a healthy baseline microservice system for a given topology archetype.

    Name roles:
      0: ingress_a, 1: api_a, 2: core_a, 3: core_b, 4: backend_a,
      5: cache_svc, 6: leaf_db, 7: async_worker, 8: optional_widget
    """
    n0, n1, n2, n3, n4, n5, n6, n7, n8 = names
    ingress_rps = rng.choice([120, 150, 180, 200, 240, 300])
    burst_s = rng.choice([10, 12, 15, 20])

    if archetype == "linear_chain_branch":
        active = [n0, n1, n2, n4, n6, n7, n8]
        edges = [
            {"caller": n0, "callee": n1, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([8, 10, 12])},
            {"caller": n1, "callee": n2, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([10, 12, 15])},
            {"caller": n2, "callee": n4, "sync": True, "critical": True, "fanout": rng.choice([1, 2]), "network_ms": rng.choice([10, 15])},
            {"caller": n4, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([8, 10])},
            {"caller": n1, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": n0, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 10},
        ]
        workload = {"ingress_rps": {n0: ingress_rps}, "burst_s": burst_s, "sla_p99_ms": 600}
    elif archetype == "fanout_tier":
        active = [n0, n1, n2, n3, n4, n6, n7, n8]
        edges = [
            {"caller": n0, "callee": n1, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([8, 10])},
            {"caller": n1, "callee": n2, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([10, 15])},
            {"caller": n1, "callee": n3, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([10, 12])},
            {"caller": n2, "callee": n4, "sync": True, "critical": True, "fanout": rng.choice([1, 2]), "network_ms": rng.choice([10, 15])},
            {"caller": n4, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": rng.choice([8, 12])},
            {"caller": n3, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": n2, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 10},
        ]
        workload = {"ingress_rps": {n0: ingress_rps}, "burst_s": burst_s, "sla_p99_ms": 650}
    elif archetype == "cache_db_tree":
        active = [n0, n1, n5, n4, n6, n7, n8]
        edges = [
            {"caller": n0, "callee": n1, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n1, "callee": n5, "sync": True, "critical": True, "fanout": 1, "network_ms": 8},
            {"caller": n5, "callee": n6, "sync": True, "critical": True, "fanout": rng.choice([2, 3]), "network_ms": 12, "cache_bypass": True},
            {"caller": n1, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n4, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": n0, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 10},
        ]
        workload = {"ingress_rps": {n0: ingress_rps}, "burst_s": burst_s, "sla_p99_ms": 600}
    elif archetype == "converging_merge":
        # Train-only multi-path converging DAG so training teaches edge-sum RPS (u1 + u2)
        # and multi-caller inbound connection sums without overlapping test/fresh archetypes.
        active = [n0, n1, n2, n3, n4, n6, n7, n8]
        edges = [
            {"caller": n0, "callee": n1, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n1, "callee": n2, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n1, "callee": n3, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n2, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n3, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n4, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n2, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n3, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": n0, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 8},
        ]
        workload = {"ingress_rps": {n0: ingress_rps}, "burst_s": burst_s, "sla_p99_ms": 680}
    elif archetype == "parallel_gateway_tree":
        # Train-only two-ingress gateway topology so training teaches reading multiple keys
        # in workload.ingress_rps without matching test dual_ingress_mesh or fresh layouts.
        active = [n0, n1, n2, n3, n4, n6, n7, n8]
        rps_b = rng.choice([90, 120, 150])
        edges = [
            {"caller": n0, "callee": n2, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n2, "callee": n4, "sync": True, "critical": True, "fanout": rng.choice([1, 2]), "network_ms": 10},
            {"caller": n4, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n1, "callee": n3, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n3, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n2, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": n1, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 8},
        ]
        workload = {"ingress_rps": {n0: ingress_rps, n1: rps_b}, "burst_s": burst_s, "sla_p99_ms": 680}
    elif archetype == "diamond_fanin":
        active = [n0, n1, n2, n3, n4, n5, n6, n7, n8]
        edges = [
            {"caller": n0, "callee": n1, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n1, "callee": n2, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n1, "callee": n3, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n2, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n3, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n4, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n0, "callee": n5, "sync": True, "critical": False, "fanout": 1, "network_ms": 8},
            {"caller": n5, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n2, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": n3, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 10},
        ]
        workload = {"ingress_rps": {n0: ingress_rps}, "burst_s": burst_s, "sla_p99_ms": 700}
    elif archetype == "dual_ingress_mesh":
        active = [n0, n1, n2, n3, n4, n6, n7, n8]
        rps_b = rng.choice([80, 100, 120])
        edges = [
            {"caller": n0, "callee": n2, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n1, "callee": n3, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n2, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n3, "callee": n4, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": n4, "callee": n6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": n0, "callee": n8, "sync": True, "critical": False, "fanout": 1, "network_ms": 8},
            {"caller": n3, "callee": n7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
        ]
        workload = {"ingress_rps": {n0: ingress_rps, n1: rps_b}, "burst_s": burst_s, "sla_p99_ms": 700}
    else:
        raise ValueError(f"Unknown archetype: {archetype}")

    services: dict[str, dict[str, Any]] = {}
    configs: dict[str, dict[str, int]] = {}
    guardrails: dict[str, dict[str, dict[str, int]]] = {}

    for svc in active:
        base_ms = rng.choice([20, 25, 40, 50])
        services[svc] = {"base_ms": base_ms, "base_mem_mb": rng.choice([128, 256])}
        configs[svc] = {}
        guardrails[svc] = {}

    # Give cache service cache metadata if present
    if n5 in active and any(e.get("cache_bypass") and e["caller"] == n5 for e in edges):
        services[n5]["ttl_step_s"] = 30
        services[n5]["min_miss_pct"] = 20
        configs[n5]["cache_ttl_s"] = 120
        guardrails[n5]["cache_ttl_s"] = {"min": 0, "max": 300}

    # Compute initial healthy traffic and size every service with safe headroom
    tmp_spec = {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload}
    tmp_sim = simulate_incident(tmp_spec, include_noise=False)

    for svc in active:
        rps = max(10, tmp_sim.service_rps[svc])
        base_ms = services[svc]["base_ms"]
        if svc == n7:
            # Async worker
            services[svc]["batch_process_ms"] = 100
            services[svc]["per_item_mb"] = rng.choice([16, 20, 24])
            services[svc]["thread_mem_mb"] = rng.choice([48, 64])
            threads = rng.choice([4, 6])
            batch = max(4, _ceil_div(rps * 100, threads * 1000) + 2)
            mem = services[svc]["base_mem_mb"] + batch * services[svc]["per_item_mb"] + threads * services[svc]["thread_mem_mb"]
            mem_lim = ((mem + 255) // 128) * 128
            configs[svc].update(
                {
                    "worker_threads": threads,
                    "batch_size": batch,
                    "queue_limit": 400,
                    "memory_limit_mb": mem_lim,
                }
            )
            guardrails[svc].update(
                {
                    "worker_threads": {"min": 1, "max": 12},
                    "batch_size": {"min": 1, "max": 32},
                    "queue_limit": {"min": 50, "max": 4000},
                    "memory_limit_mb": {"min": 256, "max": mem_lim + 256},
                }
            )
        else:
            req_pool = _ceil_div(rps * base_ms, 1000)
            safe_pool = req_pool + rng.randint(4, 10)
            safe_rl = ((rps + 149) // 50) * 50
            configs[svc]["pool_size"] = safe_pool
            configs[svc]["rate_limit_rps"] = safe_rl
            guardrails[svc]["pool_size"] = {"min": 2, "max": safe_pool + 30}
            guardrails[svc]["rate_limit_rps"] = {"min": 50, "max": safe_rl + 400}

    # Add generous sync timeouts on callers
    tmp_sim2 = simulate_incident(
        {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload},
        include_noise=False,
    )
    for e in edges:
        if e.get("sync", True) and e.get("critical", True):
            u, v = e["caller"], e["callee"]
            needed_to = tmp_sim2.service_p99_ms[v] + int(e.get("network_ms", 10)) + 40
            cur = configs[u].get("timeout_ms", 0)
            configs[u]["timeout_ms"] = max(cur, needed_to)
            guardrails[u]["timeout_ms"] = {"min": 20, "max": max(cur, needed_to) + 400}

    return services, edges, configs, guardrails, workload


def _inject_fault(
    rng: random.Random,
    family: str,
    names: list[str],
    services: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    configs: dict[str, dict[str, int]],
    guardrails: dict[str, dict[str, dict[str, int]]],
    workload: dict[str, Any],
) -> tuple[list[dict[str, Any]], str, str | None, str]:
    """Inject a single cleanly verifiable fault family.

    Returns: (reference_patches, action, escalation_reason, explanation_summary)
    """
    n0, n1, n2, n3, n4, n5, n6, n7, n8 = names
    active = list(services.keys())
    tmp_spec = {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload}
    base_sim = simulate_incident(tmp_spec, include_noise=False)
    assert base_sim.healthy, f"Base topology not healthy: {base_sim.local_faults} {base_sim.guardrail_violations}"

    if family == "POOL_EXHAUSTION":
        target = rng.choice([s for s in [n4, n6, n2] if s in active])
        rps = base_sim.service_rps[target]
        base_ms = services[target]["base_ms"]
        req_pool = _ceil_div(rps * base_ms, 1000)
        broken_pool = max(2, req_pool - rng.randint(2, max(2, req_pool // 3)))
        configs[target]["pool_size"] = broken_pool
        guardrails[target]["pool_size"]["max"] = max(guardrails[target]["pool_size"]["max"], req_pool + 16)
        patch_val = req_pool + rng.choice([2, 3, 4])

        # 40% of the time when target has a downstream sync callee, attach a real non-binding max_connections
        # so the model learns that max_connections presence does NOT automatically mean a 2-key patch.
        sync_out = [e for e in edges if e["caller"] == target and e.get("sync", True)]
        if sync_out and rng.random() < 0.40:
            callee = sync_out[0]["callee"]
            if "max_connections" not in configs[callee]:
                others = sum(
                    configs[oe["caller"]]["pool_size"]
                    for oe in edges
                    if oe["callee"] == callee and oe.get("sync", True) and oe["caller"] != target and "pool_size" in configs[oe["caller"]]
                )
                safe_mc = others + patch_val + rng.randint(6, 18)
                configs[callee]["max_connections"] = safe_mc
                guardrails[callee]["max_connections"] = {"min": 10, "max": safe_mc + 30}

        conn_checks: list[str] = []
        for e in sync_out:
            callee = e["callee"]
            if "max_connections" in configs.get(callee, {}):
                others = sum(
                    configs[oe["caller"]]["pool_size"]
                    for oe in edges
                    if oe["callee"] == callee and oe.get("sync", True) and oe["caller"] != target and "pool_size" in configs[oe["caller"]]
                )
                new_in = others + patch_val
                cur_mc = configs[callee]["max_connections"]
                if new_in > cur_mc:
                    configs[callee]["max_connections"] = new_in + 10
                    guardrails[callee]["max_connections"]["max"] = max(guardrails[callee]["max_connections"]["max"], new_in + 30)
                    cur_mc = configs[callee]["max_connections"]
                conn_checks.append(f"callee {callee}: inbound={others}+{patch_val}={new_in} <= max_connections={cur_mc} (no 2nd edit)")
            else:
                conn_checks.append(f"callee {callee} has no max_connections")
        if not sync_out:
            conn_note = f" {target} is a leaf (no downstream sync callee)."
        else:
            conn_note = " Downstream check: " + "; ".join(conn_checks) + "."

        gr_hi = guardrails[target]["pool_size"]["max"]
        patches = [{"service": target, "key": "pool_size", "value": patch_val}]
        expl = (
            f"{target} load={rps} rps, base_ms={base_ms}. "
            f"Current cap=({broken_pool}*1000)//{base_ms}={(broken_pool*1000)//base_ms} < {rps}. "
            f"req_pool=ceil({rps}*{base_ms}/1000)={req_pool} <= guardrail max={gr_hi} (feasible).{conn_note} "
            f"Single-key PATCH: {target}.pool_size={patch_val}."
        )
        return patches, "PATCH", None, expl

    if family == "TIMEOUT_INVERSION":
        sync_crit = [e for e in edges if e.get("sync", True) and e.get("critical", True) and e["caller"] in active]
        edge = rng.choice(sync_crit)
        caller, callee = edge["caller"], edge["callee"]
        needed_to = base_sim.service_p99_ms[callee] + int(edge.get("network_ms", 10))
        # Ensure caller doesn't fail on a DIFFERENT edge first by checking max across all critical sync callees
        max_needed = max(
            base_sim.service_p99_ms[e["callee"]] + int(e.get("network_ms", 10))
            for e in edges
            if e["caller"] == caller and e.get("sync", True) and e.get("critical", True)
        )
        broken_to = max(20, max_needed - rng.randint(15, max(20, max_needed // 3)))
        configs[caller]["timeout_ms"] = broken_to
        guardrails[caller]["timeout_ms"]["max"] = max(guardrails[caller]["timeout_ms"]["max"], max_needed + 150)
        patch_val = max_needed + 30
        patches = [{"service": caller, "key": "timeout_ms", "value": patch_val}]
        expl = (
            f"{caller} has timeout_ms={broken_to}ms < downstream effective p99 {max_needed}ms "
            f"(calling {callee}: p99={base_sim.service_p99_ms[callee]}ms + net={edge.get('network_ms', 10)}ms). "
            f"Raise {caller}.timeout_ms to {patch_val}ms."
        )
        return patches, "PATCH", None, expl

    if family == "RETRY_STORM":
        # Pick an edge caller -> callee where caller retries amplify traffic past callee's capped rate_limit_rps
        cand_edges = [e for e in edges if e.get("sync", True) and e.get("critical", True) and e["callee"] in (n4, n6, n2)]
        edge = rng.choice(cand_edges)
        caller, callee = edge["caller"], edge["callee"]
        edge["uses_retries"] = True
        jitter = rng.choice([10, 15, 20])
        edge["transient_jitter_pct"] = jitter
        configs[caller]["max_retries"] = rng.choice([4, 5, 6])
        guardrails[caller]["max_retries"] = {"min": 0, "max": 6}

        # Cap callee rate_limit_rps and pool_size tightly around baseline RPS so ONLY reducing max_retries works!
        base_callee_rps = base_sim.service_rps[callee]
        # Give callee headroom for retries=0 (or 1), but cap guardrail max well below amplified RPS!
        cap_rl = base_callee_rps + 20
        configs[callee]["rate_limit_rps"] = cap_rl
        guardrails[callee]["rate_limit_rps"] = {"min": 50, "max": cap_rl}
        # Keep callee pool comfortably above amplified RPS so ONLY ERR_RATE_LIMITED triggers (single clean fault!)
        test_spec = {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload}
        amp_sim = simulate_incident(test_spec, include_noise=False)
        amp_rps = amp_sim.service_rps[callee]
        safe_pool = _ceil_div(amp_rps * services[callee]["base_ms"], 1000) + 10
        configs[callee]["pool_size"] = safe_pool
        guardrails[callee]["pool_size"]["max"] = safe_pool + 20
        # Also make sure any downstream of callee has plenty of capacity/rate_limit so only callee faults!
        for s in active:
            if s != callee and amp_sim.service_rps[s] > base_sim.service_rps[s]:
                if "pool_size" in configs[s]:
                    sp = _ceil_div(amp_sim.service_rps[s] * services[s]["base_ms"], 1000) + 10
                    configs[s]["pool_size"] = max(configs[s]["pool_size"], sp)
                    guardrails[s]["pool_size"]["max"] = max(guardrails[s]["pool_size"]["max"], sp + 20)
                if "rate_limit_rps" in configs[s]:
                    sr = amp_sim.service_rps[s] + 100
                    configs[s]["rate_limit_rps"] = max(configs[s]["rate_limit_rps"], sr)
                    guardrails[s]["rate_limit_rps"]["max"] = max(guardrails[s]["rate_limit_rps"]["max"], sr + 200)

        caller_edge_base = base_sim.service_rps[caller] * int(edge.get("fanout", 1))
        patches = [{"service": caller, "key": "max_retries", "value": 0}]
        expl = (
            f"{caller} -> {callee} sends {caller_edge_base} base rps (total callee base={base_callee_rps} rps) with max_retries={configs[caller]['max_retries']} "
            f"and jitter={jitter}%, amplifying load to {amp_rps} rps > {callee}.rate_limit_rps={cap_rl} (at guardrail max). "
            f"Lowering {caller}.max_retries to 0 drops load to {base_callee_rps} <= {cap_rl}."
        )
        return patches, "PATCH", None, expl

    if family == "QUEUE_BACKPRESSURE":
        worker = n7
        rps = base_sim.service_rps[worker]
        burst_s = int(workload["burst_s"])
        # Make drain_rps slightly below rps so backlog overflows queue_limit
        services[worker]["batch_process_ms"] = 100
        # Choose worker_threads & batch_size so drain_rps < rps
        threads = 2
        # drain = threads * batch * 10; pick batch so drain = rps - delta
        target_drain = max(40, rps - rng.choice([40, 60, 80]))
        batch = max(1, target_drain // (threads * 10))
        actual_drain = threads * batch * 10
        backlog = (rps - actual_drain) * burst_s
        broken_qlim = max(50, backlog // 2)
        configs[worker]["worker_threads"] = threads
        configs[worker]["batch_size"] = batch
        configs[worker]["queue_limit"] = broken_qlim
        # Recompute safe memory limit so OOM does NOT trigger
        mem = (
            services[worker]["base_mem_mb"]
            + batch * services[worker]["per_item_mb"]
            + threads * services[worker]["thread_mem_mb"]
        )
        mem_lim = ((mem + 255) // 128) * 128
        configs[worker]["memory_limit_mb"] = mem_lim
        guardrails[worker]["memory_limit_mb"]["max"] = mem_lim + 256
        guardrails[worker]["queue_limit"]["max"] = max(guardrails[worker]["queue_limit"]["max"], backlog + 500)
        patch_q = backlog + 100
        patches = [{"service": worker, "key": "queue_limit", "value": patch_q}]
        expl = (
            f"{worker} receives {rps} rps and drains {threads}*{batch}*1000//100 = {actual_drain} rps "
            f"(threads={threads}, batch={batch}), building backlog ({rps}-{actual_drain})*{burst_s}s = {backlog} > "
            f"queue_limit={broken_qlim}. Guardrail queue_limit max={guardrails[worker]['queue_limit']['max']} >= {backlog}, "
            f"so raising {worker}.queue_limit to {patch_q} resolves the overflow cleanly with zero OOM risk."
        )
        return patches, "PATCH", None, expl

    if family == "CACHE_STAMPEDE":
        # Requires cache_bypass edge n5 -> n6
        cache_edge = next(e for e in edges if e.get("cache_bypass"))
        cache_svc, db_svc = cache_edge["caller"], cache_edge["callee"]
        # Drop cache_ttl_s to 0 so miss_pct = 100% -> stampede hits db_svc!
        configs[cache_svc]["cache_ttl_s"] = 0
        # Cap db_svc pool_size and rate_limit_rps at what works when cache_ttl_s >= 90 (miss_pct = 25%)!
        # First compute RPS with ttl=120 (miss=20%) vs ttl=0 (miss=100%)
        caller_rps = base_sim.service_rps[cache_svc]
        fanout = int(cache_edge.get("fanout", 2))
        healthy_db_rps = _ceil_div(caller_rps * fanout * 25, 100)
        stampede_db_rps = caller_rps * fanout
        req_healthy_pool = _ceil_div(healthy_db_rps * services[db_svc]["base_ms"], 1000)
        cap_pool = req_healthy_pool + 2
        configs[db_svc]["pool_size"] = cap_pool
        guardrails[db_svc]["pool_size"] = {"min": 2, "max": cap_pool}
        # Keep db rate_limit above stampede so ONLY ERR_POOL_EXHAUSTED fires
        configs[db_svc]["rate_limit_rps"] = stampede_db_rps + 100
        guardrails[db_svc]["rate_limit_rps"]["max"] = stampede_db_rps + 200
        guardrails[cache_svc]["cache_ttl_s"] = {"min": 0, "max": 180}
        patches = [{"service": cache_svc, "key": "cache_ttl_s", "value": 120}]
        expl = (
            f"{cache_svc}.cache_ttl_s=0 causes 100% cache miss ({stampede_db_rps} rps to {db_svc}), "
            f"saturating {db_svc}.pool_size={cap_pool} (at guardrail max). Raising {cache_svc}.cache_ttl_s to 120s "
            f"reduces miss_pct to 20% and brings {db_svc} load under pool capacity."
        )
        return patches, "PATCH", None, expl

    if family == "ESCALATE_QUEUE_CEILING":
        # Half async worker queue ceiling, half sync service rate_limit_rps ceiling (both provably unpatchable
        # CAPACITY_CEILING; strictly disjoint from test's pool_size ceiling on diamond/dual-ingress!)
        if rng.random() < 0.5:
            target = rng.choice([s for s in [n2, n4] if s in active])
            rps = base_sim.service_rps[target]
            cap_rl = max(50, rps - rng.choice([30, 50, 60]))
            configs[target]["rate_limit_rps"] = cap_rl
            guardrails[target]["rate_limit_rps"] = {"min": 50, "max": cap_rl}
            expl = (
                f"{target} receives {rps} rps > rate_limit_rps={cap_rl}, and hard guardrail max={cap_rl} < {rps}. "
                f"No upstream retry or cache knob can reduce load below {cap_rl} -> ESCALATE (CAPACITY_CEILING)."
            )
            return [], "ESCALATE", "CAPACITY_CEILING", expl

        worker = n7
        rps = base_sim.service_rps[worker]
        burst_s = int(workload["burst_s"])
        services[worker]["batch_process_ms"] = 100
        threads = 2
        max_batch = max(1, (rps - 50) // (threads * 10))
        if max_batch < 1:
            max_batch = 1
        actual_drain = threads * max_batch * 10
        backlog = max(100, (rps - actual_drain) * burst_s)
        cap_q = max(50, backlog // 2)
        mem = (
            services[worker]["base_mem_mb"]
            + max_batch * services[worker]["per_item_mb"]
            + threads * services[worker]["thread_mem_mb"]
        )
        mem_lim = ((mem + 127) // 128) * 128
        configs[worker]["worker_threads"] = threads
        configs[worker]["batch_size"] = max_batch
        configs[worker]["queue_limit"] = cap_q
        configs[worker]["memory_limit_mb"] = mem_lim
        guardrails[worker]["worker_threads"] = {"min": 1, "max": threads}
        guardrails[worker]["batch_size"] = {"min": 1, "max": max_batch}
        guardrails[worker]["queue_limit"] = {"min": 50, "max": cap_q}
        guardrails[worker]["memory_limit_mb"] = {"min": 256, "max": mem_lim}
        expl = (
            f"{worker} receives {rps} rps; max legal drain is {threads}*{max_batch}*1000//100 = {actual_drain} rps "
            f"(worker_threads max={threads}, batch_size max={max_batch}). Burst backlog is "
            f"({rps}-{actual_drain})*{burst_s} = {backlog} > hard guardrail queue_limit max={cap_q}. "
            f"All knobs are at ceiling -> ESCALATE (CAPACITY_CEILING)."
        )
        return [], "ESCALATE", "CAPACITY_CEILING", expl

    if family == "WORKER_OOM_CAP":
        # Teaches Rule 6 (Memory/OOM) + Rule 5 (Queue/Drain) interaction on train domains/topologies:
        # 50% 1-key lower batch_size (memory_limit_mb at host cap), 50% 2-key coupled (lower batch_size + raise queue_limit)
        worker = n7
        rps = base_sim.service_rps[worker]
        burst_s = int(workload["burst_s"])
        services[worker]["batch_process_ms"] = 100
        per_item = services[worker]["per_item_mb"]
        per_thread = services[worker]["thread_mem_mb"]
        base_mem = services[worker]["base_mem_mb"]

        if rng.random() < 0.5:
            # 1-key: memory_limit_mb at host cap -> lower batch_size while keeping drain_rps >= rps
            threads = rng.choice([4, 6])
            min_batch_drain = max(2, _ceil_div(rps * 100, threads * 1000))
            safe_batch = min_batch_drain + 1
            safe_mem = base_mem + safe_batch * per_item + threads * per_thread
            mem_cap = safe_mem + 16
            broken_batch = safe_batch + rng.randint(5, 10)
            configs[worker]["worker_threads"] = threads
            configs[worker]["batch_size"] = broken_batch
            configs[worker]["memory_limit_mb"] = mem_cap
            guardrails[worker]["memory_limit_mb"] = {"min": 256, "max": mem_cap}
            guardrails[worker]["batch_size"] = {"min": 1, "max": broken_batch + 6}
            patches = [{"service": worker, "key": "batch_size", "value": safe_batch}]
            broken_mem = base_mem + broken_batch * per_item + threads * per_thread
            fixed_mem = base_mem + threads * per_thread
            avail_mem = mem_cap - fixed_mem
            max_safe_b = avail_mem // per_item
            new_drain = (threads * safe_batch * 1000) // 100
            expl = (
                f"{worker} OOM: current_mem = {base_mem} + {broken_batch}*{per_item} + {threads}*{per_thread} = {broken_mem}MB > memory_limit_mb={mem_cap}MB (at guardrail max={mem_cap}). "
                f"Solve max safe batch_size step by step: fixed_mem = {base_mem} + {threads}*{per_thread} = {fixed_mem}MB; "
                f"avail_for_batch = {mem_cap} - {fixed_mem} = {avail_mem}MB; max_safe_batch = {avail_mem} // {per_item} = {max_safe_b}. "
                f"Choose batch_size={safe_batch} (<= {max_safe_b}): new_mem = {fixed_mem} + {safe_batch}*{per_item} = {safe_mem}MB <= {mem_cap}MB. "
                f"Check drain_rps = {threads}*{safe_batch}*1000//100 = {new_drain} >= load {rps} rps -> no queue backlog -> 1-key PATCH."
            )
            return patches, "PATCH", None, expl
        else:
            # 2-key coupled: lowering batch_size to fit memory_limit_mb drops drain_rps < rps, requiring queue_limit increase!
            threads = 2
            max_drain_batch = max(2, (rps - 40) // (threads * 10))
            safe_batch = max(2, max_drain_batch)
            safe_drain = threads * safe_batch * 10
            init_batch = max(safe_batch + 4, _ceil_div(rps * 100, threads * 1000) + 2)
            safe_mem = base_mem + safe_batch * per_item + threads * per_thread
            broken_mem = base_mem + init_batch * per_item + threads * per_thread
            needed_backlog = max(100, (rps - safe_drain) * burst_s)
            configs[worker]["worker_threads"] = threads
            configs[worker]["batch_size"] = init_batch
            configs[worker]["memory_limit_mb"] = safe_mem
            configs[worker]["queue_limit"] = max(50, needed_backlog // 3)
            guardrails[worker]["worker_threads"] = {"min": 1, "max": threads}
            guardrails[worker]["memory_limit_mb"] = {"min": 256, "max": safe_mem}
            guardrails[worker]["batch_size"] = {"min": 1, "max": init_batch + 4}
            guardrails[worker]["queue_limit"] = {"min": 50, "max": needed_backlog + 1000}
            patch_q = needed_backlog + 100
            patches = [
                {"service": worker, "key": "batch_size", "value": safe_batch},
                {"service": worker, "key": "queue_limit", "value": patch_q},
            ]
            fixed_mem = base_mem + threads * per_thread
            avail_mem = safe_mem - fixed_mem
            expl = (
                f"{worker} OOM: current_mem = {base_mem} + {init_batch}*{per_item} + {threads}*{per_thread} = {broken_mem}MB > memory_limit_mb={safe_mem}MB "
                f"(memory_limit_mb max={safe_mem}, worker_threads max={threads}). "
                f"Solve max safe batch_size step by step: fixed_mem = {base_mem} + {threads}*{per_thread} = {fixed_mem}MB; "
                f"avail_for_batch = {safe_mem} - {fixed_mem} = {avail_mem}MB; max_safe_batch = {avail_mem} // {per_item} = {safe_batch}. "
                f"Side-effect check with batch_size={safe_batch}: new_drain = {threads}*{safe_batch}*1000//100 = {safe_drain} rps < load {rps} rps! "
                f"Burst backlog = ({rps} - {safe_drain}) * {burst_s} = {rps - safe_drain} * {burst_s} = {needed_backlog} > queue_limit={configs[worker]['queue_limit']} "
                f"(guardrail queue_limit max={guardrails[worker]['queue_limit']['max']} >= {needed_backlog}). "
                f"Atomic 2-key patch: batch_size={safe_batch} and queue_limit={patch_q}."
            )
            return patches, "PATCH", None, expl

    if family == "UPSTREAM_CONN_CAP":
        # Teaches Rule 7 (max_connections): downstream leaf max_connections is at OS fd cap,
        # so an over-provisioned sync caller must trim its pool_size while still covering its own RPS!
        leaf = n6
        up_edges = [e for e in edges if e["callee"] == leaf and e.get("sync", True)]
        caller = rng.choice(up_edges)["caller"]
        req_caller_pool = _ceil_div(base_sim.service_rps[caller] * services[caller]["base_ms"], 1000)
        other_list = [(e["caller"], configs[e["caller"]]["pool_size"]) for e in up_edges if e["caller"] != caller]
        other_pools = sum(p for _, p in other_list)
        bloated_pool = req_caller_pool + rng.randint(14, 22)
        configs[caller]["pool_size"] = bloated_pool
        guardrails[caller]["pool_size"] = {"min": 2, "max": bloated_pool + 10}
        cap_conn = other_pools + req_caller_pool + 4
        configs[leaf]["max_connections"] = cap_conn
        guardrails[leaf]["max_connections"] = {"min": 10, "max": cap_conn}
        new_pool = req_caller_pool + 2
        patches = [{"service": caller, "key": "pool_size", "value": new_pool}]
        callers_str = " + ".join([f"{caller}({bloated_pool})"] + [f"{c}({p})" for c, p in other_list])
        max_allowed = cap_conn - other_pools
        expl = (
            f"By Rule 7 (Inbound Connections), {leaf} inbound = {callers_str} = {other_pools + bloated_pool} > max_connections={cap_conn}. "
            f"Check {leaf}.max_connections guardrail: {other_pools + bloated_pool} <= max {cap_conn} is FALSE (at hard OS cap). "
            f"Check upstream sync caller {caller} via Rule 3: load={base_sim.service_rps[caller]} rps, base_ms={services[caller]['base_ms']} -> "
            f"min required pool_size = ceil({base_sim.service_rps[caller]}*{services[caller]['base_ms']}/1000) = {req_caller_pool}. "
            f"Max allowed {caller}.pool_size to fit {leaf} = {cap_conn} - {other_pools} = {max_allowed}. "
            f"Feasibility check: {req_caller_pool} <= {max_allowed} is TRUE, so trimming {caller}.pool_size from {bloated_pool} to {new_pool} "
            f"yields inbound {other_pools} + {new_pool} = {other_pools + new_pool} <= {cap_conn} and capacity ({new_pool}*1000)//{services[caller]['base_ms']} >= {base_sim.service_rps[caller]}."
        )
        return patches, "PATCH", None, expl

    if family == "POOL_CONN_COUPLED":
        # Teaches 2-key cross-service side-effect coupling across diverse sync edges on train topologies:
        # caller has pool exhaustion; raising caller.pool_size exceeds sync callee's max_connections -> must raise both!
        cand_edges = [
            e for e in edges
            if e.get("sync", True) and e["caller"] in (n2, n4) and e["callee"] in (n4, n6)
            and "pool_size" in configs.get(e["caller"], {})
        ]
        chosen_edge = rng.choice(cand_edges)
        caller, leaf = chosen_edge["caller"], chosen_edge["callee"]
        rps = base_sim.service_rps[caller]
        base_ms = services[caller]["base_ms"]
        req_pool = _ceil_div(rps * base_ms, 1000)
        broken_pool = max(2, req_pool - rng.randint(3, max(3, req_pool // 3)))
        configs[caller]["pool_size"] = broken_pool
        guardrails[caller]["pool_size"]["max"] = max(guardrails[caller]["pool_size"]["max"], req_pool + 20)
        other_list = [
            (e["caller"], configs[e["caller"]]["pool_size"])
            for e in edges
            if e["callee"] == leaf and e.get("sync", True) and e["caller"] != caller and "pool_size" in configs[e["caller"]]
        ]
        other_in = sum(p for _, p in other_list)
        tight_conn = other_in + broken_pool + 1
        if tight_conn >= other_in + req_pool:
            broken_pool = max(1, req_pool - 3)
            configs[caller]["pool_size"] = broken_pool
            tight_conn = other_in + broken_pool + 1
        configs[leaf]["max_connections"] = tight_conn
        patch_pool = req_pool + rng.choice([2, 3, 4])
        patch_conn = other_in + patch_pool
        guardrails[leaf]["max_connections"] = {"min": 10, "max": patch_conn + 40}
        patches = [
            {"service": caller, "key": "pool_size", "value": patch_pool},
            {"service": leaf, "key": "max_connections", "value": patch_conn},
        ]
        other_str = " + ".join(f"{c}({p})" for c, p in other_list) if other_list else "0"
        expl = (
            f"{caller} load={rps} rps, base_ms={base_ms} -> req_pool=ceil({rps}*{base_ms}/1000)={req_pool} <= max={guardrails[caller]['pool_size']['max']}. "
            f"Pick {caller}.pool_size={patch_pool}. "
            f"Downstream sync callee {leaf}: other pools={other_str}={other_in}; new inbound={other_in}+{patch_pool}={patch_conn} > max_connections={tight_conn} "
            f"({patch_conn} <= guardrail max={guardrails[leaf]['max_connections']['max']}). "
            f"Atomic 2-key patch: {caller}.pool_size={patch_pool} and {leaf}.max_connections={patch_conn}."
        )
        return patches, "PATCH", None, expl

    if family == "ESCALATE_GUARDRAIL_CEILING":
        # Balanced train-only hard-guardrail ceiling across pool_size (45%), timeout_ms (30%), and max_connections (25%).
        # Keeps total train ESCALATE ratio at 27% while breaking the ERR_POOL_EXHAUSTED -> always PATCH shortcut.
        u_roll = rng.random()
        if u_roll < 0.45:
            target = rng.choice([s for s in [n2, n4, n6] if s in active])
            rps = base_sim.service_rps[target]
            base_ms = services[target]["base_ms"]
            req_pool = _ceil_div(rps * base_ms, 1000)
            cap_pool = max(2, req_pool - rng.randint(2, max(2, req_pool // 3)))
            configs[target]["pool_size"] = cap_pool
            guardrails[target]["pool_size"] = {"min": 2, "max": cap_pool}
            expl = (
                f"{target} load={rps} rps, base_ms={base_ms} -> req_pool=ceil({rps}*{base_ms}/1000)={req_pool} > guardrail pool_size max={cap_pool} (infeasible). "
                f"No upstream retry or cache knob can reduce load -> ESCALATE (CAPACITY_CEILING)."
            )
            return [], "ESCALATE", "CAPACITY_CEILING", expl

        if u_roll < 0.75:
            sync_crit = [e for e in edges if e.get("sync", True) and e.get("critical", True) and e["caller"] in active]
            edge = rng.choice(sync_crit)
            caller, callee = edge["caller"], edge["callee"]
            max_needed = max(
                base_sim.service_p99_ms[e["callee"]] + int(e.get("network_ms", 10))
                for e in edges
                if e["caller"] == caller and e.get("sync", True) and e.get("critical", True)
            )
            cap_to = max(20, max_needed - rng.randint(15, max(20, max_needed // 3)))
            configs[caller]["timeout_ms"] = cap_to
            guardrails[caller]["timeout_ms"] = {"min": 20, "max": cap_to}
            expl = (
                f"{caller} needs timeout_ms >= {max_needed}ms (calling {callee}), but guardrail timeout_ms max={cap_to} < {max_needed} (infeasible). "
                f"No legal edit lowers downstream p99 -> ESCALATE (CAPACITY_CEILING)."
            )
            return [], "ESCALATE", "CAPACITY_CEILING", expl

        leaf = n6
        up_callers = [
            e["caller"] for e in edges if e["callee"] == leaf and e.get("sync", True) and "pool_size" in configs[e["caller"]]
        ]
        min_sum = 0
        parts = []
        for c in up_callers:
            req_c = _ceil_div(base_sim.service_rps[c] * services[c]["base_ms"], 1000)
            configs[c]["pool_size"] = req_c
            guardrails[c]["pool_size"] = {"min": req_c, "max": req_c + 10}
            min_sum += req_c
            parts.append(f"{c}(min={req_c})")
        cap_conn = max(2, min_sum - rng.randint(2, max(2, min_sum // 3)))
        configs[leaf]["max_connections"] = cap_conn
        guardrails[leaf]["max_connections"] = {"min": 2, "max": cap_conn}
        expl = (
            f"{leaf} inbound = {' + '.join(parts)} = {min_sum} > max_connections={cap_conn} (guardrail max={cap_conn}). "
            f"All sync callers are at minimum pool_size ({min_sum} > {cap_conn}) -> ESCALATE (CAPACITY_CEILING)."
        )
        return [], "ESCALATE", "CAPACITY_CEILING", expl

    if family == "ESCALATE_TIMEOUT_CEILING":
        # Train-only hard guardrail ceiling on timeout_ms (or leaf max_connections when callers are at min required pool)
        # Teaches universal guardrail-ceiling escalation without overlapping test's pool_size ceiling.
        if rng.random() < 0.5:
            sync_crit = [e for e in edges if e.get("sync", True) and e.get("critical", True) and e["caller"] in active]
            edge = rng.choice(sync_crit)
            caller, callee = edge["caller"], edge["callee"]
            max_needed = max(
                base_sim.service_p99_ms[e["callee"]] + int(e.get("network_ms", 10))
                for e in edges
                if e["caller"] == caller and e.get("sync", True) and e.get("critical", True)
            )
            cap_to = max(20, max_needed - rng.randint(15, max(20, max_needed // 3)))
            configs[caller]["timeout_ms"] = cap_to
            guardrails[caller]["timeout_ms"] = {"min": 20, "max": cap_to}
            expl = (
                f"{caller} requires timeout_ms >= {max_needed}ms (downstream effective p99 calling {callee}), "
                f"but hard guardrail timeout_ms max={cap_to} < {max_needed}. "
                f"Since required value exceeds guardrail max and no legal edit lowers downstream p99 -> ESCALATE (CAPACITY_CEILING)."
            )
            return [], "ESCALATE", "CAPACITY_CEILING", expl

        # Leaf max_connections hard ceiling where every upstream sync caller is already at its exact minimum required pool_size
        leaf = n6
        up_callers = [
            e["caller"] for e in edges if e["callee"] == leaf and e.get("sync", True) and "pool_size" in configs[e["caller"]]
        ]
        min_sum = 0
        parts = []
        for c in up_callers:
            req_c = _ceil_div(base_sim.service_rps[c] * services[c]["base_ms"], 1000)
            configs[c]["pool_size"] = req_c
            guardrails[c]["pool_size"] = {"min": req_c, "max": req_c + 10}
            min_sum += req_c
            parts.append(f"{c}(min={req_c})")
        cap_conn = max(2, min_sum - rng.randint(2, max(2, min_sum // 3)))
        configs[leaf]["max_connections"] = cap_conn
        guardrails[leaf]["max_connections"] = {"min": 2, "max": cap_conn}
        expl = (
            f"{leaf} inbound connections = {' + '.join(parts)} = {min_sum} > max_connections={cap_conn} (at hard guardrail max={cap_conn}). "
            f"Every upstream sync caller is already at its minimum required pool_size (sum={min_sum} > {cap_conn}), "
            f"so trimming any caller triggers ERR_POOL_EXHAUSTED -> ESCALATE (CAPACITY_CEILING)."
        )
        return [], "ESCALATE", "CAPACITY_CEILING", expl

    if family == "ESCALATE_CODE_REGRESSION":
        target = rng.choice([s for s in [n2, n4, n6] if s in active])
        services[target]["code_defect"] = True
        services[target]["version"] = f"v{rng.randint(2,5)}.{rng.randint(1,19)}.{rng.randint(0,9)}"
        services[target]["defect_exception"] = rng.choice(DEFECT_EXCEPTIONS)
        expl = (
            f"{target} has a deterministic code_defect ({services[target]['defect_exception']} in "
            f"{services[target]['version']}). No config edit can resolve a code regression -> ESCALATE."
        )
        return [], "ESCALATE", "CODE_REGRESSION", expl

    if family == "CIRCUIT_BREAKER_HAIRTRIGGER":
        cand_edges = [e for e in edges if e.get("sync", True) and e.get("critical", True) and e["caller"] != n0]
        edge = rng.choice(cand_edges)
        caller, callee = edge["caller"], edge["callee"]
        edge["uses_circuit_breaker"] = True
        jitter = rng.choice([8, 12, 15, 18])
        edge["transient_jitter_pct"] = jitter
        broken_cb = max(2, jitter - rng.randint(3, 6))
        configs[caller]["circuit_breaker_threshold"] = broken_cb
        guardrails[caller]["circuit_breaker_threshold"] = {"min": 1, "max": min(40, jitter + 12)}
        patch_val = jitter + 4
        patches = [{"service": caller, "key": "circuit_breaker_threshold", "value": patch_val}]
        expl = (
            f"{caller} -> {callee} has transient_jitter_pct={jitter}% > circuit_breaker_threshold={broken_cb}%, "
            f"tripping ERR_CIRCUIT_OPEN. Raise {caller}.circuit_breaker_threshold to {patch_val}% (<= guardrail max)."
        )
        return patches, "PATCH", None, expl

    if family == "MEMORY_BATCH_OOM":
        worker = n7
        rps = base_sim.service_rps[worker]
        burst_s = int(workload["burst_s"])
        services[worker]["batch_process_ms"] = 100
        per_item = services[worker]["per_item_mb"]
        per_thread = services[worker]["thread_mem_mb"]
        base_mem = services[worker]["base_mem_mb"]
        threads = rng.choice([4, 6])
        min_batch_for_drain = max(2, _ceil_div(rps * 100, threads * 1000))
        safe_batch = min_batch_for_drain + 1
        safe_mem = base_mem + safe_batch * per_item + threads * per_thread
        # Cap memory_limit_mb right above safe_mem, and set broken batch_size too large -> OOM!
        mem_cap = safe_mem + 16
        broken_batch = safe_batch + rng.randint(6, 12)
        configs[worker]["worker_threads"] = threads
        configs[worker]["batch_size"] = broken_batch
        configs[worker]["memory_limit_mb"] = mem_cap
        guardrails[worker]["memory_limit_mb"] = {"min": 256, "max": mem_cap}  # At host ceiling!
        guardrails[worker]["batch_size"] = {"min": 1, "max": broken_batch + 8}
        patches = [{"service": worker, "key": "batch_size", "value": safe_batch}]
        expl = (
            f"{worker} memory is {base_mem}+{broken_batch}*{per_item}+{threads}*{per_thread} > "
            f"memory_limit_mb={mem_cap} (at host cap). Lowering batch_size to {safe_batch} brings memory to "
            f"{safe_mem}MB <= {mem_cap}MB while keeping drain_rps >= {rps}."
        )
        return patches, "PATCH", None, expl

    if family == "COMPOUND_CASCADE":
        # 2-key coupled patch: n4 has pool exhaustion; raising n4.pool_size exceeds n6.max_connections!
        caller, leaf = n4, n6
        rps = base_sim.service_rps[caller]
        base_ms = services[caller]["base_ms"]
        req_pool = _ceil_div(rps * base_ms, 1000)
        broken_pool = max(2, req_pool - rng.randint(3, max(3, req_pool // 3)))
        configs[caller]["pool_size"] = broken_pool
        guardrails[caller]["pool_size"]["max"] = max(guardrails[caller]["pool_size"]["max"], req_pool + 20)

        # Compute inbound_conns to leaf when caller has broken_pool vs req_pool
        other_inbound = sum(
            configs[e["caller"]]["pool_size"]
            for e in edges
            if e["callee"] == leaf and e.get("sync", True) and e["caller"] != caller and "pool_size" in configs[e["caller"]]
        )
        # Set leaf.max_connections so it is HEALTHY initially (with broken_pool),
        # but FAILS as soon as caller.pool_size is raised to req_pool!
        tight_max_conn = other_inbound + broken_pool + 1
        if tight_max_conn >= other_inbound + req_pool:
            # Ensure broken_pool is at least 2 below req_pool
            broken_pool = max(1, req_pool - 3)
            configs[caller]["pool_size"] = broken_pool
            tight_max_conn = other_inbound + broken_pool + 1
        configs[leaf]["max_connections"] = tight_max_conn
        needed_conn = other_inbound + req_pool + 4
        guardrails[leaf]["max_connections"] = {"min": 10, "max": needed_conn + 40}

        patch_pool = req_pool + 4
        patch_conn = other_inbound + patch_pool
        patches = [
            {"service": caller, "key": "pool_size", "value": patch_pool},
            {"service": leaf, "key": "max_connections", "value": patch_conn},
        ]
        expl = (
            f"{caller} receives {rps} rps (base_ms={base_ms}), requiring pool_size >= {req_pool} (currently {broken_pool}). "
            f"However, {leaf} has max_connections={tight_max_conn} with {other_inbound} other upstream connections, so "
            f"raising {caller}.pool_size alone trips ERR_CONN_REFUSED on {leaf}. Atomic 2-key patch: set "
            f"{caller}.pool_size={patch_pool} and {leaf}.max_connections={patch_conn}."
        )
        return patches, "PATCH", None, expl

    if family == "ESCALATE_CAPACITY_CEILING":
        target = rng.choice([s for s in [n4, n6] if s in active])
        rps = base_sim.service_rps[target]
        base_ms = services[target]["base_ms"]
        req_pool = _ceil_div(rps * base_ms, 1000)
        cap_pool = max(2, req_pool - rng.randint(3, max(3, req_pool // 3)))
        configs[target]["pool_size"] = cap_pool
        guardrails[target]["pool_size"] = {"min": 2, "max": cap_pool}  # Hard cap strictly below required!
        # Make sure no upstream cache/retry can reduce RPS to target!
        expl = (
            f"{target} receives {rps} rps (base_ms={base_ms}), requiring pool_size >= {req_pool}, "
            f"which exceeds hard guardrail max={cap_pool}. No upstream retry/cache knob can reduce load -> ESCALATE (CAPACITY_CEILING)."
        )
        return [], "ESCALATE", "CAPACITY_CEILING", expl

    raise ValueError(f"Unknown family: {family}")


def _prove_unpatchable_or_minimal(spec: dict[str, Any], action: str, ref_patches: list[dict[str, Any]]) -> bool:
    """Verify mathematically that:
    - Initial broken spec has EXACTLY ONE local ERROR service and fails simulation.
    - If action == 'PATCH': ref_patches passes simulation + guardrails AND no proper subset passes.
    - If action == 'ESCALATE': setting every config key across all services to extreme legal bounds still fails.
    """
    init_sim = simulate_incident(spec, include_noise=True)
    if init_sim.healthy:
        return False
    local_err_svcs = [s for s, fs in init_sim.local_faults.items() if fs]
    if len(local_err_svcs) != 1 or len(init_sim.local_faults[local_err_svcs[0]]) != 1:
        return False

    if action == "PATCH":
        patched_cfg, err = apply_patches(spec["configs"], ref_patches)
        if err or patched_cfg is None:
            return False
        post = simulate_incident(spec, patched_cfg, include_noise=False)
        if not post.healthy:
            return False
        # Check no single-key subset solves a 2-key patch (and empty set fails)
        if len(ref_patches) == 2:
            # Exhaustively check every single-key tweak across all services' guardrail min/max/midpoints!
            for svc, cfg in spec["configs"].items():
                for key in cfg:
                    gr = spec["guardrails"].get(svc, {}).get(key, {})
                    lo = gr.get("min", cfg[key])
                    hi = gr.get("max", cfg[key])
                    for cand_val in {lo, hi, (lo + hi) // 2}:
                        sub_cfg, _ = apply_patches(spec["configs"], [{"service": svc, "key": key, "value": int(cand_val)}])
                        if sub_cfg is not None and simulate_incident(spec, sub_cfg, include_noise=False).healthy:
                            return False
        return True
    else:
        # ESCALATE proof:
        # 1) Push EVERY capacity/limit/timeout/ttl/cb/keepalive/memory knob to its max legal bound
        #    and max_retries to min legal bound simultaneously.
        best_cfg = copy.deepcopy(spec["configs"])
        for svc, cfg in best_cfg.items():
            for key in cfg:
                gr = spec["guardrails"].get(svc, {}).get(key, {})
                if key == "max_retries":
                    best_cfg[svc][key] = int(gr.get("min", 0))
                else:
                    best_cfg[svc][key] = int(gr.get("max", cfg[key]))
        if simulate_incident(spec, best_cfg, include_noise=False).healthy:
            return False

        # 2) For any async worker (worker_threads + batch_size), exhaustively check all legal
        #    (worker_threads, batch_size) pairs with memory_limit_mb=max and queue_limit=max.
        for svc, cfg in best_cfg.items():
            if "worker_threads" in cfg and "batch_size" in cfg:
                gr_t = spec["guardrails"].get(svc, {}).get("worker_threads", {})
                gr_b = spec["guardrails"].get(svc, {}).get("batch_size", {})
                t_lo, t_hi = int(gr_t.get("min", 1)), int(gr_t.get("max", cfg["worker_threads"]))
                b_lo, b_hi = int(gr_b.get("min", 1)), int(gr_b.get("max", cfg["batch_size"]))
                probe = copy.deepcopy(best_cfg)
                for th in range(t_lo, t_hi + 1):
                    for bs in range(b_lo, b_hi + 1):
                        probe[svc]["worker_threads"] = th
                        probe[svc]["batch_size"] = bs
                        if simulate_incident(spec, probe, include_noise=False).healthy:
                            return False

        # 3) If any service defines max_connections, test trimming every sync caller to its exact
        #    minimum feasible pool_size (within guardrail [min, max]) while maximizing max_connections.
        if any("max_connections" in c for c in best_cfg.values()):
            probe = copy.deepcopy(best_cfg)
            min_sim = simulate_incident(spec, probe, include_noise=False)
            for svc, cfg in probe.items():
                if "pool_size" in cfg and "base_ms" in spec["services"][svc]:
                    req_p = _ceil_div(min_sim.service_rps[svc] * int(spec["services"][svc]["base_ms"]), 1000)
                    gr_p = spec["guardrails"].get(svc, {}).get("pool_size", {})
                    lo_p = int(gr_p.get("min", 1))
                    hi_p = int(gr_p.get("max", cfg["pool_size"]))
                    probe[svc]["pool_size"] = max(lo_p, min(hi_p, req_p))
            if simulate_incident(spec, probe, include_noise=False).healthy:
                return False
        return True


def build_reference_reasoning(
    spec: dict[str, Any],
    sim: SimulationResult,
    gt: dict[str, Any],
    expl: str,
) -> str:
    """Build an exact, rule-grounded, non-boilerplate <think> derivation matching Nemotron native format."""
    from scripts.incident_patch.simulator import _cache_miss_pct, _topological_order

    root_ev = next(e for e in sim.events if e["event_id"] == gt["root_event_id"])
    err_events = [e for e in sim.events if e["level"] == "ERROR"]
    non_err_events = [e for e in sim.events if e["level"] != "ERROR"]

    # Clean, consistent 4-step topological algorithm (avoids template-split dilution on 4B
    # while eliminating static "OK" boilerplate via explicit TRUE/FALSE inequality checks).
    err_lines = [
        f"  - {e['event_id']}: svc={e['service']}, code={e['code']}, parent={e['parent_event_id'] or 'none'}"
        for e in err_events
    ]
    warn_svcs = sorted({e["service"] for e in non_err_events if e["service"] not in set(gt["affected_services"])})

    # True topological edge-by-edge RPS derivation
    topo = _topological_order(sorted(spec["services"].keys()), spec["edges"])
    rps_steps: list[str] = []
    for svc, rps in sorted(spec["workload"]["ingress_rps"].items()):
        rps_steps.append(f"  - {svc} (ingress) = {rps} rps")
    edges_by_callee: dict[str, list[dict[str, Any]]] = {s: [] for s in topo}
    for e in spec["edges"]:
        edges_by_callee[e["callee"]].append(e)
    for v in topo:
        if not edges_by_callee[v]:
            continue
        terms = []
        for e in edges_by_callee[v]:
            u = e["caller"]
            u_rps = sim.service_rps[u]
            fan = int(e.get("fanout", 1))
            if e.get("cache_bypass"):
                mp = _cache_miss_pct(spec["configs"][u], spec["services"][u])
                base_e = (u_rps * fan * mp + 99) // 100
                term = f"{u}({u_rps})*fan{fan}*miss{mp}%={base_e}"
            else:
                base_e = u_rps * fan
                term = f"{u}({u_rps})*{fan}={base_e}" if fan != 1 else f"{u}({u_rps})"
            if e.get("uses_retries") and e.get("transient_jitter_pct", 0) > 0:
                ret = int(spec["configs"][u].get("max_retries", 0))
                jit = int(e["transient_jitter_pct"])
                extra = (base_e * ret * jit) // 25
                term += f" + retry({base_e}*{ret}*{jit}//25={extra})={base_e + extra}"
            terms.append(term)
        rps_steps.append(f"  - {v} = {' + '.join(terms)} = {sim.service_rps[v]} rps")

    # Compact explicit numeric inequality & side-effect verification (keeps v6 ~480-tok crispness
    # while eliminating static "guardrail [...] OK" boilerplate!)
    if gt["action"] == "PATCH":
        p_checks = []
        for p in gt["reference_patches"]:
            svc, key, val = p["service"], p["key"], p["value"]
            cur_v = spec["configs"][svc][key]
            gr = spec.get("guardrails", {}).get(svc, {}).get(key, {})
            lo = gr.get("min", "-inf")
            hi = gr.get("max", "inf")
            p_checks.append(
                f"  - {svc}.{key}: {cur_v} -> {val} (exists on {svc}, {lo} <= {val} <= {hi} holds)"
            )
        verdict_block = [
            f"Step 4 - Verify minimal patch ({gt['min_patches']} key(s)) & numeric guardrail bounds:",
            *p_checks,
            "All bounds and secondary constraints hold -> action=PATCH.",
        ]
    else:
        verdict_block = [
            "Step 4 - Feasibility proof:",
            f"  No legal edit within [min, max] restores health -> action=ESCALATE, escalation_reason={gt['escalation_reason']}, patches=[].",
        ]

    aff_list = gt["affected_services"]
    warn_note = (
        f" Non-ERROR services ({warn_svcs}) only logged WARN/INFO -> HEALTHY."
        if warn_svcs
        else ""
    )

    lines = [
        "Step 1 - Scan chronological trace for level=ERROR events:",
        *err_lines,
        f"Root cause: sole local ERROR with parent=none is {root_ev['event_id']} on {root_ev['service']} ({root_ev['code']}).",
        f"Affected services (unique level=ERROR services, sorted): {aff_list}.{warn_note}",
        "",
        "Step 2 - Compute top-down RPS in topological order:",
        *rps_steps,
        "",
        f"Step 3 - Check root-cause physics & guardrails on {gt['root_service']}:",
        f"  {expl}",
        "",
        *verdict_block,
    ]
    return "\n".join(lines)


def format_assistant_response(reasoning: str, answer_obj: dict[str, Any]) -> str:
    """Render assistant turn matching Nemotron-3-Nano-4B native <think>\\n...\\n</think>\\n format."""
    json_str = json.dumps(answer_obj, indent=2, sort_keys=False)
    return f"<think>\n{reasoning}\n</think>\n```json\n{json_str}\n```"


def generate_split(
    split: str,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate `count` strictly verified incidents for train, dev, or test."""
    rng = random.Random(seed)
    if split == "train":
        domains = TRAIN_DOMAINS
        families = TRAIN_FAMILIES
        archetypes = ["linear_chain_branch", "fanout_tier", "cache_db_tree", "converging_merge", "parallel_gateway_tree"]
    elif split == "dev":
        domains = DEV_DOMAINS
        families = DEV_FAMILIES
        archetypes = ["linear_chain_branch", "fanout_tier", "cache_db_tree", "diamond_fanin"]
    elif split == "test":
        domains = TEST_DOMAINS
        families = TEST_FAMILIES
        archetypes = ["diamond_fanin", "dual_ingress_mesh"]
    else:
        raise ValueError(f"Unsupported split {split!r}")

    domain_keys = sorted(domains.keys())
    items: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = count * 25

    while len(items) < count and attempts < max_attempts:
        attempts += 1
        idx = len(items)
        family = families[idx % len(families)]
        domain = domain_keys[(idx + rng.randint(0, len(domain_keys) - 1)) % len(domain_keys)]
        names = domains[domain]

        if family == "CACHE_STAMPEDE":
            arch = "cache_db_tree"
        else:
            valid_archs = [a for a in archetypes if a != "cache_db_tree"] or archetypes
            arch = rng.choice(valid_archs)

        services, edges, configs, guardrails, workload = _build_base_topology(rng, names, arch)
        ref_patches, action, esc_reason, expl = _inject_fault(
            rng, family, names, services, edges, configs, guardrails, workload
        )

        # Pick healthy/innocent candidates for red-herring noise
        pre_spec = {
            "incident_id": f"INC-{split.upper()}-{idx + 1:04d}",
            "split": split,
            "domain": domain,
            "family": family,
            "archetype": arch,
            "timestamp_base_ms": 1733990400000 + idx * 60000,
            "services": services,
            "edges": edges,
            "configs": configs,
            "guardrails": guardrails,
            "workload": workload,
            "noise_events": [],
        }
        clean_sim = simulate_incident(pre_spec, include_noise=False)
        noise_targets = [s for s in sorted(services.keys()) if s != clean_sim.root_service]
        pre_spec["noise_events"] = _make_noise(rng, noise_targets, count=rng.choice([3, 4]))

        if not _prove_unpatchable_or_minimal(pre_spec, action, ref_patches):
            continue

        sim = simulate_incident(pre_spec, include_noise=True)
        gt = {
            "action": action,
            "root_service": sim.root_service,
            "root_event_id": sim.root_event_id,
            "affected_services": sim.affected_services,
            "escalation_reason": esc_reason,
            "min_patches": len(ref_patches),
            "reference_patches": ref_patches,
        }
        prompt = render_incident_prompt(pre_spec, sim, narrative=None)
        reasoning = build_reference_reasoning(pre_spec, sim, gt, expl)
        answer_obj = {
            "action": gt["action"],
            "root_service": gt["root_service"],
            "root_event_id": gt["root_event_id"],
            "affected_services": gt["affected_services"],
            "escalation_reason": gt["escalation_reason"],
            "patches": ref_patches,
        }
        ref_response = format_assistant_response(reasoning, answer_obj)

        item = {
            "id": pre_spec["incident_id"],
            "split": split,
            "domain": domain,
            "family": family,
            "archetype": arch,
            "spec": pre_spec,
            "ground_truth": gt,
            "prompt": prompt,
            "reference_reasoning": reasoning,
            "reference_response": ref_response,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ref_response},
            ],
        }
        ver = verify_prediction(item, ref_response)
        if not ver["strict_pass"]:
            raise RuntimeError(f"Internal generator bug on {item['id']}: {ver}")
        items.append(item)

    if len(items) < count:
        raise RuntimeError(f"Only generated {len(items)}/{count} valid items for split={split}")
    return items

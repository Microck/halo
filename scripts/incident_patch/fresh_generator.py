"""Independent organizer-fresh procedural generator for IncidentPatch.

Written with completely distinct domain vocabularies, service topologies,
noise profiles, and four fault families absent from both train and held-out test:
  1. KEEPALIVE_THRASH          (stale TCP keepalive vs downstream idle timeout)
  2. CONCURRENCY_DEADLOCK_CAP  (coupled 2-key OOM + queue-overflow tradeoff)
  3. INBOUND_CONN_SATURATION   (downstream max_connections at OS cap -> trim over-provisioned caller pool)
  4. ESCALATE_EXTERNAL_OUTAGE  (unpatchable third-party provider outage)

Organizers can invoke this module standalone with any fresh RNG seed:
  python3 -m scripts.incident_patch.fresh_generator --count 150 --seed 9999 --out /tmp/fresh.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from scripts.incident_patch.simulator import (
    SYSTEM_PROMPT,
    apply_patches,
    render_incident_prompt,
    simulate_incident,
    verify_prediction,
)

FRESH_DOMAINS: dict[str, list[str]] = {
    "fintech_clearing": [
        "ach-ingress", "wire-router", "settlement-core", "risk-scorer",
        "ledger-writer", "swift-bridge", "clearing-db", "recon-worker", "fx-ticker",
    ],
    "telemetry_ingest": [
        "collector-gw", "otlp-router", "span-normalizer", "metric-parser",
        "shard-writer", "schema-proxy", "tsdb-cluster", "rollup-worker", "alert-preview",
    ],
    "supply_fulfillment": [
        "wms-ingress", "dispatch-hub", "pick-planner", "carrier-rater",
        "label-broker", "dock-relay", "stock-db", "manifest-worker", "eta-badge",
    ],
    "iot_fleet_ctrl": [
        "mqtt-ingress", "device-hub", "shadow-engine", "ota-planner",
        "cmd-dispatcher", "cert-relay", "twin-db", "twin-worker", "geo-preview",
    ],
}

FRESH_FAMILIES = [
    "KEEPALIVE_THRASH",
    "CONCURRENCY_DEADLOCK_CAP",
    "INBOUND_CONN_SATURATION",
    "ESCALATE_EXTERNAL_OUTAGE",
]

FRESH_NOISE = [
    ("INFO", "INFO_LEADER_RENEW", "Raft lease renewed cleanly on standby replica"),
    ("WARN", "WARN_CLOCK_DRIFT", "NTP offset 4ms detected on node; auto-slewing"),
    ("INFO", "INFO_SNAPSHOT_OK", "Incremental WAL checkpoint uploaded to object storage"),
    ("WARN", "WARN_TLS_SESSION_MISS", "TLS session ticket rotated; full handshake completed"),
    ("INFO", "INFO_AUTOSCALE_IDLE", "HPA evaluation steady; replica count unchanged"),
]

EXTERNAL_PROVIDERS = [
    "acme-kyc-api.external",
    "fedwire-gateway.external",
    "global-carrier-edi.external",
    "satellite-ephemeris.external",
]


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _build_fresh_topology(
    rng: random.Random,
    names: list[str],
    layout: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, int]], dict[str, dict[str, dict[str, int]]], dict[str, Any]]:
    s0, s1, s2, s3, s4, s5, s6, s7, s8 = names
    ingress = rng.choice([140, 160, 200, 220, 260])
    burst_s = rng.choice([10, 15, 20])

    if layout == "tiered_hub_spoke":
        active = [s0, s1, s2, s3, s4, s6, s7, s8]
        edges = [
            {"caller": s0, "callee": s1, "sync": True, "critical": True, "fanout": 1, "network_ms": 8},
            {"caller": s1, "callee": s2, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s1, "callee": s3, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": s2, "callee": s4, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s3, "callee": s4, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s4, "callee": s6, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": s2, "callee": s7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": s1, "callee": s8, "sync": True, "critical": False, "fanout": 1, "network_ms": 8},
        ]
        workload = {"ingress_rps": {s0: ingress}, "burst_s": burst_s, "sla_p99_ms": 720}
    else:  # multi_region_relay
        active = [s0, s1, s2, s3, s4, s5, s6, s7, s8]
        edges = [
            {"caller": s0, "callee": s1, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s1, "callee": s2, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": s2, "callee": s5, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s5, "callee": s6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s1, "callee": s3, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s3, "callee": s4, "sync": True, "critical": True, "fanout": 1, "network_ms": 12},
            {"caller": s4, "callee": s6, "sync": True, "critical": True, "fanout": 1, "network_ms": 10},
            {"caller": s3, "callee": s7, "sync": False, "critical": True, "fanout": 1, "network_ms": 5},
            {"caller": s0, "callee": s8, "sync": True, "critical": False, "fanout": 1, "network_ms": 10},
        ]
        workload = {"ingress_rps": {s0: ingress}, "burst_s": burst_s, "sla_p99_ms": 750}

    services: dict[str, dict[str, Any]] = {}
    configs: dict[str, dict[str, int]] = {}
    guardrails: dict[str, dict[str, dict[str, int]]] = {}

    for svc in active:
        base_ms = rng.choice([20, 25, 40, 50])
        services[svc] = {"base_ms": base_ms, "base_mem_mb": rng.choice([128, 192, 256])}
        configs[svc] = {}
        guardrails[svc] = {}

    tmp_sim = simulate_incident(
        {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload},
        include_noise=False,
    )

    for svc in active:
        rps = max(10, tmp_sim.service_rps[svc])
        base_ms = services[svc]["base_ms"]
        if svc == s7:
            services[svc]["batch_process_ms"] = 100
            services[svc]["per_item_mb"] = rng.choice([20, 24, 32])
            services[svc]["thread_mem_mb"] = rng.choice([48, 64])
            threads = rng.choice([3, 4])
            batch = max(4, _cdiv(rps * 100, threads * 1000) + 2)
            mem = services[svc]["base_mem_mb"] + batch * services[svc]["per_item_mb"] + threads * services[svc]["thread_mem_mb"]
            mem_lim = ((mem + 255) // 128) * 128
            configs[svc].update(
                {
                    "worker_threads": threads,
                    "batch_size": batch,
                    "queue_limit": 500,
                    "memory_limit_mb": mem_lim,
                }
            )
            guardrails[svc].update(
                {
                    "worker_threads": {"min": 1, "max": 8},
                    "batch_size": {"min": 1, "max": 40},
                    "queue_limit": {"min": 50, "max": 6000},
                    "memory_limit_mb": {"min": 256, "max": mem_lim + 256},
                }
            )
        else:
            req_pool = _cdiv(rps * base_ms, 1000)
            safe_pool = req_pool + rng.randint(5, 10)
            safe_rl = ((rps + 149) // 50) * 50
            configs[svc]["pool_size"] = safe_pool
            configs[svc]["rate_limit_rps"] = safe_rl
            guardrails[svc]["pool_size"] = {"min": 2, "max": safe_pool + 30}
            guardrails[svc]["rate_limit_rps"] = {"min": 50, "max": safe_rl + 400}

    tmp_sim2 = simulate_incident(
        {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload},
        include_noise=False,
    )
    for e in edges:
        if e.get("sync", True) and e.get("critical", True):
            u, v = e["caller"], e["callee"]
            needed_to = tmp_sim2.service_p99_ms[v] + int(e.get("network_ms", 10)) + 45
            cur = configs[u].get("timeout_ms", 0)
            configs[u]["timeout_ms"] = max(cur, needed_to)
            guardrails[u]["timeout_ms"] = {"min": 20, "max": max(cur, needed_to) + 400}

    return services, edges, configs, guardrails, workload


def _verify_fresh_item(spec: dict[str, Any], action: str, ref_patches: list[dict[str, Any]]) -> bool:
    init_sim = simulate_incident(spec, include_noise=True)
    if init_sim.healthy:
        return False
    local_svcs = [s for s, fs in init_sim.local_faults.items() if fs]
    if len(local_svcs) != 1 or len(init_sim.local_faults[local_svcs[0]]) != 1:
        return False

    if action == "PATCH":
        patched_cfg, err = apply_patches(spec["configs"], ref_patches)
        if err or patched_cfg is None:
            return False
        if not simulate_incident(spec, patched_cfg, include_noise=False).healthy:
            return False
        if len(ref_patches) == 2:
            for svc, cfg in spec["configs"].items():
                for key in cfg:
                    gr = spec["guardrails"].get(svc, {}).get(key, {})
                    lo = gr.get("min", cfg[key])
                    hi = gr.get("max", cfg[key])
                    for cand in {lo, hi, (lo + hi) // 2}:
                        sub_cfg, _ = apply_patches(spec["configs"], [{"service": svc, "key": key, "value": int(cand)}])
                        if sub_cfg is not None and simulate_incident(spec, sub_cfg, include_noise=False).healthy:
                            return False
        return True
    else:
        best_cfg = copy.deepcopy(spec["configs"])
        for svc, cfg in best_cfg.items():
            for key in cfg:
                gr = spec["guardrails"].get(svc, {}).get(key, {})
                best_cfg[svc][key] = int(gr.get("min", 0) if key == "max_retries" else gr.get("max", cfg[key]))
        return not simulate_incident(spec, best_cfg, include_noise=False).healthy


def generate_fresh_items(count: int, seed: int) -> list[dict[str, Any]]:
    """Generate `count` independently constructed fresh evaluation items."""
    rng = random.Random(seed)
    domain_keys = sorted(FRESH_DOMAINS.keys())
    items: list[dict[str, Any]] = []
    attempts = 0

    while len(items) < count and attempts < count * 30:
        attempts += 1
        idx = len(items)
        family = FRESH_FAMILIES[idx % len(FRESH_FAMILIES)]
        domain = domain_keys[(idx + rng.randint(0, len(domain_keys) - 1)) % len(domain_keys)]
        names = FRESH_DOMAINS[domain]
        s0, s1, s2, s3, s4, s5, s6, s7, s8 = names
        layout = rng.choice(["tiered_hub_spoke", "multi_region_relay"])

        services, edges, configs, guardrails, workload = _build_fresh_topology(rng, names, layout)
        base_sim = simulate_incident(
            {"services": services, "edges": edges, "configs": configs, "guardrails": guardrails, "workload": workload},
            include_noise=False,
        )
        assert base_sim.healthy

        action = "PATCH"
        esc_reason: str | None = None
        ref_patches: list[dict[str, Any]] = []

        if family == "KEEPALIVE_THRASH":
            cand = [e for e in edges if e.get("sync", True) and e.get("critical", True) and e["caller"] != s0]
            edge = rng.choice(cand)
            caller = edge["caller"]
            idle_s = rng.choice([30, 45, 60, 75])
            edge["downstream_idle_s"] = idle_s
            broken_ka = idle_s - rng.choice([5, 10, 15])
            configs[caller]["keepalive_s"] = broken_ka
            guardrails[caller]["keepalive_s"] = {"min": 10, "max": idle_s + 45}
            ref_patches = [{"service": caller, "key": "keepalive_s", "value": idle_s + 10}]

        elif family == "CONCURRENCY_DEADLOCK_CAP":
            # Coupled 2-key OOM + queue_limit patch!
            worker = s7
            rps = base_sim.service_rps[worker]
            burst_s = int(workload["burst_s"])
            services[worker]["batch_process_ms"] = 100
            per_item = services[worker]["per_item_mb"]
            per_thread = services[worker]["thread_mem_mb"]
            base_mem = services[worker]["base_mem_mb"]
            threads = 2
            # Pick safe_batch so drain_rps = 2 * safe_batch * 10 < rps (causing backlog when lowered!)
            max_drain_batch = max(2, (rps - 40) // (threads * 10))
            if max_drain_batch < 2:
                continue
            safe_batch = max_drain_batch
            safe_drain = threads * safe_batch * 10
            if safe_drain >= rps:
                continue
            needed_backlog = (rps - safe_drain) * burst_s
            safe_mem = base_mem + safe_batch * per_item + threads * per_thread
            # Cap memory_limit_mb right at safe_mem AND cap worker_threads at threads so ONLY lowering batch_size fixes OOM
            # AND set initial batch_size high enough to avoid queue overflow initially (so ONLY OOM fires initially!)
            init_batch = _cdiv(rps * 100, threads * 1000) + 2
            if init_batch <= safe_batch:
                continue
            configs[worker]["worker_threads"] = threads
            configs[worker]["batch_size"] = init_batch
            configs[worker]["memory_limit_mb"] = safe_mem
            configs[worker]["queue_limit"] = max(50, needed_backlog // 3)
            guardrails[worker]["worker_threads"] = {"min": 1, "max": threads}  # Cannot add threads!
            guardrails[worker]["memory_limit_mb"] = {"min": 256, "max": safe_mem}  # At host RAM cap!
            guardrails[worker]["batch_size"] = {"min": 1, "max": init_batch + 4}
            guardrails[worker]["queue_limit"] = {"min": 50, "max": needed_backlog + 1000}
            ref_patches = [
                {"service": worker, "key": "batch_size", "value": safe_batch},
                {"service": worker, "key": "queue_limit", "value": needed_backlog + 100},
            ]

        elif family == "INBOUND_CONN_SATURATION":
            # Downstream s6 has max_connections capped at OS fd ceiling!
            # One upstream caller (s4) was over-provisioned on pool_size; trimming s4.pool_size
            # back down (while still >= required pool for s4's RPS!) fixes s6's ERR_CONN_REFUSED!
            leaf = s6
            upstream_edges = [e for e in edges if e["callee"] == leaf and e.get("sync", True)]
            target_caller = upstream_edges[0]["caller"]
            req_caller_pool = _cdiv(base_sim.service_rps[target_caller] * services[target_caller]["base_ms"], 1000)
            other_pools = sum(
                configs[e["caller"]]["pool_size"] for e in upstream_edges if e["caller"] != target_caller
            )
            # Over-provision target_caller by +18 beyond needed
            bloated_pool = req_caller_pool + 18
            configs[target_caller]["pool_size"] = bloated_pool
            guardrails[target_caller]["pool_size"] = {"min": 2, "max": bloated_pool + 10}
            # Cap leaf.max_connections tightly above other_pools + req_caller_pool + 3 (below bloated total!)
            cap_conn = other_pools + req_caller_pool + 4
            if cap_conn >= other_pools + bloated_pool:
                continue
            configs[leaf]["max_connections"] = cap_conn
            guardrails[leaf]["max_connections"] = {"min": 10, "max": cap_conn}  # Hard OS cap!
            ref_patches = [{"service": target_caller, "key": "pool_size", "value": req_caller_pool + 2}]

        elif family == "ESCALATE_EXTERNAL_OUTAGE":
            leaf = s6
            services[leaf]["external_outage"] = True
            services[leaf]["provider_name"] = rng.choice(EXTERNAL_PROVIDERS)
            action = "ESCALATE"
            esc_reason = "EXTERNAL_OUTAGE"
            ref_patches = []

        # Build spec + noise
        pre_spec = {
            "incident_id": f"INC-FRESH-{idx + 1:04d}",
            "split": "fresh",
            "domain": domain,
            "family": family,
            "archetype": layout,
            "timestamp_base_ms": 1734076800000 + idx * 60000,
            "services": services,
            "edges": edges,
            "configs": configs,
            "guardrails": guardrails,
            "workload": workload,
            "noise_events": [],
        }
        clean_sim = simulate_incident(pre_spec, include_noise=False)
        noise_svcs = [s for s in sorted(services.keys()) if s != clean_sim.root_service]
        chosen_noise = rng.sample(FRESH_NOISE, k=3)
        pre_spec["noise_events"] = [
            {
                "service": rng.choice(noise_svcs),
                "level": lvl,
                "code": code,
                "detail": detail,
                "phase": ["pre", "mid", "post"][i],
                "offset_ms": rng.randint(5, 30),
            }
            for i, (lvl, code, detail) in enumerate(chosen_noise)
        ]

        if not _verify_fresh_item(pre_spec, action, ref_patches):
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
        answer_obj = {
            "action": gt["action"],
            "root_service": gt["root_service"],
            "root_event_id": gt["root_event_id"],
            "affected_services": gt["affected_services"],
            "escalation_reason": gt["escalation_reason"],
            "patches": ref_patches,
        }
        ref_response = f"<think>\nVerified fresh oracle solution.\n</think>\n```json\n{json.dumps(answer_obj, indent=2)}\n```"
        item = {
            "id": pre_spec["incident_id"],
            "split": "fresh",
            "domain": domain,
            "family": family,
            "archetype": layout,
            "spec": pre_spec,
            "ground_truth": gt,
            "prompt": prompt,
            "reference_response": ref_response,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        ver = verify_prediction(item, ref_response)
        if not ver["strict_pass"]:
            raise RuntimeError(f"Fresh generator verification failed on {item['id']}: {ver}")
        items.append(item)

    if len(items) < count:
        raise RuntimeError(f"Only generated {len(items)}/{count} valid fresh items")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fresh IncidentPatch evaluation fixtures.")
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--seed", type=int, default=9901)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    items = generate_fresh_items(args.count, args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"Wrote {len(items)} verified fresh items to {out_path}")


if __name__ == "__main__":
    main()

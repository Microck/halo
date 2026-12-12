"""Deterministic microservice incident simulator, prompt renderer, and executable verifier.

Each incident defines:
  - A service DAG with synchronous/asynchronous and critical/non-critical edges
  - Per-service numeric runtime configurations and hard infrastructure guardrails
  - Traffic ingress load, transient downstream jitter, and optional unpatchable faults
  - An explicit operational runbook containing the exact deterministic physics equations

Running ``simulate_incident`` computes exact load propagation, local fault triggers,
cascading failures, structured distributed trace spans, logs, and per-service health.
Running ``verify_prediction`` validates schema, root-cause attribution, affected set,
guardrails, post-patch executable simulation health, and strict patch minimality.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any


VALID_ACTIONS = ("PATCH", "ESCALATE")
VALID_ESCALATION_REASONS = ("CODE_REGRESSION", "CAPACITY_CEILING", "EXTERNAL_OUTAGE")

SYSTEM_PROMPT = (
    "You are an expert site reliability engineer diagnosing production microservice incidents. "
    "Analyze the service topology, runtime configs, hard guardrails, operational physics rules, "
    "and distributed trace/log events carefully. Identify the exact originating root-cause service "
    "and root trigger event ID (ignoring downstream cascading symptoms and benign warning noise), "
    "compute the exact set of failed services, and emit a minimal guardrail-legal config patch "
    "(or ESCALATE with empty patches when no guardrail-legal config change can restore full health). "
    "Return your final answer as a single valid JSON object inside a ```json ... ``` block with keys: "
    'action ("PATCH" or "ESCALATE"), root_service (string), root_event_id (string), '
    'affected_services (sorted list of strings), escalation_reason (null or one of '
    '"CODE_REGRESSION", "CAPACITY_CEILING", "EXTERNAL_OUTAGE"), and '
    'patches (list of {"service": str, "key": str, "value": int}).'
)


@dataclass
class SimulationResult:
    healthy: bool
    service_status: dict[str, str]
    service_rps: dict[str, int]
    service_p99_ms: dict[str, int]
    service_mem_mb: dict[str, int]
    local_faults: dict[str, list[dict[str, Any]]]
    cascade_faults: dict[str, list[dict[str, Any]]]
    events: list[dict[str, Any]]
    guardrail_violations: list[str]
    affected_services: list[str]
    root_service: str | None = None
    root_event_id: str | None = None


def _topological_order(services: list[str], edges: list[dict[str, Any]]) -> list[str]:
    """Return callers before callees for a DAG."""
    indeg = {s: 0 for s in services}
    adj: dict[str, list[str]] = {s: [] for s in services}
    for e in edges:
        adj[e["caller"]].append(e["callee"])
        indeg[e["callee"]] += 1
    queue = sorted([s for s, d in indeg.items() if d == 0])
    order: list[str] = []
    while queue:
        u = queue.pop(0)
        order.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
                queue.sort()
    if len(order) != len(services):
        raise ValueError("Service topology contains a cycle")
    return order


def check_guardrails(spec: dict[str, Any], configs: dict[str, dict[str, int]]) -> list[str]:
    """Check every hard guardrail on the candidate configs."""
    violations: list[str] = []
    guardrails = spec.get("guardrails", {})
    for svc, limits in guardrails.items():
        if svc not in configs:
            violations.append(f"missing service {svc}")
            continue
        cfg = configs[svc]
        for key, bounds in limits.items():
            if key not in cfg:
                continue
            val = cfg[key]
            if not isinstance(val, int) or isinstance(val, bool):
                violations.append(f"{svc}.{key} must be int, got {type(val).__name__}")
                continue
            lo = bounds.get("min")
            hi = bounds.get("max")
            if lo is not None and val < lo:
                violations.append(f"{svc}.{key}={val} < min {lo}")
            if hi is not None and val > hi:
                violations.append(f"{svc}.{key}={val} > max {hi}")
    return violations


def _service_capacity_rps(cfg: dict[str, int], meta: dict[str, Any]) -> int | None:
    if "pool_size" in cfg and "base_ms" in meta:
        return (cfg["pool_size"] * 1000) // max(1, int(meta["base_ms"]))
    return None


def _service_drain_rps(cfg: dict[str, int], meta: dict[str, Any]) -> int | None:
    if "worker_threads" in cfg and "batch_size" in cfg and "batch_process_ms" in meta:
        return (cfg["worker_threads"] * cfg["batch_size"] * 1000) // max(1, int(meta["batch_process_ms"]))
    return None


def _service_mem_mb(cfg: dict[str, int], meta: dict[str, Any]) -> int:
    base_mem = int(meta.get("base_mem_mb", 128))
    per_item = int(meta.get("per_item_mb", 0))
    per_thread = int(meta.get("thread_mem_mb", 0))
    batch_sz = int(cfg.get("batch_size", 0))
    threads = int(cfg.get("worker_threads", 0))
    return base_mem + batch_sz * per_item + threads * per_thread


def _cache_miss_pct(cfg: dict[str, int], meta: dict[str, Any]) -> int:
    if "cache_ttl_s" not in cfg or "ttl_step_s" not in meta:
        return 100
    ttl = max(0, int(cfg["cache_ttl_s"]))
    step = max(1, int(meta["ttl_step_s"]))
    min_miss = int(meta.get("min_miss_pct", 10))
    return max(min_miss, 100 // (1 + ttl // step))


def simulate_incident(
    spec: dict[str, Any],
    configs: dict[str, dict[str, int]] | None = None,
    include_noise: bool = True,
) -> SimulationResult:
    """Execute the deterministic microservice physics and emit spans/events."""
    cfg_map = copy.deepcopy(spec["configs"] if configs is None else configs)
    services_meta: dict[str, dict[str, Any]] = spec["services"]
    service_names = sorted(services_meta.keys())
    edges: list[dict[str, Any]] = spec["edges"]
    workload: dict[str, Any] = spec["workload"]

    guardrail_violations = check_guardrails(spec, cfg_map)
    topo = _topological_order(service_names, edges)

    # Pass 1: Top-down RPS and inbound connection propagation
    service_rps: dict[str, int] = {s: 0 for s in service_names}
    inbound_conns: dict[str, int] = {s: 0 for s in service_names}
    for svc, rps in workload["ingress_rps"].items():
        service_rps[svc] += int(rps)

    edges_by_caller: dict[str, list[dict[str, Any]]] = {s: [] for s in service_names}
    edges_by_callee: dict[str, list[dict[str, Any]]] = {s: [] for s in service_names}
    for e in edges:
        edges_by_caller[e["caller"]].append(e)
        edges_by_callee[e["callee"]].append(e)

    for u in topo:
        u_rps = service_rps[u]
        u_cfg = cfg_map[u]
        u_meta = services_meta[u]
        miss_pct = _cache_miss_pct(u_cfg, u_meta)
        for e in edges_by_caller[u]:
            v = e["callee"]
            fanout = int(e.get("fanout", 1))
            jitter_pct = int(e.get("transient_jitter_pct", 0))
            retries = int(u_cfg.get("max_retries", 0)) if e.get("uses_retries", False) else 0
            # Retry amplification: each retry multiplies jittered calls by (1 + retries * jitter_pct / 25)
            # Clean integer arithmetic: extra_rps = (base_rps * retries * jitter_pct) // 25
            base_edge_rps = (u_rps * fanout * miss_pct + 99) // 100 if e.get("cache_bypass", False) else u_rps * fanout
            extra_retry_rps = (base_edge_rps * retries * jitter_pct) // 25
            service_rps[v] += base_edge_rps + extra_retry_rps
            if "pool_size" in u_cfg and e.get("sync", True):
                inbound_conns[v] += int(u_cfg["pool_size"])

    # Pass 2: Bottom-up local fault evaluation, latency computation, and failure propagation
    local_faults: dict[str, list[dict[str, Any]]] = {s: [] for s in service_names}
    cascade_faults: dict[str, list[dict[str, Any]]] = {s: [] for s in service_names}
    service_p99_ms: dict[str, int] = {}
    service_mem_mb: dict[str, int] = {}
    service_status: dict[str, str] = {}

    burst_s = int(workload.get("burst_s", 10))
    sla_p99_ms = int(workload.get("sla_p99_ms", 500))

    for u in reversed(topo):
        u_cfg = cfg_map[u]
        u_meta = services_meta[u]
        rps = service_rps[u]
        mem = _service_mem_mb(u_cfg, u_meta)
        service_mem_mb[u] = mem
        base_ms = int(u_meta.get("base_ms", 20))

        # 1. External outage (unpatchable)
        if u_meta.get("external_outage", False):
            local_faults[u].append(
                {
                    "code": "ERR_EXTERNAL_OUTAGE",
                    "detail": f"Upstream third-party endpoint {u_meta.get('provider_name', u)} unreachable (HTTP 503)",
                }
            )

        # 2. Code regression (unpatchable)
        if u_meta.get("code_defect", False):
            local_faults[u].append(
                {
                    "code": "ERR_CODE_REGRESSION",
                    "detail": (
                        f"Unhandled {u_meta.get('defect_exception', 'NullPointerException')} in release "
                        f"{u_meta.get('version', 'v2.4.1')} during request deserialization"
                    ),
                }
            )

        # 3. OOM check
        if "memory_limit_mb" in u_cfg and mem > int(u_cfg["memory_limit_mb"]):
            local_faults[u].append(
                {
                    "code": "ERR_OOM_KILLED",
                    "detail": f"Container killed by cgroup OOM killer (resident footprint exceeded configured limit)",
                }
            )

        # 4. Pool capacity check
        cap_rps = _service_capacity_rps(u_cfg, u_meta)
        if cap_rps is not None and rps > cap_rps:
            local_faults[u].append(
                {
                    "code": "ERR_POOL_EXHAUSTED",
                    "detail": f"Connection pool saturated; checkout wait timeout on {u}",
                }
            )

        # 5. Rate limit check
        if "rate_limit_rps" in u_cfg and rps > int(u_cfg["rate_limit_rps"]):
            local_faults[u].append(
                {
                    "code": "ERR_RATE_LIMITED",
                    "detail": f"Ingress token bucket depleted on {u}; rejecting requests with HTTP 429",
                }
            )

        # 6. Async queue overflow / drain starvation check
        drain_rps = _service_drain_rps(u_cfg, u_meta)
        if drain_rps is not None and rps > drain_rps:
            backlog = (rps - drain_rps) * burst_s
            q_lim = int(u_cfg.get("queue_limit", 0))
            if backlog > q_lim:
                local_faults[u].append(
                    {
                        "code": "ERR_QUEUE_OVERFLOW",
                        "detail": f"Async broker partition full on {u}; dropping incoming messages during traffic burst",
                    }
                )

        # 7. Max inbound connections check
        if "max_connections" in u_cfg and inbound_conns[u] > int(u_cfg["max_connections"]):
            local_faults[u].append(
                {
                    "code": "ERR_CONN_REFUSED",
                    "detail": f"Listener socket reached max inbound connections on {u}; ECONNREFUSED",
                }
            )

        # 8. Outbound edge checks: circuit breaker, keepalive, timeout inversion, and cascade
        sync_dep_ms = 0
        for e in edges_by_caller[u]:
            v = e["callee"]
            v_failed = service_status[v] == "FAILED"
            jitter_pct = int(e.get("transient_jitter_pct", 0))

            # Circuit breaker hairtrigger
            if "circuit_breaker_threshold" in u_cfg and e.get("uses_circuit_breaker", False):
                if jitter_pct > int(u_cfg["circuit_breaker_threshold"]):
                    local_faults[u].append(
                        {
                            "code": "ERR_CIRCUIT_OPEN",
                            "detail": f"Outbound circuit breaker opened on {u} -> {v} due to transient error rate",
                        }
                    )

            # Keepalive thrash
            if "keepalive_s" in u_cfg and "downstream_idle_s" in e:
                req_ka = int(e["downstream_idle_s"]) + 5
                if int(u_cfg["keepalive_s"]) < req_ka:
                    local_faults[u].append(
                        {
                            "code": "ERR_KEEPALIVE_RESET",
                            "detail": f"Repeated TCP RST on pooled sockets from {u} to {v} (stale keepalive)",
                        }
                    )

            # Sync latency & timeout inversion
            if e.get("sync", True):
                v_p99 = service_p99_ms[v]
                edge_overhead = int(e.get("network_ms", 10))
                edge_p99 = v_p99 + edge_overhead
                if e.get("critical", True):
                    sync_dep_ms = max(sync_dep_ms, edge_p99)

                # Timeout inversion only triggers as a LOCAL fault if callee is healthy
                if "timeout_ms" in u_cfg and not v_failed and e.get("critical", True):
                    if int(u_cfg["timeout_ms"]) < edge_p99:
                        local_faults[u].append(
                            {
                                "code": "ERR_TIMEOUT_INVERSION",
                                "detail": f"RPC deadline exceeded on {u} calling healthy downstream {v}",
                            }
                        )

            # Failure propagation from failed callee
            if v_failed:
                if e.get("critical", True):
                    cascade_faults[u].append(
                        {
                            "code": "ERR_UPSTREAM_503",
                            "callee": v,
                            "detail": f"Dependency {v} returned 503; failing request in {u}",
                        }
                    )

        # Effective latency: inflated when locally failed
        p99 = base_ms + sync_dep_ms
        if local_faults[u]:
            p99 += 250
        service_p99_ms[u] = p99

        # SLA check on ingress services (only if not already locally/cascade failed)
        if u in workload["ingress_rps"] and not local_faults[u] and not cascade_faults[u]:
            if p99 > sla_p99_ms:
                local_faults[u].append(
                    {
                        "code": "ERR_SLA_BREACH",
                        "detail": f"Ingress p99 {p99}ms exceeds SLA {sla_p99_ms}ms",
                    }
                )

        if local_faults[u] or cascade_faults[u]:
            service_status[u] = "FAILED"
        else:
            service_status[u] = "HEALTHY"

    # Build deterministic trace/log events (including optional benign red-herring noise)
    events: list[dict[str, Any]] = []
    ts_base = int(spec.get("timestamp_base_ms", 1733990400000))
    evt_counter = 1000

    # Place noise events BEFORE, DURING, and AFTER faults so timestamp alone cannot solve the task!
    noise_specs = spec.get("noise_events", []) if include_noise else []
    pre_noise = [n for n in noise_specs if n.get("phase") == "pre"]
    mid_noise = [n for n in noise_specs if n.get("phase") == "mid"]
    post_noise = [n for n in noise_specs if n.get("phase") == "post"]

    for n in pre_noise:
        evt_counter += 1
        events.append(
            {
                "event_id": f"evt_{evt_counter}",
                "ts_ms": ts_base + int(n.get("offset_ms", 15)),
                "service": n["service"],
                "level": n["level"],
                "code": n["code"],
                "parent_event_id": None,
                "detail": n["detail"],
            }
        )

    # Emit local faults (leaves first -> deeper root causes happen earlier in causal chain)
    root_event_by_service: dict[str, str] = {}
    local_order = list(reversed(topo))
    step_offset = 100
    for u in local_order:
        for lf in local_faults[u]:
            evt_counter += 1
            eid = f"evt_{evt_counter}"
            if u not in root_event_by_service:
                root_event_by_service[u] = eid
            events.append(
                {
                    "event_id": eid,
                    "ts_ms": ts_base + step_offset,
                    "service": u,
                    "level": "ERROR",
                    "code": lf["code"],
                    "parent_event_id": None,
                    "detail": lf["detail"],
                }
            )
            step_offset += 18

    for n in mid_noise:
        evt_counter += 1
        events.append(
            {
                "event_id": f"evt_{evt_counter}",
                "ts_ms": ts_base + step_offset + int(n.get("offset_ms", 5)),
                "service": n["service"],
                "level": n["level"],
                "code": n["code"],
                "parent_event_id": None,
                "detail": n["detail"],
            }
        )
        step_offset += 11

    # Emit cascade faults + non-critical graceful-degradation warnings
    first_err_by_service: dict[str, str] = dict(root_event_by_service)
    for u in reversed(topo):
        for cf in cascade_faults[u]:
            evt_counter += 1
            eid = f"evt_{evt_counter}"
            callee = cf["callee"]
            parent_eid = first_err_by_service.get(callee)
            if u not in first_err_by_service:
                first_err_by_service[u] = eid
            events.append(
                {
                    "event_id": eid,
                    "ts_ms": ts_base + step_offset,
                    "service": u,
                    "level": "ERROR",
                    "code": cf["code"],
                    "parent_event_id": parent_eid,
                    "detail": cf["detail"],
                }
            )
            step_offset += 14

        # Non-critical degraded fallback warnings (caller stays HEALTHY)
        for e in edges_by_caller[u]:
            v = e["callee"]
            if not e.get("critical", True) and service_status[v] == "FAILED":
                evt_counter += 1
                events.append(
                    {
                        "event_id": f"evt_{evt_counter}",
                        "ts_ms": ts_base + step_offset,
                        "service": u,
                        "level": "WARN",
                        "code": "WARN_DEGRADED_FALLBACK",
                        "parent_event_id": first_err_by_service.get(v),
                        "detail": f"Dependency {v} unavailable; {u} served degraded fallback response",
                    }
                )
                step_offset += 9

    for n in post_noise:
        evt_counter += 1
        events.append(
            {
                "event_id": f"evt_{evt_counter}",
                "ts_ms": ts_base + step_offset + int(n.get("offset_ms", 12)),
                "service": n["service"],
                "level": n["level"],
                "code": n["code"],
                "parent_event_id": None,
                "detail": n["detail"],
            }
        )
        step_offset += 10

    events.sort(key=lambda x: (x["ts_ms"], x["event_id"]))

    affected = sorted([s for s, st in service_status.items() if st == "FAILED"])
    healthy = (len(affected) == 0) and (len(guardrail_violations) == 0)

    # Identify canonical root event (lowest-level service with a local fault)
    root_svc = None
    root_eid = None
    for u in reversed(topo):
        if u in root_event_by_service:
            root_svc = u
            root_eid = root_event_by_service[u]
            break

    return SimulationResult(
        healthy=healthy,
        service_status=service_status,
        service_rps=service_rps,
        service_p99_ms=service_p99_ms,
        service_mem_mb=service_mem_mb,
        local_faults=local_faults,
        cascade_faults=cascade_faults,
        events=events,
        guardrail_violations=guardrail_violations,
        affected_services=affected,
        root_service=root_svc,
        root_event_id=root_eid,
    )


def apply_patches(
    configs: dict[str, dict[str, int]],
    patches: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, int]] | None, str | None]:
    """Apply candidate patches to a deep copy of configs, rejecting unknown keys/types."""
    patched = copy.deepcopy(configs)
    seen: set[tuple[str, str]] = set()
    for p in patches:
        if not isinstance(p, dict):
            return None, "patch entry is not a dict"
        if set(p.keys()) != {"service", "key", "value"}:
            return None, f"patch entry must have exact keys service/key/value, got {sorted(p.keys())}"
        svc = p["service"]
        key = p["key"]
        val = p["value"]
        if svc not in patched:
            return None, f"unknown service {svc!r}"
        if key not in patched[svc]:
            return None, f"unknown config key {svc}.{key}"
        if not isinstance(val, int) or isinstance(val, bool):
            return None, f"patch value for {svc}.{key} must be int, got {type(val).__name__}"
        if (svc, key) in seen:
            return None, f"duplicate patch for {svc}.{key}"
        seen.add((svc, key))
        patched[svc][key] = val
    return patched, None


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the final JSON object from assistant text (after </think> if present)."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        # Unclosed thinking block -> truncated before final answer
        return None, "truncated_in_thinking"

    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(fenced))
    if not candidates:
        # Fallback: find last top-level JSON object via brace matching
        depth = 0
        start = None
        spans = []
        for idx, ch in enumerate(text):
            if ch == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start is not None:
                        spans.append(text[start : idx + 1])
                        start = None
        candidates = list(reversed(spans))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            continue
    return None, "no_valid_json"


def verify_prediction(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Deterministically verify a model output against the executable simulator."""
    gt = item["ground_truth"]
    spec = item["spec"]

    parsed, parse_err = extract_json_object(raw_output)
    if parsed is None:
        return {
            "strict_pass": False,
            "parse_ok": False,
            "error_type": parse_err or "parse_error",
            "details": {"parse_error": parse_err},
        }

    req_keys = {"action", "root_service", "root_event_id", "affected_services", "escalation_reason", "patches"}
    missing = req_keys - set(parsed.keys())
    if missing:
        return {
            "strict_pass": False,
            "parse_ok": True,
            "error_type": "schema_missing_keys",
            "details": {"missing": sorted(missing)},
        }

    action = parsed["action"]
    root_service = parsed["root_service"]
    root_event_id = parsed["root_event_id"]
    affected = parsed["affected_services"]
    esc_reason = parsed["escalation_reason"]
    patches = parsed["patches"]

    if action not in VALID_ACTIONS:
        return {
            "strict_pass": False,
            "parse_ok": True,
            "error_type": "invalid_action",
            "details": {"action": action},
        }
    if not isinstance(affected, list) or not all(isinstance(s, str) for s in affected):
        return {
            "strict_pass": False,
            "parse_ok": True,
            "error_type": "invalid_affected_type",
            "details": {},
        }
    if not isinstance(patches, list):
        return {
            "strict_pass": False,
            "parse_ok": True,
            "error_type": "invalid_patches_type",
            "details": {},
        }

    action_ok = action == gt["action"]
    root_service_ok = root_service == gt["root_service"]
    root_event_ok = root_event_id == gt["root_event_id"]
    affected_ok = sorted(set(affected)) == sorted(gt["affected_services"]) and len(affected) == len(
        gt["affected_services"]
    )
    esc_ok = esc_reason == gt["escalation_reason"]

    sim_ok = False
    minimal_ok = False
    guardrail_ok = False
    patch_err = None

    if gt["action"] == "ESCALATE":
        if action == "ESCALATE" and len(patches) == 0 and esc_ok:
            sim_ok = True
            minimal_ok = True
            guardrail_ok = True
        else:
            patch_err = "escalate_requires_empty_patches_and_exact_reason"
    else:
        if action == "PATCH":
            patched_cfg, patch_err = apply_patches(spec["configs"], patches)
            if patched_cfg is not None:
                post_sim = simulate_incident(spec, patched_cfg, include_noise=False)
                guardrail_ok = len(post_sim.guardrail_violations) == 0
                sim_ok = post_sim.healthy
                min_needed = int(gt["min_patches"])
                if sim_ok and guardrail_ok and len(patches) <= min_needed:
                    # Verify every patch is strictly necessary (removing any single patch breaks health)
                    all_necessary = True
                    for idx in range(len(patches)):
                        sub_patches = patches[:idx] + patches[idx + 1 :]
                        sub_cfg, _ = apply_patches(spec["configs"], sub_patches)
                        assert sub_cfg is not None
                        if simulate_incident(spec, sub_cfg, include_noise=False).healthy:
                            all_necessary = False
                            break
                    minimal_ok = all_necessary
                elif sim_ok and len(patches) > min_needed:
                    patch_err = f"non_minimal_patch_count:{len(patches)}>{min_needed}"
            else:
                patch_err = f"patch_apply_error:{patch_err}"
        else:
            patch_err = "false_escalation"

    strict_pass = bool(action_ok and root_service_ok and root_event_ok and affected_ok and esc_ok and sim_ok and minimal_ok and guardrail_ok)

    error_type = "ok"
    if not strict_pass:
        if not action_ok:
            error_type = "wrong_action"
        elif not root_service_ok:
            error_type = "wrong_root_service"
        elif not root_event_ok:
            error_type = "wrong_root_event"
        elif not affected_ok:
            error_type = "wrong_affected_services"
        elif not esc_ok:
            error_type = "wrong_escalation_reason"
        elif not guardrail_ok:
            error_type = "guardrail_violation"
        elif not sim_ok:
            error_type = "patch_failed_simulation"
        elif not minimal_ok:
            error_type = "non_minimal_patch"
        else:
            error_type = patch_err or "unknown_failure"

    return {
        "strict_pass": strict_pass,
        "parse_ok": True,
        "action_ok": action_ok,
        "root_service_ok": root_service_ok,
        "root_event_ok": root_event_ok,
        "affected_ok": affected_ok,
        "esc_ok": esc_ok,
        "guardrail_ok": guardrail_ok,
        "sim_ok": sim_ok,
        "minimal_ok": minimal_ok,
        "error_type": error_type,
        "details": {"patch_error": patch_err},
    }


OPERATIONAL_PHYSICS_TEXT = """## Operational Physics Rules (Exact)
1. **Traffic & Cache Misses:** For each edge `caller -> callee`, outgoing load is `caller_rps * fanout`. If `cache_bypass=true` on the edge, load is `ceil(caller_rps * fanout * miss_pct / 100)`, where `miss_pct = max(min_miss_pct, 100 // (1 + cache_ttl_s // ttl_step_s))`.
2. **Retry Amplification:** If `uses_retries=true` on an edge with `transient_jitter_pct > 0`, retries add `(base_edge_rps * max_retries * transient_jitter_pct) // 25` extra RPS to the callee.
3. **Pool Capacity:** A service with `pool_size` handles `(pool_size * 1000) // base_ms` RPS. Exceeding this triggers `ERR_POOL_EXHAUSTED`.
4. **Rate Limit:** Exceeding `rate_limit_rps` triggers `ERR_RATE_LIMITED`.
5. **Async Queue & Worker Drain:** A worker with `worker_threads` and `batch_size` drains `(worker_threads * batch_size * 1000) // batch_process_ms` RPS. Over `burst_s` seconds, if `rps > drain_rps` and `(rps - drain_rps) * burst_s > queue_limit`, it triggers `ERR_QUEUE_OVERFLOW`.
6. **Memory / OOM:** Memory footprint is `base_mem_mb + batch_size * per_item_mb + worker_threads * thread_mem_mb`. Exceeding `memory_limit_mb` triggers `ERR_OOM_KILLED`.
7. **Inbound Connections:** If a service defines `max_connections`, the sum of `pool_size` across all synchronous upstream callers must not exceed `max_connections` (else `ERR_CONN_REFUSED`).
8. **Circuit Breaker:** If `uses_circuit_breaker=true` on an edge and `transient_jitter_pct > circuit_breaker_threshold`, caller trips `ERR_CIRCUIT_OPEN`.
9. **Keepalive:** If an edge specifies `downstream_idle_s`, caller must have `keepalive_s >= downstream_idle_s + 5` (else `ERR_KEEPALIVE_RESET`).
10. **Sync Timeout & Cascade:** A service's healthy p99 is `base_ms + max(callee_p99 + network_ms over critical sync callees)` (locally failed services add +250ms). If a healthy critical sync callee has `callee_p99 + network_ms > caller.timeout_ms`, caller triggers `ERR_TIMEOUT_INVERSION`. Any failed `critical=true` callee propagates `ERR_UPSTREAM_503` (status=FAILED) to its caller; `critical=false` callees only log `WARN_DEGRADED_FALLBACK` (caller stays HEALTHY).
11. **Root Attribution & Affected Set:** `root_service` and `root_event_id` identify the deepest local `ERROR` event (`parent=none`) on the failing dependency chain, even if the minimal patch adjusts an upstream parameter (such as `max_retries` or `cache_ttl_s`) to relieve load on it. `affected_services` is the sorted list of all services with status FAILED (including `root_service` and every ancestor connected via `critical=true` edges, excluding services that only logged `WARN` or `INFO`).
12. **Escalation & Minimality:** Emit `action="ESCALATE"` with `patches=[]` ONLY when no guardrail-legal config change can restore all services to HEALTHY: `CODE_REGRESSION` (code defect in release), `EXTERNAL_OUTAGE` (external provider down), or `CAPACITY_CEILING` (required config exceeds hard guardrails). When `action="PATCH"`, emit the minimum number of config edits needed so every service becomes HEALTHY and all guardrails hold."""


def render_incident_prompt(spec: dict[str, Any], sim: SimulationResult, narrative: str | None = None) -> str:
    """Render a deterministic, human-readable SRE incident packet."""
    lines: list[str] = []
    lines.append(f"# Production Incident: {spec['incident_id']} ({spec['domain']})")
    if narrative:
        lines.append("")
        lines.append("## On-Call Summary")
        lines.append(narrative.strip())

    wl = spec["workload"]
    lines.append("")
    lines.append("## Workload & Global SLA")
    lines.append(
        f"- Ingress RPS: {json.dumps(wl['ingress_rps'], sort_keys=True)}"
        f" | Burst window: {wl.get('burst_s', 10)}s | Ingress SLA p99: {wl.get('sla_p99_ms', 500)}ms"
    )

    lines.append("")
    lines.append("## Service Topology (Edges)")
    for e in spec["edges"]:
        flags = []
        flags.append("sync" if e.get("sync", True) else "async")
        flags.append("critical" if e.get("critical", True) else "non-critical")
        if e.get("fanout", 1) != 1:
            flags.append(f"fanout={e['fanout']}")
        if e.get("network_ms", 10):
            flags.append(f"net={e.get('network_ms', 10)}ms")
        if e.get("transient_jitter_pct", 0):
            flags.append(f"jitter={e['transient_jitter_pct']}%")
        if e.get("uses_retries"):
            flags.append("uses_retries")
        if e.get("uses_circuit_breaker"):
            flags.append("uses_cb")
        if e.get("cache_bypass"):
            flags.append("cache_bypass")
        if "downstream_idle_s" in e:
            flags.append(f"downstream_idle_s={e['downstream_idle_s']}")
        lines.append(f"- {e['caller']} -> {e['callee']} ({', '.join(flags)})")

    lines.append("")
    lines.append("## Service Metadata, Current Configs & Hard Guardrails")
    for svc in sorted(spec["services"].keys()):
        meta = spec["services"][svc]
        cfg = spec["configs"][svc]
        gr = spec.get("guardrails", {}).get(svc, {})
        meta_parts = [f"{k}={v}" for k, v in sorted(meta.items())]
        cfg_parts = [f"{k}={v}" for k, v in sorted(cfg.items())]
        gr_parts = [f"{k}:[{b.get('min', '-inf')},{b.get('max', 'inf')}]" for k, b in sorted(gr.items())]
        lines.append(f"- **{svc}**")
        lines.append(f"  - specs: {', '.join(meta_parts)}")
        lines.append(f"  - config: {', '.join(cfg_parts) if cfg_parts else '(none)'}")
        lines.append(f"  - guardrails: {', '.join(gr_parts) if gr_parts else '(none)'}")

    lines.append("")
    lines.append("## Observed Telemetry Snapshot (Pre-Patch)")
    for svc in sorted(spec["services"].keys()):
        lines.append(
            f"- {svc}: observed_p99={sim.service_p99_ms[svc]}ms, "
            f"observed_mem={sim.service_mem_mb[svc]}MB"
        )

    lines.append("")
    lines.append("## Distributed Trace & Log Events (Chronological)")
    for ev in sim.events:
        parent = ev["parent_event_id"] or "none"
        lines.append(
            f"- [{ev['event_id']}] t=+{ev['ts_ms'] - spec.get('timestamp_base_ms', 1733990400000)}ms "
            f"svc={ev['service']} level={ev['level']} code={ev['code']} parent={parent} | {ev['detail']}"
        )

    lines.append("")
    lines.append(OPERATIONAL_PHYSICS_TEXT)
    lines.append("")
    lines.append(
        "Diagnose this incident and output ONLY the final JSON object inside a ```json ... ``` block "
        "(after your concise reasoning)."
    )
    return "\n".join(lines)

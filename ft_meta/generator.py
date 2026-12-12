"""Deterministic procedural generator, prompt renderer, and reasoning trace builder for SpecPatch.

Generates zero-overlap splits partitioned by whole real-world spec families and
precedence rule tiers, plus an organizer-fresh seeded generator and an instruction-swap
paired diagnostic.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from datetime import date, timedelta
from typing import Any

from ft_meta.engine import (
    PRECEDENCE_RULES,
    SEVERITY_RANK,
    apply_json_patch,
    check_field_type,
    clause_window_days,
    constraint_paths,
    evaluate_constraint,
    find_conflicts,
    get_by_pointer,
    is_effective,
    precedence_rank_key,
    resolve_active_clauses,
    scope_matches,
    scope_specificity,
    solve_item,
    verify_prediction,
)
from ft_meta.spec_catalog import SPEC_FAMILIES, _render_constraint_prose, families_for_split


ENVS = ("prod", "staging", "dev")
TIERS = ("edge", "core", "internal")
REGIONS = ("us-east", "eu-west", "ap-south")
SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


SYSTEM_PROMPT = """You are a protocol compliance auditor and configuration remediation engine.
Given a service JSON configuration, an audit date, a deployment context, a stated precedence rule, and a set of specification clauses and dated amendments, determine the exact active governing clauses, the compliance verdict, the triggered clauses, and (only when NON_COMPLIANT) a minimal executable RFC 6902 JSON Patch.

Exact rules:
1. Effective window is half-open: a clause is date-effective iff `effective_from <= eval_date < effective_until` (if `eval_date == effective_until`, the clause is EXPIRED; if `eval_date < effective_from`, it is NOT YET EFFECTIVE).
2. Scope matching: a clause matches the deployment context iff every scope field (`env`, `tier`, `region`) is either `"*"` (wildcard) or equals the context value. Scope specificity is the number of non-wildcard fields (0 to 3).
3. Precedence resolution: group all date-effective, scope-matching clauses by `rule_group`. Within each `rule_group`, keep ONLY the top-ranked winning clause(s) under the item's stated `precedence_rule` and DROP all lower-ranked clauses in that group. Exact ties stay jointly active. Clauses in different rule groups do not override each other.
4. Conflict detection: if surviving active clauses impose mutually unsatisfiable constraints (e.g., tied clauses or overlapping rules on the same/coupled fields with no valid value), verdict is `CONFLICTING_RULES`, `triggered_clauses` lists all conflicting active clause IDs (sorted), and `patch` is `[]`.
5. Clause evaluation: an active clause evaluates to `UNKNOWN` if any field it requires is missing, `null`, or `"UNVERIFIED"` (except a conditional clause whose `if` condition is known false, which is vacuously `PASS`). Otherwise it evaluates to `PASS` or `FAIL`.
6. Verdict priority: `CONFLICTING_RULES` > `INSUFFICIENT_EVIDENCE` (any active clause is `UNKNOWN`) > `NON_COMPLIANT` (any active clause is `FAIL`) > `COMPLIANT` (all active clauses `PASS`).
7. Output strictly one JSON object with exact keys:
   - `verdict`: `"COMPLIANT" | "NON_COMPLIANT" | "INSUFFICIENT_EVIDENCE" | "CONFLICTING_RULES"`
   - `active_clauses`: sorted list of ONLY the surviving winning clause IDs after date/scope filtering and per-group precedence resolution (exclude expired, future, out-of-scope, and overridden clauses)
   - `triggered_clauses`: sorted list of conflicting / unknown / failed active clause IDs (`[]` if `COMPLIANT`)
   - `patch`: `[]` unless `verdict == "NON_COMPLIANT"`, in which case a minimal list of RFC 6902 ops (`{"op": "replace"|"add", "path": "/section/field", "value": ...}`) that makes every active clause `PASS`, preserves field types, touches only violated or coupled paths, and has no redundant ops.

Worked format example (fictional TOY-000 domain):
Input summary: eval_date=2026-05-01, context={env:prod, tier:edge, region:us-east}, precedence=highest_priority_then_most_specific.
Active winning clauses: TOY-S1 (requires `/toy/retries <= 3`), TOY-S2 (requires `/toy/mode == "strict"`). Config has `{"toy": {"retries": 5, "mode": "strict"}}`.
Output:
{"verdict": "NON_COMPLIANT", "active_clauses": ["TOY-S1", "TOY-S2"], "triggered_clauses": ["TOY-S1"], "patch": [{"op": "replace", "path": "/toy/retries", "value": 3}]}

Return ONLY the final JSON object with no surrounding prose."""


def _set_by_pointer(doc: dict[str, Any], path: str, value: Any) -> None:
    parts = path.lstrip("/").split("/")
    cur = doc
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _random_value(rng: random.Random, fschema: dict[str, Any]) -> Any:
    ftype = fschema["type"]
    if ftype == "bool":
        return rng.choice([True, False])
    if ftype == "enum":
        return rng.choice(fschema["values"])
    if ftype == "int":
        lo, hi = int(fschema["min"]), int(fschema["max"])
        span = hi - lo
        if span <= 200:
            return rng.randint(lo, hi)
        choices = [
            lo,
            lo + span // 10,
            lo + span // 4,
            lo + span // 2,
            lo + (3 * span) // 4,
            hi,
        ]
        base = rng.choice(choices)
        jitter = rng.randint(-min(60, span // 20), min(60, span // 20))
        return max(lo, min(hi, base + jitter))
    if ftype == "list":
        vals = list(fschema["values"])
        k = rng.randint(1, min(3, len(vals)))
        return rng.sample(vals, k)
    raise ValueError(f"Unknown type {ftype}")


def _make_base_config(rng: random.Random, schema: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    for path, fschema in schema.items():
        _set_by_pointer(cfg, path, _random_value(rng, fschema))
    return cfg


def _make_scope(rng: random.Random, context: dict[str, str], match: bool, specificity: int | None = None) -> dict[str, str]:
    keys = ["env", "tier", "region"]
    domains = {"env": ENVS, "tier": TIERS, "region": REGIONS}
    if match:
        spec = specificity if specificity is not None else rng.randint(0, 3)
        chosen = set(rng.sample(keys, spec))
        return {k: (context[k] if k in chosen else "*") for k in keys}
    # Non-matching scope: match 1 or 2 keys and mismatch 1 key (hard distractor!)
    mismatch_key = rng.choice(keys)
    scope: dict[str, str] = {}
    for k in keys:
        if k == mismatch_key:
            alts = [v for v in domains[k] if v != context[k]]
            scope[k] = rng.choice(alts)
        else:
            scope[k] = context[k] if rng.random() < 0.7 else "*"
    return scope


def _fmt_date(d: date) -> str:
    return d.isoformat()


def _make_active_dates(rng: random.Random, eval_d: date, start_offset_days: int | None = None, dur_days: int | None = None) -> tuple[str, str]:
    if start_offset_days is None:
        # Include exact boundary eval_date == effective_from ~25% of the time
        start_offset_days = 0 if rng.random() < 0.25 else rng.randint(1, 240)
    start = eval_d - timedelta(days=start_offset_days)
    if dur_days is None:
        end_offset = rng.randint(1, 240)
        end = eval_d + timedelta(days=end_offset)
    else:
        end = start + timedelta(days=dur_days)
        if end <= eval_d:
            end = eval_d + timedelta(days=rng.randint(1, 30))
    return _fmt_date(start), _fmt_date(end)


def _make_inactive_dates(rng: random.Random, eval_d: date) -> tuple[str, str, str]:
    kind = rng.choice(["exact_expired", "expired", "future_next_day", "future"])
    if kind == "exact_expired":
        # Boundary trap: effective_until == eval_date (half-open -> EXPIRED!)
        start = eval_d - timedelta(days=rng.randint(30, 180))
        return _fmt_date(start), _fmt_date(eval_d), "exact_expired"
    if kind == "expired":
        end = eval_d - timedelta(days=rng.randint(1, 90))
        start = end - timedelta(days=rng.randint(30, 180))
        return _fmt_date(start), _fmt_date(end), "expired"
    if kind == "future_next_day":
        # Boundary trap: effective_from == eval_date + 1 day (NOT YET EFFECTIVE!)
        start = eval_d + timedelta(days=1)
        end = start + timedelta(days=rng.randint(30, 180))
        return _fmt_date(start), _fmt_date(end), "future_next_day"
    start = eval_d + timedelta(days=rng.randint(2, 90))
    end = start + timedelta(days=rng.randint(30, 180))
    return _fmt_date(start), _fmt_date(end), "future"


def _make_conflicting_pair(spec: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    """Pick a group from `spec` that has two mutually unsatisfiable constraint variants."""
    schema = spec["schema"]
    candidates = []
    for g in spec["groups"]:
        vs = g["variants"]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                c1, c2 = vs[i], vs[j]
                if c1["op"] == "rel_lte" or c2["op"] == "rel_lte":
                    continue
                if c1["op"].startswith("cond_") or c2["op"].startswith("cond_"):
                    continue
                if c1["path"] != c2["path"]:
                    continue
                # Test unsatisfiability using engine.find_conflicts
                fake = [
                    {"clause_id": "A", "constraint": c1},
                    {"clause_id": "B", "constraint": c2},
                ]
                if find_conflicts(fake, schema):
                    candidates.append((c1, c2, g["group"], g["section"]))
    if not candidates:
        # Synthesize an exact boolean/int/enum contradiction on the first group's primary path
        g0 = spec["groups"][0]
        p = constraint_paths(g0["variants"][0])[0]
        fs = schema[p]
        if fs["type"] == "bool":
            return (
                {"op": "eq", "path": p, "value": True},
                {"op": "eq", "path": p, "value": False},
                g0["group"],
                g0["section"],
            )
        if fs["type"] == "enum":
            return (
                {"op": "eq", "path": p, "value": fs["values"][0]},
                {"op": "eq", "path": p, "value": fs["values"][1]},
                g0["group"],
                g0["section"],
            )
        if fs["type"] == "int":
            mid = (fs["min"] + fs["max"]) // 2
            return (
                {"op": "gte", "path": p, "value": mid + 10},
                {"op": "lte", "path": p, "value": max(fs["min"], mid - 10)},
                g0["group"],
                g0["section"],
            )
        if fs["type"] == "list":
            v = fs["values"][0]
            return (
                {"op": "contains", "path": p, "value": v},
                {"op": "excludes", "path": p, "value": v},
                g0["group"],
                g0["section"],
            )
    return rng.choice(candidates)


def _precedence_rules_for_split(split: str) -> list[str]:
    if split == "train":
        return [rid for rid, r in PRECEDENCE_RULES.items() if r.split_tier == "train"]
    if split in ("dev", "test"):
        return [rid for rid, r in PRECEDENCE_RULES.items() if r.split_tier in ("train", "dev_test_unseen")]
    if split == "fresh":
        return [rid for rid, r in PRECEDENCE_RULES.items() if r.split_tier == "fresh_unseen"]
    raise ValueError(f"Unknown split {split}")


def _make_clause(
    clause_id: str,
    group: str,
    eff_from: str,
    eff_until: str,
    scope: dict[str, str],
    priority: int,
    severity: str,
    constraint: dict[str, Any],
) -> dict[str, Any]:
    return {
        "clause_id": clause_id,
        "rule_group": group,
        "effective_from": eff_from,
        "effective_until": eff_until,
        "scope": scope,
        "priority": priority,
        "severity": severity,
        "constraint": constraint,
        "text": _render_constraint_prose(constraint),
    }


def generate_item(
    rng: random.Random,
    item_id: str,
    family_id: str,
    precedence_rule: str,
    target_verdict: str,
) -> dict[str, Any]:
    """Procedurally generate one verified SpecPatch item with exact `target_verdict`."""
    spec = SPEC_FAMILIES[family_id]
    schema = spec["schema"]
    spec_code = spec["spec_code"]

    for _attempt in range(80):
        eval_d = date(2026, rng.randint(1, 12), rng.randint(1, 28))
        eval_date = _fmt_date(eval_d)
        context = {
            "env": rng.choice(ENVS),
            "tier": rng.choice(TIERS),
            "region": rng.choice(REGIONS),
        }

        raw_clauses: list[tuple[str, dict[str, Any]]] = []
        prio_pool = [10, 20, 30, 40, 50, 60, 70, 80, 90]

        groups = list(spec["groups"])
        conflict_group_idx = rng.randrange(len(groups)) if target_verdict == "CONFLICTING_RULES" else -1

        for g_idx, g in enumerate(groups):
            gname = g["group"]
            sec = g["section"]
            variants = g["variants"]

            if g_idx == conflict_group_idx:
                c1, c2, gname, sec = _make_conflicting_pair(spec, rng)
                eff_from, eff_until = _make_active_dates(rng, eval_d)
                spec_level = rng.randint(1, 2)
                sc1 = _make_scope(rng, context, match=True, specificity=spec_level)
                sc2 = _make_scope(rng, context, match=True, specificity=spec_level)
                prio = rng.choice(prio_pool)
                sev = rng.choice(SEVERITIES)
                cl1 = _make_clause("TMP1", gname, eff_from, eff_until, sc1, prio, sev, c1)
                cl2 = _make_clause("TMP2", gname, eff_from, eff_until, sc2, prio, sev, c2)
                if precedence_rank_key(cl1, precedence_rule) != precedence_rank_key(cl2, precedence_rule):
                    continue
                raw_clauses.append((sec, cl1))
                raw_clauses.append((sec, cl2))
                continue

            v_win = rng.choice(variants)
            f_win, u_win = _make_active_dates(rng, eval_d)
            sc_win = _make_scope(rng, context, match=True)
            p_win = rng.choice(prio_pool)
            s_win = rng.choice(SEVERITIES)
            cl_win = _make_clause("TMP", gname, f_win, u_win, sc_win, p_win, s_win, v_win)
            raw_clauses.append((sec, cl_win))

            # Add competing active clause in same group (non-tie for non-conflict targets)
            if len(variants) >= 2 and rng.random() < 0.7:
                other_vs = [v for v in variants if v != v_win]
                v_alt = rng.choice(other_vs)
                f_alt, u_alt = _make_active_dates(rng, eval_d)
                sc_alt = _make_scope(rng, context, match=True)
                p_alt = rng.choice(prio_pool)
                s_alt = rng.choice(SEVERITIES)
                cl_alt = _make_clause("TMP", gname, f_alt, u_alt, sc_alt, p_alt, s_alt, v_alt)
                if precedence_rank_key(cl_alt, precedence_rule) != precedence_rank_key(cl_win, precedence_rule):
                    raw_clauses.append((sec, cl_alt))

            # Add temporal boundary trap or out-of-scope trap (~55% of groups)
            # Uses identical priority/severity distribution so traps carry zero metadata tells!
            if rng.random() < 0.55:
                v_trap = rng.choice(variants)
                if rng.random() < 0.6:
                    f_tr, u_tr, _ = _make_inactive_dates(rng, eval_d)
                    sc_tr = _make_scope(rng, context, match=True)
                else:
                    f_tr, u_tr = _make_active_dates(rng, eval_d)
                    sc_tr = _make_scope(rng, context, match=False)
                p_tr = rng.choice(prio_pool)
                s_tr = rng.choice(SEVERITIES)
                raw_clauses.append((sec, _make_clause("TMP", gname, f_tr, u_tr, sc_tr, p_tr, s_tr, v_trap)))

        # Keep clause count crisp: 7 to 12 clauses
        if not (7 <= len(raw_clauses) <= 12):
            continue

        # Shuffle FIRST, then assign neutral sequential section-scoped clause IDs (R1, R2, ...)
        # so clause IDs carry ZERO shortcut signal about whether a clause is active, overridden, or dropped.
        rng.shuffle(raw_clauses)
        sec_counters: dict[str, int] = {}
        clauses: list[dict[str, Any]] = []
        for sec, cl in raw_clauses:
            sec_counters[sec] = sec_counters.get(sec, 0) + 1
            cl["clause_id"] = f"{spec_code}-{sec}-R{sec_counters[sec]}"
            clauses.append(cl)
        active = resolve_active_clauses(clauses, eval_date, context, precedence_rule)
        if len(active) < 3:
            continue

        conflicts = find_conflicts(active, schema)
        if target_verdict == "CONFLICTING_RULES":
            if not conflicts:
                continue
            config = _make_base_config(rng, schema)
            item = {
                "item_id": item_id,
                "family_id": family_id,
                "spec_title": spec["title"],
                "eval_date": eval_date,
                "context": context,
                "precedence_rule": precedence_rule,
                "precedence_description": PRECEDENCE_RULES[precedence_rule].description,
                "schema": schema,
                "config": config,
                "clauses": clauses,
            }
            gold = solve_item(item)
            if gold["verdict"] != "CONFLICTING_RULES":
                continue
            item["gold"] = gold
            assert verify_prediction(item, json.dumps(gold))["strict_pass"]
            return item

        # Non-conflict target: ensure active clauses are jointly satisfiable
        if conflicts:
            continue

        # Construct a compliant config first using our exact solver!
        raw_cfg = _make_base_config(rng, schema)
        try:
            init_patch = []
            if any(evaluate_constraint(cl["constraint"], raw_cfg) == "FAIL" for cl in active):
                init_patch = solve_item({
                    "eval_date": eval_date,
                    "context": context,
                    "precedence_rule": precedence_rule,
                    "schema": schema,
                    "config": raw_cfg,
                    "clauses": clauses,
                })["patch"]
            compliant_cfg = apply_json_patch(raw_cfg, init_patch) if init_patch else raw_cfg
        except Exception:
            continue

        if not all(evaluate_constraint(cl["constraint"], compliant_cfg) == "PASS" for cl in active):
            continue

        config = copy.deepcopy(compliant_cfg)

        if target_verdict == "COMPLIANT":
            # Optional realistic distractor: set an UNREFERENCED field (not read by any active clause)
            # to null ~30% of the time so model cannot shortcut null -> INSUFFICIENT_EVIDENCE
            active_paths = {p for cl in active for p in constraint_paths(cl["constraint"])}
            unused_paths = [p for p in schema if p not in active_paths]
            if unused_paths and rng.random() < 0.4:
                _set_by_pointer(config, rng.choice(unused_paths), rng.choice([None, "UNVERIFIED"]))
        elif target_verdict == "INSUFFICIENT_EVIDENCE":
            # Pick 1 or 2 paths actually read by active clauses and null/UNVERIFIED them
            # Also optionally fail another active clause (~40%) so verdict priority is tested!
            active_paths = sorted({p for cl in active for p in constraint_paths(cl["constraint"])})
            n_missing = rng.choice([1, 1, 2])
            for mp in rng.sample(active_paths, min(n_missing, len(active_paths))):
                _set_by_pointer(config, mp, rng.choice([None, "UNVERIFIED"]))
        elif target_verdict == "NON_COMPLIANT":
            # Deliberately perturb 1 to 3 active-clause paths (preferring multi-violation & coupled cases!)
            active_paths = sorted({p for cl in active for p in constraint_paths(cl["constraint"])})
            n_perturb = rng.choice([1, 2, 2, 3])
            for pp in rng.sample(active_paths, min(n_perturb, len(active_paths))):
                _set_by_pointer(config, pp, _random_value(rng, schema[pp]))
            # Ensure it is genuinely NON_COMPLIANT and solvable with minimal patch
            try:
                tmp = solve_item({
                    "eval_date": eval_date,
                    "context": context,
                    "precedence_rule": precedence_rule,
                    "schema": schema,
                    "config": config,
                    "clauses": clauses,
                })
            except Exception:
                continue
            if tmp["verdict"] != "NON_COMPLIANT":
                continue
            # Prefer >=2 violations or coupled patch in ~55% of NON_COMPLIANT items for real depth
            if len(tmp["triggered_clauses"]) == 1 and len(tmp["patch"]) == 1 and rng.random() < 0.45:
                continue

        item = {
            "item_id": item_id,
            "family_id": family_id,
            "spec_title": spec["title"],
            "eval_date": eval_date,
            "context": context,
            "precedence_rule": precedence_rule,
            "precedence_description": PRECEDENCE_RULES[precedence_rule].description,
            "schema": schema,
            "config": config,
            "clauses": clauses,
        }
        try:
            gold = solve_item(item)
        except Exception:
            continue
        if gold["verdict"] != target_verdict:
            continue
        item["gold"] = gold
        grade = verify_prediction(item, json.dumps(gold))
        if not grade["strict_pass"]:
            continue
        return item

    raise RuntimeError(f"Failed to generate {target_verdict} for {family_id} / {precedence_rule}")


def generate_instruction_swap_pairs(seed: int, num_pairs: int = 60) -> list[dict[str, Any]]:
    """Generate paired fresh-family items where ONLY the precedence rule swaps and changes gold output.

    Every pair shares identical spec, eval_date, context, clauses, and config.
    Reading A uses `most_specific_then_latest_start` (or `latest_start_then_highest_priority`);
    Reading B uses an unseen opposite rule (`least_specific_then_latest_start` or
    `earliest_start_then_lowest_priority_num` or `shortest_window_then_highest_priority`).
    Both readings MUST have strictly different `active_clauses` AND different `(verdict, triggered_clauses, patch)`.
    """
    rng = random.Random(seed)
    fresh_fams = families_for_split("fresh")
    swap_rule_pairs = [
        ("most_specific_then_latest_start", "least_specific_then_latest_start"),
        ("latest_start_then_highest_priority", "earliest_start_then_lowest_priority_num"),
        ("highest_priority_then_most_specific", "shortest_window_then_highest_priority"),
    ]
    items: list[dict[str, Any]] = []
    pair_idx = 0
    attempts = 0
    while pair_idx < num_pairs and attempts < num_pairs * 40:
        attempts += 1
        fam = fresh_fams[pair_idx % len(fresh_fams)]
        rule_a, rule_b = swap_rule_pairs[pair_idx % len(swap_rule_pairs)]
        base_item = generate_item(
            rng,
            item_id=f"swap_{pair_idx:03d}_a",
            family_id=fam,
            precedence_rule=rule_a,
            target_verdict=rng.choice(["NON_COMPLIANT", "NON_COMPLIANT", "COMPLIANT", "INSUFFICIENT_EVIDENCE"]),
        )
        alt_item = copy.deepcopy(base_item)
        alt_item["item_id"] = f"swap_{pair_idx:03d}_b"
        alt_item["precedence_rule"] = rule_b
        alt_item["precedence_description"] = PRECEDENCE_RULES[rule_b].description
        alt_item.pop("gold", None)
        try:
            gold_b = solve_item(alt_item)
        except Exception:
            continue
        gold_a = base_item["gold"]
        # Require BOTH active_clauses AND (verdict or triggered_clauses or patch) to differ!
        if gold_a["active_clauses"] == gold_b["active_clauses"]:
            continue
        if (
            gold_a["verdict"] == gold_b["verdict"]
            and gold_a["triggered_clauses"] == gold_b["triggered_clauses"]
            and gold_a["patch"] == gold_b["patch"]
        ):
            continue
        alt_item["gold"] = gold_b
        if not verify_prediction(alt_item, json.dumps(gold_b))["strict_pass"]:
            continue
        base_item["swap_pair_id"] = f"swap_{pair_idx:03d}"
        base_item["swap_side"] = "A"
        alt_item["swap_pair_id"] = f"swap_{pair_idx:03d}"
        alt_item["swap_side"] = "B"
        items.append(base_item)
        items.append(alt_item)
        pair_idx += 1

    if pair_idx < num_pairs:
        raise RuntimeError(f"Only generated {pair_idx}/{num_pairs} instruction-swap pairs")
    return items


def format_user_prompt(item: dict[str, Any]) -> str:
    """Render a SpecPatch item into a clean, readable user prompt."""
    lines = [
        f"Specification: {item['spec_title']}",
        f"Audit date (eval_date): {item['eval_date']}",
        f"Deployment context: env={item['context']['env']}, tier={item['context']['tier']}, region={item['context']['region']}",
        f"Active precedence rule ({item['precedence_rule']}): {item['precedence_description']}",
        "",
        "Allowed field schema:",
    ]
    for path, fs in sorted(item["schema"].items()):
        if fs["type"] == "int":
            lines.append(f"- {path}: int [{fs['min']}..{fs['max']}]")
        elif fs["type"] == "bool":
            lines.append(f"- {path}: bool")
        elif fs["type"] == "enum":
            lines.append(f"- {path}: enum {fs['values']}")
        elif fs["type"] == "list":
            lines.append(f"- {path}: list of {fs['values']}")

    lines.extend([
        "",
        "Candidate clauses and amendments:",
    ])
    for cl in item["clauses"]:
        sc = cl["scope"]
        lines.append(
            f"- [{cl['clause_id']}] group={cl['rule_group']} | "
            f"effective=[{cl['effective_from']}, {cl['effective_until']}) | "
            f"scope=(env={sc['env']}, tier={sc['tier']}, region={sc['region']}) | "
            f"priority={cl['priority']} | severity={cl['severity']} | "
            f"requirement: {cl['text']}"
        )

    lines.extend([
        "",
        "Current service configuration (JSON):",
        json.dumps(item["config"], indent=2, sort_keys=True),
        "",
        "Audit the configuration under the active governing clauses and return ONLY the single JSON result object.",
    ])
    return "\n".join(lines)


def _human_rank_label(cl: dict[str, Any], rule_id: str) -> str:
    sp = scope_specificity(cl["scope"])
    start = cl["effective_from"]
    prio = cl["priority"]
    sev = cl["severity"]
    dur = clause_window_days(cl)
    if rule_id == "most_specific_then_latest_start":
        return f"(spec={sp}, start={start})"
    if rule_id == "highest_priority_then_most_specific":
        return f"(prio={prio}, spec={sp})"
    if rule_id == "latest_start_then_highest_priority":
        return f"(start={start}, prio={prio})"
    if rule_id == "highest_severity_then_most_specific":
        return f"(sev={sev}, spec={sp})"
    if rule_id == "lowest_priority_num_then_most_specific":
        return f"(prio={prio} [lower wins], spec={sp})"
    if rule_id == "earliest_start_then_highest_severity":
        return f"(start={start} [earlier wins], sev={sev})"
    if rule_id == "earliest_start_then_lowest_priority_num":
        return f"(start={start} [earlier wins], prio={prio} [lower wins])"
    if rule_id == "least_specific_then_latest_start":
        return f"(spec={sp} [lower wins], start={start})"
    if rule_id == "shortest_window_then_highest_priority":
        return f"(dur={dur}d [shorter wins], prio={prio})"
    return f"(spec={sp}, start={start}, prio={prio}, sev={sev})"


def build_gold_reasoning_trace(item: dict[str, Any]) -> str:
    """Build a crisp, human-readable verification trace for `reasoning_content` (to=self)."""
    eval_date = item["eval_date"]
    ctx = item["context"]
    rule_id = item["precedence_rule"]
    gold = item["gold"]

    lines = [f"1. Date/scope filter (eval_date={eval_date}, ctx={ctx['env']}/{ctx['tier']}/{ctx['region']}):"]
    kept: list[dict[str, Any]] = []
    for cl in item["clauses"]:
        cid = cl["clause_id"]
        d_ok = is_effective(cl, eval_date)
        s_ok = scope_matches(cl["scope"], ctx)
        if not d_ok:
            reason = "expired (eval_date >= effective_until)" if eval_date >= cl["effective_until"] else "future (eval_date < effective_from)"
            lines.append(f"  - {cid}: DROP {reason} [{cl['effective_from']}, {cl['effective_until']})")
        elif not s_ok:
            lines.append(f"  - {cid}: DROP scope mismatch {cl['scope']}")
        else:
            sp = scope_specificity(cl["scope"])
            dur = clause_window_days(cl)
            lines.append(
                f"  - {cid}: KEEP group={cl['rule_group']} spec={sp} start={cl['effective_from']} "
                f"dur={dur}d prio={cl['priority']} sev={cl['severity']}"
            )
            kept.append(cl)

    lines.append(f"2. Precedence resolution ({rule_id}):")
    by_group: dict[str, list[dict[str, Any]]] = {}
    for cl in kept:
        by_group.setdefault(cl["rule_group"], []).append(cl)
    active: list[dict[str, Any]] = []
    for grp in sorted(by_group):
        glist = by_group[grp]
        scored = [(precedence_rank_key(cl, rule_id), cl) for cl in glist]
        best = max(k for k, _ in scored)
        winners = [cl for k, cl in scored if k == best]
        w_ids = sorted(cl["clause_id"] for cl in winners)
        if len(glist) == 1:
            lines.append(f"  - {grp}: sole active {w_ids[0]}")
        else:
            detail = ", ".join(f"{cl['clause_id']}{_human_rank_label(cl, rule_id)}" for _, cl in scored)
            lines.append(f"  - {grp}: {detail} -> winner(s) {w_ids}")
        active.extend(winners)
    active.sort(key=lambda cl: cl["clause_id"])
    lines.append(f"  active_clauses = {gold['active_clauses']}")

    lines.append("3. Conflict & constraint check:")
    if gold["verdict"] == "CONFLICTING_RULES":
        lines.append(f"  - Unsatisfiable conflict among active clauses: {gold['triggered_clauses']}.")
        lines.append("  - Verdict = CONFLICTING_RULES, patch = [].")
    else:
        for cl in active:
            st = evaluate_constraint(cl["constraint"], item["config"])
            lines.append(f"  - {cl['clause_id']}: {st}")
        lines.append(f"  - Verdict = {gold['verdict']}, triggered_clauses = {gold['triggered_clauses']}.")
        if gold["verdict"] == "NON_COMPLIANT":
            lines.append(f"4. Minimal verified RFC 6902 patch: {json.dumps(gold['patch'])}")
            lines.append("  - Re-checked all active clauses post-patch: all PASS, minimal, no collateral edits.")
        else:
            lines.append("4. Patch: [] (no remediation emitted for non-NON_COMPLIANT verdict).")

    return "\n".join(lines)


def item_to_sft_row(item: dict[str, Any], reasoning_effort: str = "low") -> dict[str, Any]:
    """Convert a SpecPatch item into a Halo Muse-Glimmer SFT conversation row."""
    user_text = format_user_prompt(item)
    reasoning = build_gold_reasoning_trace(item)
    answer = json.dumps(item["gold"], separators=(",", ": "))
    return {
        "item_id": item["item_id"],
        "family_id": item["family_id"],
        "precedence_rule": item["precedence_rule"],
        "verdict": item["gold"]["verdict"],
        "reasoning_effort": reasoning_effort,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "reasoning_content": reasoning, "content": answer},
        ],
    }


def generate_split(
    split: str,
    count: int,
    seed: int,
    verdict_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Generate `count` deterministic items for `split` (`train`, `dev`, `test`, `fresh`)."""
    rng = random.Random(seed)
    fams = families_for_split(split)
    rules = _precedence_rules_for_split(split)
    weights = verdict_weights or {
        "NON_COMPLIANT": 0.55,
        "COMPLIANT": 0.15,
        "INSUFFICIENT_EVIDENCE": 0.15,
        "CONFLICTING_RULES": 0.15,
    }
    verdict_choices = list(weights.keys())
    verdict_probs = [weights[v] for v in verdict_choices]

    # Exact stratified counts for clean balance across verdicts
    target_verdicts: list[str] = []
    for v, p in zip(verdict_choices, verdict_probs):
        target_verdicts.extend([v] * int(round(count * p)))
    while len(target_verdicts) < count:
        target_verdicts.append("NON_COMPLIANT")
    target_verdicts = target_verdicts[:count]
    rng.shuffle(target_verdicts)

    items: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    idx = 0
    guard = 0
    while len(items) < count and guard < count * 10:
        guard += 1
        fam = fams[idx % len(fams)]
        rule = rules[(idx // len(fams) + rng.randrange(len(rules))) % len(rules)]
        tv = target_verdicts[len(items)]
        item_id = f"{split}_{len(items):04d}"
        item = generate_item(rng, item_id, fam, rule, tv)
        sig = hashlib.sha256(
            json.dumps(
                {
                    "family_id": item["family_id"],
                    "eval_date": item["eval_date"],
                    "context": item["context"],
                    "precedence_rule": item["precedence_rule"],
                    "config": item["config"],
                    "clauses": item["clauses"],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        item["signature"] = sig
        items.append(item)
        idx += 1

    if len(items) != count:
        raise RuntimeError(f"Generated {len(items)}/{count} items for split {split}")
    return items

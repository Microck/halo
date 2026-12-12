"""Deterministic SpecPatch v2 procedural generator, DAG builder, prompt renderer, and trace builder.

SpecPatch v2 adds multi-hop acyclic `supersedes`/`revokes` policy DAGs (including
revocation-of-revocation restoration and expired/out-of-scope revoker traps),
coupled arithmetic invariants (`linear_lte`), and 15-20 shuffled clauses with
neutral IDs and zero metadata shortcut tells.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ft_meta.engine import (
    PRECEDENCE_RULES,
    apply_json_patch,
    clause_window_days,
    constraint_paths,
    evaluate_constraint,
    find_conflicts,
    is_effective,
    precedence_rank_key,
    resolve_active_clauses,
    resolve_dag_liveness,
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
Given a service JSON configuration, an audit date, a deployment context, a stated precedence rule, and a specification handbook containing clauses and dated amendments (with optional `supersedes`, `revokes`, and `requires_active` links), determine the exact active governing clauses, the compliance verdict, the triggered clauses, and (only when NON_COMPLIANT) a minimal executable RFC 6902 JSON Patch.

Exact four-stage resolution rules:
1. Date & Scope filter: a clause survives Stage 1 iff `effective_from <= eval_date < effective_until` (half-open: `eval_date == effective_until` is EXPIRED; `eval_date < effective_from` is NOT YET EFFECTIVE) AND every scope field (`env`, `tier`, `region`) is `"*"` or equals the context value. Dropped clauses have NO effect (they cannot supersede, revoke, or satisfy `requires_active`).
2. Acyclic DAG dependency & revocation resolution: among Stage-1 surviving clauses, evaluate `requires_active`, `supersedes`, and `revokes` links in topological order. A surviving clause `X` is LIVE iff BOTH:
   (a) EVERY clause listed in `X.requires_active` survived Stage 1 AND is LIVE (if a required clause was dropped or deactivated, `X` is deactivated too!), AND
   (b) NO surviving LIVE clause `Y` lists `X` in `Y.supersedes` or `Y.revokes`.
   (Example: if live `C` revokes `B` and `B` supersedes `A`, then `B` is deactivated, `A` is RESTORED, and any clause `E` with `requires_active=[B]` is ALSO deactivated; if `C` was dropped in Stage 1, `B` stays live, deactivates `A`, and keeps `E` live.)
3. Per-group precedence resolution: group all LIVE clauses by `rule_group`. Within each `rule_group`, keep ONLY the top-ranked winning clause(s) under the item's stated `precedence_rule` and DROP all lower-ranked clauses in that group. Exact ties remain jointly active. Clauses in different rule groups do not override each other.
4. Conflict detection, evaluation, verdict priority & patching:
   - If surviving active clauses impose mutually unsatisfiable constraints (tied clauses or coupled constraints with no valid solution), `verdict` is `"CONFLICTING_RULES"`, `triggered_clauses` lists all conflicting active clause IDs (sorted), and `patch` is `[]`.
   - Otherwise evaluate each active clause: `"UNKNOWN"` if any field it reads is missing, `null`, or `"UNVERIFIED"` (except a conditional clause whose `if` condition is known false, which is vacuously `"PASS"`), else `"PASS"` or `"FAIL"`.
   - Strict verdict priority: `CONFLICTING_RULES` > `INSUFFICIENT_EVIDENCE` (any active clause `"UNKNOWN"`) > `NON_COMPLIANT` (any active clause `"FAIL"`) > `COMPLIANT` (all `"PASS"`).
   - Output strictly one JSON object with exact keys:
     - `verdict`: `"COMPLIANT" | "NON_COMPLIANT" | "INSUFFICIENT_EVIDENCE" | "CONFLICTING_RULES"`
     - `active_clauses`: sorted list of ONLY the winning live clause IDs after Stages 1-3
     - `triggered_clauses`: sorted list of conflicting / unknown / failed active clause IDs (`[]` if `COMPLIANT`)
     - `patch`: `[]` unless `verdict == "NON_COMPLIANT"`, in which case a minimal RFC 6902 JSON Patch (`replace`/`add`/`remove`) that makes EVERY active clause `PASS` (including conditional and arithmetic invariants), preserves schema types, touches only violated or coupled paths, and has no redundant ops.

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
        choices = [lo, lo + span // 10, lo + span // 4, lo + span // 2, lo + (3 * span) // 4, hi]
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
    mismatch_key = rng.choice(keys)
    scope: dict[str, str] = {}
    for k in keys:
        if k == mismatch_key:
            alts = [v for v in domains[k] if v != context[k]]
            scope[k] = rng.choice(alts)
        else:
            scope[k] = context[k] if rng.random() < 0.75 else "*"
    return scope


def _fmt_date(d: date) -> str:
    return d.isoformat()


def _make_active_dates(rng: random.Random, eval_d: date) -> tuple[str, str]:
    start_offset = 0 if rng.random() < 0.25 else rng.randint(1, 240)
    start = eval_d - timedelta(days=start_offset)
    end = eval_d + timedelta(days=rng.randint(1, 240))
    return _fmt_date(start), _fmt_date(end)


def _make_inactive_dates(rng: random.Random, eval_d: date) -> tuple[str, str]:
    kind = rng.choice(["exact_expired", "expired", "future_next_day", "future"])
    if kind == "exact_expired":
        start = eval_d - timedelta(days=rng.randint(30, 180))
        return _fmt_date(start), _fmt_date(eval_d)
    if kind == "expired":
        end = eval_d - timedelta(days=rng.randint(1, 60))
        start = end - timedelta(days=rng.randint(30, 180))
        return _fmt_date(start), _fmt_date(end)
    if kind == "future_next_day":
        start = eval_d + timedelta(days=1)
        end = start + timedelta(days=rng.randint(30, 180))
        return _fmt_date(start), _fmt_date(end)
    start = eval_d + timedelta(days=rng.randint(2, 60))
    end = start + timedelta(days=rng.randint(30, 180))
    return _fmt_date(start), _fmt_date(end)


def _make_conflicting_pair(spec: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    schema = spec["schema"]
    candidates = []
    for g in spec["groups"]:
        vs = g["variants"]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                c1, c2 = vs[i], vs[j]
                if c1["op"] in ("rel_lte", "linear_lte") or c2["op"] in ("rel_lte", "linear_lte"):
                    continue
                if c1["op"].startswith("cond_") or c2["op"].startswith("cond_"):
                    continue
                if c1["path"] != c2["path"]:
                    continue
                fake = [{"clause_id": "A", "constraint": c1}, {"clause_id": "B", "constraint": c2}]
                if find_conflicts(fake, schema):
                    candidates.append((c1, c2, g["group"], g["section"]))
    if not candidates:
        g0 = spec["groups"][0]
        p = constraint_paths(g0["variants"][0])[0]
        fs = schema[p]
        if fs["type"] == "bool":
            return ({"op": "eq", "path": p, "value": True}, {"op": "eq", "path": p, "value": False}, g0["group"], g0["section"])
        if fs["type"] == "enum":
            return ({"op": "eq", "path": p, "value": fs["values"][0]}, {"op": "eq", "path": p, "value": fs["values"][1]}, g0["group"], g0["section"])
        if fs["type"] == "int":
            mid = (fs["min"] + fs["max"]) // 2
            return ({"op": "gte", "path": p, "value": mid + 10}, {"op": "lte", "path": p, "value": max(fs["min"], mid - 10)}, g0["group"], g0["section"])
        v = fs["values"][0]
        return ({"op": "contains", "path": p, "value": v}, {"op": "excludes", "path": p, "value": v}, g0["group"], g0["section"])
    return rng.choice(candidates)


def _upgrade_rel_constraint(c: dict[str, Any], schema: dict[str, dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    """Optionally turn a `rel_lte` into an exact arithmetic `linear_lte` invariant."""
    if c["op"] != "rel_lte" or rng.random() < 0.35:
        return c
    lp, rp = c["left_path"], c["right_path"]
    l_min, r_max = schema[lp]["min"], schema[rp]["max"]
    span = r_max - l_min
    if span >= 200 and rng.random() < 0.5:
        mult = 2 if (2 * l_min < r_max) else 1
        offset = 0 if mult == 2 else max(10, min(120, span // 20))
        return {"op": "linear_lte", "left_path": lp, "right_path": rp, "mult": mult, "offset": offset}
    offset = max(1, min(60, span // 15)) if span >= 30 else 0
    if offset > 0 and l_min + offset < r_max:
        return {"op": "linear_lte", "left_path": lp, "right_path": rp, "mult": 1, "offset": offset}
    return c


def _precedence_rules_for_split(split: str) -> list[str]:
    if split == "train":
        return [rid for rid, r in PRECEDENCE_RULES.items() if r.split_tier == "train"]
    if split in ("dev", "test"):
        return [rid for rid, r in PRECEDENCE_RULES.items() if r.split_tier in ("train", "dev_test_unseen")]
    if split == "fresh":
        return [rid for rid, r in PRECEDENCE_RULES.items() if r.split_tier == "fresh_unseen"]
    raise ValueError(f"Unknown split {split}")


def _make_clause(
    tag: str,
    section: str,
    group: str,
    eff_from: str,
    eff_until: str,
    scope: dict[str, str],
    priority: int,
    severity: str,
    constraint: dict[str, Any],
    supersedes_tags: list[str] | None = None,
    revokes_tags: list[str] | None = None,
    requires_active_tags: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "_tag": tag,
        "_section": section,
        "clause_id": "",
        "rule_group": group,
        "effective_from": eff_from,
        "effective_until": eff_until,
        "scope": scope,
        "priority": priority,
        "severity": severity,
        "supersedes": list(supersedes_tags or []),
        "revokes": list(revokes_tags or []),
        "requires_active": list(requires_active_tags or []),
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
    """Generate one verified SpecPatch v2 item (15-20 clauses with multi-hop DAG chains)."""
    spec = SPEC_FAMILIES[family_id]
    schema = spec["schema"]
    spec_code = spec["spec_code"]
    prio_pool = [10, 20, 30, 40, 50, 60, 70, 80, 90]

    for _attempt in range(90):
        eval_d = date(2026, rng.randint(1, 12), rng.randint(1, 28))
        eval_date = _fmt_date(eval_d)
        context = {
            "env": rng.choice(ENVS),
            "tier": rng.choice(TIERS),
            "region": rng.choice(REGIONS),
        }

        raw_clauses: list[dict[str, Any]] = []
        tag_counter = 0

        def new_tag() -> str:
            nonlocal tag_counter
            tag_counter += 1
            return f"T{tag_counter}"

        groups = list(spec["groups"])
        conflict_group_idx = rng.randrange(len(groups)) if target_verdict == "CONFLICTING_RULES" else -1

        # Track anchor tags per group so we can wire 2-hop and 3-hop DAG chains cleanly (acyclic by level!)
        group_anchors: list[tuple[int, str, dict[str, Any]]] = []

        for g_idx, g in enumerate(groups):
            gname = g["group"]
            sec = g["section"]
            variants = g["variants"]

            if g_idx == conflict_group_idx:
                c1, c2, gname, sec = _make_conflicting_pair(spec, rng)
                eff_from, eff_until = _make_active_dates(rng, eval_d)
                sp_lvl = rng.randint(1, 2)
                sc1 = _make_scope(rng, context, match=True, specificity=sp_lvl)
                sc2 = _make_scope(rng, context, match=True, specificity=sp_lvl)
                prio = rng.choice(prio_pool)
                sev = rng.choice(SEVERITIES)
                cl1 = _make_clause(new_tag(), sec, gname, eff_from, eff_until, sc1, prio, sev, c1)
                cl2 = _make_clause(new_tag(), sec, gname, eff_from, eff_until, sc2, prio, sev, c2)
                if precedence_rank_key(cl1, precedence_rule) != precedence_rank_key(cl2, precedence_rule):
                    continue
                raw_clauses.extend([cl1, cl2])
                # Also add a competing loser + an inactive revoker trap targeting cl1 (broken revoker!)
                if rng.random() < 0.7:
                    f_tr, u_tr = _make_inactive_dates(rng, eval_d)
                    sc_tr = _make_scope(rng, context, match=True)
                    raw_clauses.append(_make_clause(
                        new_tag(), sec, gname, f_tr, u_tr, sc_tr,
                        rng.choice(prio_pool), rng.choice(SEVERITIES), c1,
                        revokes_tags=[cl1["_tag"]],
                    ))
                continue

            # Primary clause A
            v_a = _upgrade_rel_constraint(rng.choice(variants), schema, rng)
            f_a, u_a = _make_active_dates(rng, eval_d)
            sc_a = _make_scope(rng, context, match=True)
            t_a = new_tag()
            cl_a = _make_clause(t_a, sec, gname, f_a, u_a, sc_a, rng.choice(prio_pool), rng.choice(SEVERITIES), v_a)
            raw_clauses.append(cl_a)
            group_anchors.append((g_idx, t_a, g))

            # Competing active clause B in same group (~55% of groups to keep total clauses 13-17)
            if len(variants) >= 2 and rng.random() < 0.55:
                other_vs = [v for v in variants if v != v_a]
                v_b = _upgrade_rel_constraint(rng.choice(other_vs), schema, rng)
                f_b, u_b = _make_active_dates(rng, eval_d)
                sc_b = _make_scope(rng, context, match=True)
                cl_b = _make_clause(new_tag(), sec, gname, f_b, u_b, sc_b, rng.choice(prio_pool), rng.choice(SEVERITIES), v_b)
                if precedence_rank_key(cl_b, precedence_rule) != precedence_rank_key(cl_a, precedence_rule):
                    raw_clauses.append(cl_b)

            # Temporal boundary trap or out-of-scope trap (~45% of groups)
            if rng.random() < 0.45:
                v_tr = _upgrade_rel_constraint(rng.choice(variants), schema, rng)
                if rng.random() < 0.55:
                    f_tr, u_tr = _make_inactive_dates(rng, eval_d)
                    sc_tr = _make_scope(rng, context, match=True)
                else:
                    f_tr, u_tr = _make_active_dates(rng, eval_d)
                    sc_tr = _make_scope(rng, context, match=False)
                raw_clauses.append(_make_clause(
                    new_tag(), sec, gname, f_tr, u_tr, sc_tr,
                    rng.choice(prio_pool), rng.choice(SEVERITIES), v_tr,
                ))

        # --- Inject 3 dense mixed dependency + revocation DAG chains (13-17 clauses total!) ---
        # Pattern 1 (dep_collapse_4hop): E requires_active [B], B supersedes [A], C(live) revokes [B]
        #   -> C kills B -> A is RESTORED AND E collapses (missing_dep:B)!
        # Pattern 2 (dep_restore_4hop): E requires_active [B], B supersedes [A], C(surv) revokes [B], D(live) revokes [C]
        #   -> D kills C -> B is RESTORED -> A is deactivated AND E stays LIVE!
        # Pattern 3 (dep_broken_revoker_3hop): E requires_active [A], B(surv) supersedes [A], C(expired/oos) revokes [B]
        #   -> C dropped -> B stays live -> B kills A -> E collapses too!
        if len(group_anchors) >= 3:
            chosen_anchors = rng.sample(group_anchors, 3)
            chain_patterns = ["dep_collapse_4hop", "dep_restore_4hop", "dep_broken_revoker_3hop"]
            rng.shuffle(chain_patterns)

            for (g_idx, target_tag, g), pat in zip(chosen_anchors, chain_patterns):
                gname = g["group"]
                sec = g["section"]
                variants = g["variants"]
                v_b = _upgrade_rel_constraint(rng.choice(variants), schema, rng)
                f_b, u_b = _make_active_dates(rng, eval_d)
                sc_b = _make_scope(rng, context, match=True)
                t_b = new_tag()
                cl_b = _make_clause(
                    t_b, sec, gname, f_b, u_b, sc_b,
                    rng.choice(prio_pool), rng.choice(SEVERITIES), v_b,
                    supersedes_tags=[target_tag],
                )
                raw_clauses.append(cl_b)

                other_g = groups[(g_idx + 1) % len(groups)]
                other_g2 = groups[(g_idx + 2) % len(groups)]

                if pat == "dep_collapse_4hop":
                    # Live C revokes B; E depends on B (so E collapses too!)
                    t_c = new_tag()
                    raw_clauses.append(_make_clause(
                        t_c, other_g["section"], other_g["group"],
                        *_make_active_dates(rng, eval_d), _make_scope(rng, context, match=True),
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g["variants"]), schema, rng),
                        revokes_tags=[t_b],
                    ))
                    raw_clauses.append(_make_clause(
                        new_tag(), other_g2["section"], other_g2["group"],
                        *_make_active_dates(rng, eval_d), _make_scope(rng, context, match=True),
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g2["variants"]), schema, rng),
                        requires_active_tags=[t_b],
                    ))
                elif pat == "dep_restore_4hop":
                    # D(live) revokes C -> C(surv) revokes B -> B restored -> E(requires B) stays LIVE!
                    t_c = new_tag()
                    raw_clauses.append(_make_clause(
                        t_c, other_g["section"], other_g["group"],
                        *_make_active_dates(rng, eval_d), _make_scope(rng, context, match=True),
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g["variants"]), schema, rng),
                        revokes_tags=[t_b],
                    ))
                    raw_clauses.append(_make_clause(
                        new_tag(), other_g2["section"], other_g2["group"],
                        *_make_active_dates(rng, eval_d), _make_scope(rng, context, match=True),
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g2["variants"]), schema, rng),
                        revokes_tags=[t_c],
                    ))
                    raw_clauses.append(_make_clause(
                        new_tag(), other_g["section"], other_g["group"],
                        *_make_active_dates(rng, eval_d), _make_scope(rng, context, match=True),
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g["variants"]), schema, rng),
                        requires_active_tags=[t_b],
                    ))
                elif pat == "dep_broken_revoker_3hop":
                    # C(expired/oos) tries to revoke B -> fails -> B kills A -> E(requires A) collapses!
                    if rng.random() < 0.6:
                        f_c, u_c = _make_inactive_dates(rng, eval_d)
                        sc_c = _make_scope(rng, context, match=True)
                    else:
                        f_c, u_c = _make_active_dates(rng, eval_d)
                        sc_c = _make_scope(rng, context, match=False)
                    raw_clauses.append(_make_clause(
                        new_tag(), other_g["section"], other_g["group"],
                        f_c, u_c, sc_c,
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g["variants"]), schema, rng),
                        revokes_tags=[t_b],
                    ))
                    raw_clauses.append(_make_clause(
                        new_tag(), other_g2["section"], other_g2["group"],
                        *_make_active_dates(rng, eval_d), _make_scope(rng, context, match=True),
                        rng.choice(prio_pool), rng.choice(SEVERITIES),
                        _upgrade_rel_constraint(rng.choice(other_g2["variants"]), schema, rng),
                        requires_active_tags=[target_tag],
                    ))

        # Tight, crisp clause count: 14 to 19 clauses (prevents base truncation while maximizing DAG depth!)
        if not (14 <= len(raw_clauses) <= 19):
            continue

        # Shuffle FIRST, then assign neutral section-scoped IDs (R1, R2, ...) and remap supersedes/revokes!
        rng.shuffle(raw_clauses)
        sec_counters: dict[str, int] = {}
        tag_to_cid: dict[str, str] = {}
        for cl in raw_clauses:
            sec = cl["_section"]
            sec_counters[sec] = sec_counters.get(sec, 0) + 1
            cid = f"{spec_code}-{sec}-R{sec_counters[sec]}"
            cl["clause_id"] = cid
            tag_to_cid[cl["_tag"]] = cid

        clauses: list[dict[str, Any]] = []
        for cl in raw_clauses:
            clean = {
                "clause_id": cl["clause_id"],
                "rule_group": cl["rule_group"],
                "effective_from": cl["effective_from"],
                "effective_until": cl["effective_until"],
                "scope": cl["scope"],
                "priority": cl["priority"],
                "severity": cl["severity"],
                "supersedes": sorted(tag_to_cid[t] for t in cl["supersedes"] if t in tag_to_cid),
                "revokes": sorted(tag_to_cid[t] for t in cl["revokes"] if t in tag_to_cid),
                "requires_active": sorted(tag_to_cid[t] for t in cl["requires_active"] if t in tag_to_cid),
                "constraint": cl["constraint"],
                "text": cl["text"],
            }
            clauses.append(clean)

        # Verify DAG acyclic and resolve active clauses
        try:
            active = resolve_active_clauses(clauses, eval_date, context, precedence_rule)
        except Exception:
            continue
        if len(active) < 4:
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
            if verify_prediction(item, json.dumps(gold))["strict_pass"]:
                return item
            continue

        if conflicts:
            continue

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
            active_paths = {p for cl in active for p in constraint_paths(cl["constraint"])}
            unused_paths = [p for p in schema if p not in active_paths]
            if unused_paths and rng.random() < 0.45:
                _set_by_pointer(config, rng.choice(unused_paths), rng.choice([None, "UNVERIFIED"]))
        elif target_verdict == "INSUFFICIENT_EVIDENCE":
            active_paths = sorted({p for cl in active for p in constraint_paths(cl["constraint"])})
            n_missing = rng.choice([1, 1, 2])
            for mp in rng.sample(active_paths, min(n_missing, len(active_paths))):
                _set_by_pointer(config, mp, rng.choice([None, "UNVERIFIED"]))
        elif target_verdict == "NON_COMPLIANT":
            active_paths = sorted({p for cl in active for p in constraint_paths(cl["constraint"])})
            n_perturb = rng.choice([2, 2, 3])
            for pp in rng.sample(active_paths, min(n_perturb, len(active_paths))):
                _set_by_pointer(config, pp, _random_value(rng, schema[pp]))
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
            if len(tmp["triggered_clauses"]) == 1 and len(tmp["patch"]) == 1 and rng.random() < 0.55:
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
        if verify_prediction(item, json.dumps(gold))["strict_pass"]:
            return item

    raise RuntimeError(f"Failed to generate v2 {target_verdict} for {family_id} / {precedence_rule}")


def generate_instruction_swap_pairs(seed: int, num_pairs: int = 60) -> list[dict[str, Any]]:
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


_EXCERPT_CACHE: dict[str, Any] | None = None


def _load_spec_excerpts() -> dict[str, Any]:
    global _EXCERPT_CACHE
    if _EXCERPT_CACHE is None:
        p = Path(__file__).resolve().parent / "corpus" / "spec_excerpts.json"
        _EXCERPT_CACHE = json.loads(p.read_text(encoding="utf-8"))
    return _EXCERPT_CACHE


def _render_clause_memo(cl: dict[str, Any], style_idx: int) -> str:
    """Render a clause in realistic RFC/change-control memo prose (100% exact & unambiguous)."""
    sc = cl["scope"]
    cid = cl["clause_id"]
    grp = cl["rule_group"]
    ef, eu = cl["effective_from"], cl["effective_until"]
    pr, sv = cl["priority"], cl["severity"]
    req = cl["text"]

    scope_str = f"env={sc['env']}, tier={sc['tier']}, region={sc['region']}"
    link_bits = []
    if cl.get("requires_active"):
        link_bits.append(f"requires_active {', '.join(cl['requires_active'])}")
    if cl.get("supersedes"):
        link_bits.append(f"supersedes {', '.join(cl['supersedes'])}")
    if cl.get("revokes"):
        link_bits.append(f"revokes {', '.join(cl['revokes'])}")
    link_str = (" Action: " + "; ".join(link_bits) + ".") if link_bits else ""

    if style_idx % 3 == 0:
        return (
            f"Clause [{cid}] (group `{grp}`, priority {pr}, severity {sv}): "
            f"Effective from {ef} up to (exclusive) {eu} for scope ({scope_str})."
            f"{link_str} Normative requirement: {req}"
        )
    if style_idx % 3 == 1:
        return (
            f"Amendment [{cid}] - Group: `{grp}`. Window: [{ef}, {eu}). "
            f"Applies to ({scope_str}) at priority {pr} / {sv} severity."
            f"{link_str} Rule: {req}"
        )
    return (
        f"Policy Bulletin [{cid}] governing `{grp}` | Active window [{ef}, {eu}) | "
        f"Target scope ({scope_str}) | Priority={pr}, Severity={sv}."
        f"{link_str} Requirement: {req}"
    )


def format_user_prompt(item: dict[str, Any]) -> str:
    """Render a SpecPatch v3 long-context RFC handbook prompt (>3,200 tokens across 2,048 window).

    Interleaves real Firecrawl-harvested RFC/W3C normative excerpts between three clause
    ledgers (Baseline, Operational Overrides, Late Errata/Revocations) so multi-hop DAG
    chains and competing clauses span strictly across Muse Glimmer's 2,048-token sliding window.
    """
    excerpts = _load_spec_excerpts().get(item["family_id"], {})
    blocks = excerpts.get("blocks", [])
    clauses = item["clauses"]
    n = len(clauses)
    c1 = clauses[: n // 3]
    c2 = clauses[n // 3 : (2 * n) // 3]
    c3 = clauses[(2 * n) // 3 :]

    lines = [
        f"Specification Handbook: {item['spec_title']}",
        f"Source URL: {excerpts.get('url', 'N/A')} | License: {excerpts.get('license', 'Permissive')}",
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

    lines.extend(["", "=== PART 1: BASELINE SPECIFICATION PROFILE CLAUSES ==="])
    for i, cl in enumerate(c1):
        lines.append(f"- {_render_clause_memo(cl, i)}")

    if len(blocks) >= 1:
        lines.extend([
            "",
            f"=== NORMATIVE REFERENCE EXCERPT A ({item['spec_title']}) ===",
            blocks[0]["text"],
        ])

    lines.extend(["", "=== PART 2: OPERATIONAL & REGIONAL AMENDMENTS ==="])
    for i, cl in enumerate(c2, start=len(c1)):
        lines.append(f"- {_render_clause_memo(cl, i)}")

    if len(blocks) >= 3:
        lines.extend([
            "",
            f"=== NORMATIVE REFERENCE EXCERPT B ({item['spec_title']}) ===",
            blocks[2]["text"],
        ])

    lines.extend(["", "=== PART 3: LATE ERRATA, WAIVERS & REVOCATION NOTICES ==="])
    for i, cl in enumerate(c3, start=len(c1) + len(c2)):
        lines.append(f"- {_render_clause_memo(cl, i)}")

    lines.extend([
        "",
        "=== TARGET SERVICE CONFIGURATION (JSON) ===",
        json.dumps(item["config"], indent=2, sort_keys=True),
        "",
        "Audit the configuration across ALL clauses from Parts 1, 2, and 3 under Stages 1-4 and return ONLY the single JSON result object.",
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
        return f"(prio={prio} [low], spec={sp})"
    if rule_id == "earliest_start_then_highest_severity":
        return f"(start={start} [early], sev={sev})"
    if rule_id == "earliest_start_then_lowest_priority_num":
        return f"(start={start} [early], prio={prio} [low])"
    if rule_id == "least_specific_then_latest_start":
        return f"(spec={sp} [low], start={start})"
    if rule_id == "shortest_window_then_highest_priority":
        return f"(dur={dur}d [short], prio={prio})"
    return f"(spec={sp}, start={start}, prio={prio}, sev={sev})"


def build_gold_reasoning_trace(item: dict[str, Any]) -> str:
    """Build a compact, algorithmic 4-stage verification trace for `reasoning_content` (to=self)."""
    eval_date = item["eval_date"]
    ctx = item["context"]
    rule_id = item["precedence_rule"]
    gold = item["gold"]

    lines = [f"Stage 1 (date={eval_date}, ctx={ctx['env']}/{ctx['tier']}/{ctx['region']}):"]
    surviving: list[dict[str, Any]] = []
    dropped_notes: list[str] = []
    for cl in item["clauses"]:
        cid = cl["clause_id"]
        if not is_effective(cl, eval_date):
            why = "exp" if eval_date >= cl["effective_until"] else "fut"
            dropped_notes.append(f"{cid}({why})")
        elif not scope_matches(cl["scope"], ctx):
            dropped_notes.append(f"{cid}(scope)")
        else:
            surviving.append(cl)
    lines.append(f"  Dropped: {', '.join(dropped_notes) if dropped_notes else 'none'}")
    lines.append(f"  Surviving ({len(surviving)}): {[c['clause_id'] for c in surviving]}")

    live, deactivated_by = resolve_dag_liveness(surviving)
    lines.append("Stage 2 (DAG supersedes/revokes):")
    if deactivated_by:
        deact_str = ", ".join(f"{k}<-{v}" for k, v in sorted(deactivated_by.items()))
        lines.append(f"  Deactivated: {deact_str}")
    else:
        lines.append("  Deactivated: none")
    lines.append(f"  Live ({len(live)}): {[c['clause_id'] for c in live]}")

    lines.append(f"Stage 3 (precedence={rule_id}):")
    by_group: dict[str, list[dict[str, Any]]] = {}
    for cl in live:
        by_group.setdefault(cl["rule_group"], []).append(cl)
    active: list[dict[str, Any]] = []
    for grp in sorted(by_group):
        glist = by_group[grp]
        scored = [(precedence_rank_key(cl, rule_id), cl) for cl in glist]
        best = max(k for k, _ in scored)
        winners = [cl for k, cl in scored if k == best]
        w_ids = sorted(cl["clause_id"] for cl in winners)
        if len(glist) == 1:
            lines.append(f"  {grp}: {w_ids[0]}")
        else:
            detail = ", ".join(f"{cl['clause_id']}{_human_rank_label(cl, rule_id)}" for _, cl in scored)
            lines.append(f"  {grp}: {detail} => {w_ids}")
        active.extend(winners)
    active.sort(key=lambda cl: cl["clause_id"])
    lines.append(f"  active_clauses = {gold['active_clauses']}")

    lines.append("Stage 4 (conflicts, eval, patch):")
    if gold["verdict"] == "CONFLICTING_RULES":
        lines.append(f"  Conflict: {gold['triggered_clauses']} -> CONFLICTING_RULES, patch=[]")
    else:
        evals = ", ".join(f"{cl['clause_id']}={evaluate_constraint(cl['constraint'], item['config'])}" for cl in active)
        lines.append(f"  Checks: {evals}")
        lines.append(f"  Verdict={gold['verdict']}, triggered={gold['triggered_clauses']}")
        if gold["verdict"] == "NON_COMPLIANT":
            lines.append(f"  Minimal patch: {json.dumps(gold['patch'])} (verified all active PASS)")
        else:
            lines.append("  Patch: []")

    return "\n".join(lines)


def item_to_sft_row(item: dict[str, Any], reasoning_effort: str = "low") -> dict[str, Any]:
    return {
        "item_id": item["item_id"],
        "family_id": item["family_id"],
        "precedence_rule": item["precedence_rule"],
        "verdict": item["gold"]["verdict"],
        "reasoning_effort": reasoning_effort,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_prompt(item)},
            {
                "role": "assistant",
                "reasoning_content": build_gold_reasoning_trace(item),
                "content": json.dumps(item["gold"], separators=(",", ": ")),
            },
        ],
    }


def generate_split(
    split: str,
    count: int,
    seed: int,
    verdict_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    fams = families_for_split(split)
    rules = _precedence_rules_for_split(split)
    weights = verdict_weights or {
        "NON_COMPLIANT": 0.55,
        "COMPLIANT": 0.15,
        "INSUFFICIENT_EVIDENCE": 0.15,
        "CONFLICTING_RULES": 0.15,
    }
    target_verdicts: list[str] = []
    for v, p in weights.items():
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

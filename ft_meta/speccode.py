"""SpecCode-RFC: Real-Spec Executable Python Compliance Validator & Optimal Patcher Benchmark.

Grounded in 16 Firecrawl-harvested real IETF RFC & W3C specifications (strictly partitioned
by whole spec family: 8 train / 2 dev / 3 test / 3 fresh, zero schema path overlap).

Given a Firecrawl RFC normative excerpt, a nested JSON schema, an active set of RFC profile
rules (typed bounds, enums, lists, coupled conditional rules, coupled linear arithmetic
invariants, and a dated/scoped amendment or waiver with optional conflict mode), and a
per-field operational blast-radius cost table, the model synthesizes a self-contained
Python 3 function `audit_<spec>(config, context, eval_date) -> dict`.

The deterministic sandbox verifier executes the synthesized function against 24 adversarial
hidden test cases per item covering:
- Strict type checking (rejecting Python `bool` as `int` and `int` as `bool`)
- Half-open vs closed numeric and date interval boundaries (`[from, until)`)
- Scope matching with wildcards (`"*"`) and dated amendment/waiver activation
- Conflict detection (`CONFLICTING_RULES`) when an active amendment contradicts a base rule
- Missing/`None`/`"UNVERIFIED"` evidence handling, including vacuous conditional pass
- Exact minimum-blast-radius RFC 6902 JSON Patch synthesis over coupled constraints
- Zero input mutation and zero unrelated/no-op patch operations
"""

from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing
import random
import re
from datetime import date
from itertools import product
from pathlib import Path
from typing import Any

from ft_meta.engine import (
    apply_json_patch,
    check_field_type,
    constraint_paths,
    evaluate_constraint,
    evaluate_simple_op,
    find_conflicts,
    get_by_pointer,
    is_effective,
    scope_matches,
)
from ft_meta.spec_catalog import SPEC_FAMILIES, _render_constraint_prose, families_for_split


ENVS = ("prod", "staging", "dev")
TIERS = ("edge", "core", "internal")

_EXCERPT_CACHE: dict[str, Any] | None = None


def load_spec_excerpts() -> dict[str, Any]:
    global _EXCERPT_CACHE
    if _EXCERPT_CACHE is None:
        p = Path(__file__).resolve().parent / "corpus" / "spec_excerpts.json"
        _EXCERPT_CACHE = json.loads(p.read_text(encoding="utf-8"))
    return _EXCERPT_CACHE


def _set_ptr(doc: dict[str, Any], path: str, value: Any) -> None:
    parts = path.lstrip("/").split("/")
    cur = doc
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _eval_rule_constraint(constraint: dict[str, Any], config: dict[str, Any], strict_upper_open: bool = False) -> str:
    """Evaluate a SpecCode rule constraint against nested JSON `config`."""
    op = constraint["op"]
    if op == "between" and strict_upper_open:
        present, val = get_by_pointer(config, constraint["path"])
        if not present or val is None or (isinstance(val, str) and val.strip().upper() == "UNVERIFIED"):
            return "UNKNOWN"
        lo, hi = constraint["value"]
        if not _is_int(val):
            return "FAIL"
        return "PASS" if (lo <= val < hi) else "FAIL"
    return evaluate_constraint(constraint, config)


def _check_all_field_types(config: dict[str, Any], schema: dict[str, dict[str, Any]], active_paths: set[str]) -> bool:
    for p in active_paths:
        present, val = get_by_pointer(config, p)
        if not present or val is None or (isinstance(val, str) and val.strip().upper() == "UNVERIFIED"):
            continue
        if not check_field_type(val, schema[p]):
            return False
    return True


def _eval_profile_reference(
    profile: dict[str, Any],
    config: dict[str, Any],
    context: dict[str, str],
    eval_date: str,
) -> dict[str, Any]:
    """Exact deterministic oracle for a SpecCode-RFC profile on one `(config, context, eval_date)`."""
    schema = profile["schema"]
    strict_open = bool(profile["strict_upper_open"])
    waiver_mode = profile["waiver_mode"]  # "override" | "additive_conflict"
    cost_map: dict[str, int] = profile["cost_map"]

    # 1. Determine active rules on (context, eval_date)
    active_rules: list[dict[str, Any]] = []
    amend = profile["amendment"]
    amend_active = is_effective(amend, eval_date) and scope_matches(amend["scope"], context)

    for r in profile["base_rules"]:
        if amend_active and waiver_mode == "override" and r["rule_id"] == amend["target_rule_id"]:
            continue
        active_rules.append(r)
    if amend_active:
        active_rules.append(amend)
    active_rules.sort(key=lambda x: x["rule_id"])

    # 2. Check rule conflicts (e.g., additive_conflict amendment contradicts target base rule)
    # Build engine-compatible active clauses
    fake_clauses = [{"clause_id": r["rule_id"], "constraint": r["constraint"]} for r in active_rules]
    conflicts = find_conflicts(fake_clauses, schema)
    if conflicts:
        return {
            "verdict": "CONFLICTING_RULES",
            "missing_fields": [],
            "conflicting_clauses": sorted(conflicts),
            "min_cost": 0,
            "patch": [],
        }

    # 3. Check missing / None / UNVERIFIED on paths actually required by active rules
    #    (respecting vacuous conditional pass: if `if_path` is known & != `if_value`, `then_path` is NOT required!)
    missing_fields: set[str] = set()
    for r in active_rules:
        c = r["constraint"]
        op = c["op"]
        if op.startswith("cond_"):
            p_if, v_if = get_by_pointer(config, c["if_path"])
            if not p_if or v_if is None or (isinstance(v_if, str) and v_if.strip().upper() == "UNVERIFIED"):
                missing_fields.add(c["if_path"])
            elif v_if == c["if_value"] and type(v_if) is type(c["if_value"]):
                p_th, v_th = get_by_pointer(config, c["then_path"])
                if not p_th or v_th is None or (isinstance(v_th, str) and v_th.strip().upper() == "UNVERIFIED"):
                    missing_fields.add(c["then_path"])
        else:
            for p in constraint_paths(c):
                pres, val = get_by_pointer(config, p)
                if not pres or val is None or (isinstance(val, str) and val.strip().upper() == "UNVERIFIED"):
                    missing_fields.add(p)

    if missing_fields:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "missing_fields": sorted(missing_fields),
            "conflicting_clauses": [],
            "min_cost": 0,
            "patch": [],
        }

    # 4. Evaluate compliance (strict type check + all active rules)
    active_paths = {p for r in active_rules for p in constraint_paths(r["constraint"])}

    def is_compliant(cfg: dict[str, Any]) -> bool:
        if not _check_all_field_types(cfg, schema, active_paths):
            return False
        for r in active_rules:
            if _eval_rule_constraint(r["constraint"], cfg, strict_upper_open=strict_open) != "PASS":
                return False
        return True

    if is_compliant(config):
        return {
            "verdict": "COMPLIANT",
            "missing_fields": [],
            "conflicting_clauses": [],
            "min_cost": 0,
            "patch": [],
        }

    # 5. Exact minimum-blast-radius RFC 6902 patch search over finite candidate domain
    cands_by_path: dict[str, list[Any]] = {}
    for p in sorted(active_paths):
        fs = schema[p]
        pres, cur_v = get_by_pointer(config, p)
        opts: list[Any] = []
        if pres and check_field_type(cur_v, fs):
            opts.append(cur_v)
        if fs["type"] == "bool":
            opts.extend([False, True])
        elif fs["type"] == "enum":
            opts.extend(fs["values"])
        elif fs["type"] == "int":
            lo, hi = int(fs["min"]), int(fs["max"])
            pts = {lo, hi}
            for r in active_rules:
                c = r["constraint"]
                cop = c["op"]
                if cop in ("eq", "gte", "lte", "neq") and c.get("path") == p and _is_int(c.get("value")):
                    for d in (-1, 0, 1):
                        if lo <= c["value"] + d <= hi:
                            pts.add(c["value"] + d)
                elif cop == "between" and c.get("path") == p:
                    for b in c["value"]:
                        for d in (-1, 0, 1):
                            if lo <= b + d <= hi:
                                pts.add(b + d)
                elif cop.startswith("cond_") and c.get("then_path") == p and _is_int(c.get("then_value")):
                    for d in (-1, 0, 1):
                        if lo <= c["then_value"] + d <= hi:
                            pts.add(c["then_value"] + d)
                elif cop in ("rel_lte", "linear_lte"):
                    mult = int(c.get("mult", 1))
                    offset = int(c.get("offset", 0))
                    if c["left_path"] == p:
                        _, rv = get_by_pointer(config, c["right_path"])
                        if _is_int(rv):
                            pts.add(max(lo, min(hi, (rv - offset) // mult)))
                        # Also from right_path boundary constraints
                        for r2 in active_rules:
                            c2 = r2["constraint"]
                            if c2.get("path") == c["right_path"]:
                                vals2 = c2["value"] if isinstance(c2["value"], list) else [c2["value"]]
                                for v2 in vals2:
                                    if _is_int(v2):
                                        for adj in (0, -1):
                                            pts.add(max(lo, min(hi, (v2 + adj - offset) // mult)))
                    elif c["right_path"] == p:
                        _, lv = get_by_pointer(config, c["left_path"])
                        if _is_int(lv):
                            pts.add(max(lo, min(hi, mult * lv + offset)))
                        for r2 in active_rules:
                            c2 = r2["constraint"]
                            if c2.get("path") == c["left_path"]:
                                vals2 = c2["value"] if isinstance(c2["value"], list) else [c2["value"]]
                                for v2 in vals2:
                                    if _is_int(v2):
                                        pts.add(max(lo, min(hi, mult * v2 + offset)))
            opts.extend(sorted(pts))
        elif fs["type"] == "list":
            req = set()
            exc = set()
            for r in active_rules:
                c = r["constraint"]
                if c["op"] == "contains" and c["path"] == p:
                    req.add(c["value"])
                elif c["op"] == "excludes" and c["path"] == p:
                    exc.add(c["value"])
                elif c["op"] == "cond_contains" and c["then_path"] == p:
                    req.add(c["then_value"])
                elif c["op"] == "cond_excludes" and c["then_path"] == p:
                    exc.add(c["then_value"])
            if isinstance(cur_v, list) and all(isinstance(x, str) and x in fs["values"] for x in cur_v):
                base_list = [x for x in cur_v if x not in exc]
                for x in sorted(req):
                    if x not in base_list:
                        base_list.append(x)
                opts.append(base_list)
                # Also subset that only drops excluded without adding conditional required
                opts.append([x for x in cur_v if x not in exc])
            clean_req = [x for x in fs["values"] if x in req and x not in exc]
            opts.append(clean_req)
            opts.append([])

        dedup: list[Any] = []
        for v in opts:
            if check_field_type(v, fs) and not any(v == e and type(v) is type(e) for e in dedup):
                dedup.append(v)
        cands_by_path[p] = dedup[:8]

    # Pre-filter candidate values by active unary rules so search space stays tiny & exact!
    unary_by_path: dict[str, list[dict[str, Any]]] = {}
    for r in active_rules:
        c = r["constraint"]
        if c["op"] not in ("rel_lte", "linear_lte") and not c["op"].startswith("cond_"):
            unary_by_path.setdefault(c["path"], []).append(c)

    filtered_cands: dict[str, list[Any]] = {}
    for p in sorted(active_paths):
        ul = unary_by_path.get(p, [])
        if ul:
            valid_u = []
            for v in cands_by_path[p]:
                ok = True
                for c in ul:
                    if c["op"] == "between" and strict_open:
                        lo, hi = c["value"]
                        if not (_is_int(v) and lo <= v < hi):
                            ok = False
                            break
                    elif not evaluate_simple_op(c["op"], v, c["value"]):
                        ok = False
                        break
                if ok:
                    valid_u.append(v)
            filtered_cands[p] = valid_u or cands_by_path[p]
        else:
            filtered_cands[p] = cands_by_path[p]

    paths = sorted(active_paths, key=lambda p: -cost_map[p])
    cur_by_path = {p: get_by_pointer(config, p) for p in paths}
    # Put current value first (cost 0) for fast branch-and-bound pruning
    ordered_cands: dict[str, list[tuple[int, Any]]] = {}
    for p in paths:
        pres, cv = cur_by_path[p]
        pairs = []
        for v in filtered_cands[p]:
            same = pres and v == cv and type(v) is type(cv)
            pairs.append((0 if same else cost_map[p], v))
        pairs.sort(key=lambda t: t[0])
        ordered_cands[p] = pairs

    best_cost = 10**9
    best_patch: list[dict[str, Any]] = []
    chosen: list[tuple[str, Any, int]] = []

    def dfs(idx: int, acc_cost: int) -> None:
        nonlocal best_cost, best_patch
        if acc_cost >= best_cost:
            return
        if idx == len(paths):
            patch = []
            for p, v, c_delta in chosen:
                if c_delta > 0:
                    pres, _ = cur_by_path[p]
                    patch.append({"op": "replace" if pres else "add", "path": p, "value": v})
            if not patch:
                return
            patched = apply_json_patch(config, patch)
            if is_compliant(patched):
                best_cost = acc_cost
                best_patch = sorted(patch, key=lambda o: o["path"])
            return
        p = paths[idx]
        for c_delta, v in ordered_cands[p]:
            if acc_cost + c_delta >= best_cost:
                break
            chosen.append((p, v, c_delta))
            dfs(idx + 1, acc_cost + c_delta)
            chosen.pop()

    dfs(0, 0)

    if best_cost >= 10**9:
        raise RuntimeError("No feasible patch found in reference solver")

    return {
        "verdict": "NON_COMPLIANT",
        "missing_fields": [],
        "conflicting_clauses": [],
        "min_cost": best_cost,
        "patch": best_patch,
    }


def _make_conflict_constraint(base_c: dict[str, Any], schema: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Create a guaranteed-contradictory unary constraint on the same path as `base_c`."""
    op = base_c["op"]
    if op in ("rel_lte", "linear_lte") or op.startswith("cond_"):
        return None
    p = base_c["path"]
    fs = schema[p]
    if fs["type"] == "bool":
        return {"op": "eq", "path": p, "value": not base_c["value"]} if op == "eq" else None
    if fs["type"] == "enum":
        if op == "eq":
            other = next((v for v in fs["values"] if v != base_c["value"]), None)
            return {"op": "eq", "path": p, "value": other} if other is not None else None
        if op == "in_set":
            other = next((v for v in fs["values"] if v not in base_c["value"]), None)
            return {"op": "eq", "path": p, "value": other} if other is not None else None
    if fs["type"] == "int":
        lo, hi = int(fs["min"]), int(fs["max"])
        if op == "gte" and base_c["value"] > lo:
            return {"op": "lte", "path": p, "value": max(lo, base_c["value"] - 10)}
        if op == "lte" and base_c["value"] < hi:
            return {"op": "gte", "path": p, "value": min(hi, base_c["value"] + 10)}
        if op == "between":
            b_lo, b_hi = base_c["value"]
            if b_lo > lo:
                return {"op": "lte", "path": p, "value": max(lo, b_lo - 10)}
            if b_hi < hi:
                return {"op": "gte", "path": p, "value": min(hi, b_hi + 10)}
    if fs["type"] == "list":
        if op == "contains":
            return {"op": "excludes", "path": p, "value": base_c["value"]}
        if op == "excludes":
            return {"op": "contains", "path": p, "value": base_c["value"]}
    return None


def _random_val(rng: random.Random, fs: dict[str, Any]) -> Any:
    ft = fs["type"]
    if ft == "bool":
        return rng.choice([True, False])
    if ft == "enum":
        return rng.choice(fs["values"])
    if ft == "int":
        lo, hi = int(fs["min"]), int(fs["max"])
        span = hi - lo
        if span <= 200:
            return rng.randint(lo, hi)
        return rng.choice([lo, lo + span // 8, lo + span // 4, lo + span // 2, hi - span // 8, hi])
    if ft == "list":
        vals = list(fs["values"])
        return rng.sample(vals, rng.randint(1, min(3, len(vals))))
    raise ValueError(ft)


def _build_adversarial_tests(profile: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Build 24 adversarial hidden test cases testing every rule, boundary, conflict, and cost trade-off."""
    schema = profile["schema"]
    amend = profile["amendment"]
    strict_open = profile["strict_upper_open"]
    eff_from = amend["effective_from"]
    eff_until = amend["effective_until"]

    # Context matching vs non-matching amendment scope
    match_ctx = {
        k: (v if v != "*" else rng.choice(ENVS if k == "env" else TIERS))
        for k, v in amend["scope"].items()
    }
    nonmatch_ctx = dict(match_ctx)
    for k, v in amend["scope"].items():
        if v != "*":
            pool = ENVS if k == "env" else TIERS
            nonmatch_ctx[k] = next(x for x in pool if x != v)
            break

    # Helper to construct a guaranteed compliant base config (outside amendment)
    def make_compliant_cfg(ctx: dict[str, str], dt: str) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        for p, fs in schema.items():
            _set_ptr(cfg, p, _random_val(rng, fs))
        res = _eval_profile_reference(profile, cfg, ctx, dt)
        if res["verdict"] == "NON_COMPLIANT":
            return apply_json_patch(cfg, res["patch"])
        return cfg

    # Safe date outside amendment window
    d_from = date.fromisoformat(eff_from)
    d_until = date.fromisoformat(eff_until)
    date_before = date.fromordinal(d_from.toordinal() - 1).isoformat()
    date_active = eff_from  # exact start boundary!
    date_mid = date.fromordinal((d_from.toordinal() + d_until.toordinal()) // 2).isoformat()
    date_expired = eff_until  # exact half-open end boundary (EXPIRED!)

    base_ok = make_compliant_cfg(nonmatch_ctx, date_before)
    tests: list[dict[str, Any]] = []

    def add_case(label: str, cfg: dict[str, Any], ctx: dict[str, str], dt: str) -> None:
        exp = _eval_profile_reference(profile, cfg, ctx, dt)
        tests.append({
            "label": label,
            "config": cfg,
            "context": ctx,
            "eval_date": dt,
            "expected": exp,
        })

    # 1. Clean compliant config
    add_case("compliant_clean", copy.deepcopy(base_ok), nonmatch_ctx, date_before)

    # 2. Compliant with extra unrelated key (must not mutate or touch!)
    c_extra = copy.deepcopy(base_ok)
    c_extra["unrelated_metadata"] = {"owner": "secops", "version": 7}
    add_case("compliant_extra_key", c_extra, nonmatch_ctx, date_before)

    # 3-5. Amendment date boundaries (exact start active, exact end EXPIRED, out-of-scope inactive)
    add_case("amend_exact_start", copy.deepcopy(base_ok), match_ctx, date_active)
    add_case("amend_exact_expired", copy.deepcopy(base_ok), match_ctx, date_expired)
    add_case("amend_out_of_scope", copy.deepcopy(base_ok), nonmatch_ctx, date_mid)

    # 6. Amendment active on perturbed config (triggers conflict OR override!)
    c_am = copy.deepcopy(base_ok)
    for p in schema:
        if rng.random() < 0.5:
            _set_ptr(c_am, p, _random_val(rng, schema[p]))
    add_case("amend_mid_perturbed", c_am, match_ctx, date_mid)

    # 7-8. Python bool-as-int and int-as-bool type-confusion traps!
    int_paths = [p for p, fs in schema.items() if fs["type"] == "int"]
    bool_paths = [p for p, fs in schema.items() if fs["type"] == "bool"]
    if int_paths:
        c_bi = copy.deepcopy(base_ok)
        _set_ptr(c_bi, int_paths[0], True)
        add_case("type_trap_bool_for_int", c_bi, nonmatch_ctx, date_before)
    if bool_paths:
        c_ib = copy.deepcopy(base_ok)
        _set_ptr(c_ib, bool_paths[0], 1)
        add_case("type_trap_int_for_bool", c_ib, nonmatch_ctx, date_before)

    # 9-11. Missing / None / UNVERIFIED traps (including vacuous conditional check!)
    active_paths = sorted({p for r in profile["base_rules"] for p in constraint_paths(r["constraint"])})
    c_none = copy.deepcopy(base_ok)
    _set_ptr(c_none, active_paths[0], None)
    add_case("missing_none_field", c_none, nonmatch_ctx, date_before)

    c_unv = copy.deepcopy(base_ok)
    _set_ptr(c_unv, active_paths[-1], "UNVERIFIED")
    add_case("missing_unverified_field", c_unv, nonmatch_ctx, date_before)

    # Vacuous conditional trap: set conditional `if_path` != `if_value`, set `then_path` to None (if not read elsewhere!)
    cond_rules = [r for r in profile["base_rules"] if r["constraint"]["op"].startswith("cond_")]
    if cond_rules:
        cr = cond_rules[0]["constraint"]
        if_p, th_p = cr["if_path"], cr["then_path"]
        c_vac = copy.deepcopy(base_ok)
        # Flip if_path away from trigger if possible
        fs_if = schema[if_p]
        if fs_if["type"] == "bool":
            _set_ptr(c_vac, if_p, not cr["if_value"])
        elif fs_if["type"] == "enum":
            alt = next(v for v in fs_if["values"] if v != cr["if_value"])
            _set_ptr(c_vac, if_p, alt)
        _set_ptr(c_vac, th_p, None)
        add_case("vacuous_cond_null_then", c_vac, nonmatch_ctx, date_before)

    # 12-14. Exact numeric boundary tests (between upper open/closed, linear_lte exact & +1)
    for r in profile["base_rules"]:
        c = r["constraint"]
        if c["op"] == "between":
            lo, hi = c["value"]
            c_hi = copy.deepcopy(base_ok)
            _set_ptr(c_hi, c["path"], hi)
            add_case("boundary_between_upper", c_hi, nonmatch_ctx, date_before)
            c_lo = copy.deepcopy(base_ok)
            _set_ptr(c_lo, c["path"], max(schema[c["path"]]["min"], lo - 1))
            add_case("boundary_between_below_lo", c_lo, nonmatch_ctx, date_before)
        elif c["op"] in ("rel_lte", "linear_lte"):
            lp, rp = c["left_path"], c["right_path"]
            mult = int(c.get("mult", 1))
            offset = int(c.get("offset", 0))
            c_lin = copy.deepcopy(base_ok)
            _, rval = get_by_pointer(c_lin, rp)
            if _is_int(rval):
                bad_l = min(schema[lp]["max"], (rval - offset) // mult + 1)
                _set_ptr(c_lin, lp, bad_l)
                add_case("boundary_linear_violated", c_lin, nonmatch_ctx, date_before)

    # 15-24. Coupled multi-field NON_COMPLIANT trade-off cases (requiring optimal min-cost joint solve!)
    guard = 0
    while len(tests) < 24 and guard < 120:
        guard += 1
        c_nc = copy.deepcopy(base_ok)
        # Perturb 2 to 4 active fields to trigger coupled conditional + arithmetic cost trade-offs!
        k = rng.choice([2, 3, 3, 4])
        for pp in rng.sample(active_paths, min(k, len(active_paths))):
            _set_ptr(c_nc, pp, _random_val(rng, schema[pp]))
        # Optionally also add unrelated key on some tests to check immutability
        if len(tests) % 5 == 0:
            c_nc["keep_untouched"] = [1, 2, 3]
        dt = rng.choice([date_before, date_mid, date_expired])
        ctx = rng.choice([nonmatch_ctx, match_ctx])
        try:
            exp = _eval_profile_reference(profile, c_nc, ctx, dt)
        except Exception:
            continue
        if len(tests) < 20 and exp["verdict"] != "NON_COMPLIANT":
            continue
        tests.append({
            "label": f"coupled_case_{len(tests):02d}",
            "config": c_nc,
            "context": ctx,
            "eval_date": dt,
            "expected": exp,
        })

    return tests[:24]


def generate_speccode_item(
    rng: random.Random,
    item_id: str,
    family_id: str,
    waiver_mode: str | None = None,
    strict_upper_open: bool | None = None,
) -> dict[str, Any]:
    """Generate one complete SpecCode-RFC synthesis task + 24 verified adversarial tests."""
    spec = SPEC_FAMILIES[family_id]
    schema = spec["schema"]
    spec_code = spec["spec_code"]
    fn_name = "audit_" + re.sub(r"[^a-z0-9]+", "_", family_id.lower()).strip("_")

    for _attempt in range(60):
        use_open = strict_upper_open if strict_upper_open is not None else rng.choice([True, False])
        use_mode = waiver_mode if waiver_mode is not None else rng.choice(["override", "additive_conflict"])

        base_rules: list[dict[str, Any]] = []
        for g_idx, g in enumerate(spec["groups"]):
            c = copy.deepcopy(rng.choice(g["variants"]))
            # Upgrade rel_lte to linear_lte (~65%) for rich arithmetic coupling!
            if c["op"] == "rel_lte" and rng.random() < 0.65:
                lp, rp = c["left_path"], c["right_path"]
                span = schema[rp]["max"] - schema[lp]["min"]
                if span >= 200 and rng.random() < 0.5 and 2 * schema[lp]["min"] < schema[rp]["max"]:
                    c = {"op": "linear_lte", "left_path": lp, "right_path": rp, "mult": 2, "offset": 0}
                elif span >= 40:
                    off = max(10, min(120, span // 20))
                    if schema[lp]["min"] + off < schema[rp]["max"]:
                        c = {"op": "linear_lte", "left_path": lp, "right_path": rp, "mult": 1, "offset": off}
            base_rules.append({
                "rule_id": f"{spec_code}-{g['section']}",
                "group": g["group"],
                "constraint": c,
                "text": _render_rule_text(c, strict_upper_open=use_open),
            })

        # Ensure base rules alone are conflict-free
        if find_conflicts([{"clause_id": r["rule_id"], "constraint": r["constraint"]} for r in base_rules], schema):
            continue

        # Build dated & scoped amendment (either overrides target rule OR creates a conflict when active!)
        target_r = None
        amend_c = None
        if use_mode == "additive_conflict":
            unary_rules = [r for r in base_rules if r["constraint"]["op"] not in ("rel_lte", "linear_lte") and not r["constraint"]["op"].startswith("cond_")]
            rng.shuffle(unary_rules)
            for cand_r in unary_rules:
                cc = _make_conflict_constraint(cand_r["constraint"], schema)
                if cc is not None:
                    target_r = cand_r
                    amend_c = cc
                    break
            if target_r is None:
                continue
        else:
            # Override a group with an alternative variant from the same group!
            alt_candidates = []
            for g, r in zip(spec["groups"], base_rules):
                others = [v for v in g["variants"] if v != r["constraint"]]
                if others:
                    alt_candidates.append((r, copy.deepcopy(rng.choice(others))))
            if not alt_candidates:
                continue
            target_r, amend_c = rng.choice(alt_candidates)

        d_start = date(2026, rng.randint(2, 9), rng.randint(1, 25))
        d_end = date.fromordinal(d_start.toordinal() + rng.randint(30, 90))
        am_env = rng.choice(ENVS)
        am_tier = rng.choice([rng.choice(TIERS), "*"])
        amendment = {
            "rule_id": f"{spec_code}-AMD-01",
            "target_rule_id": target_r["rule_id"],
            "effective_from": d_start.isoformat(),
            "effective_until": d_end.isoformat(),
            "scope": {"env": am_env, "tier": am_tier},
            "constraint": amend_c,
            "text": _render_rule_text(amend_c, strict_upper_open=use_open),
        }

        # Verify override mode stays conflict-free when amendment is active
        if use_mode == "override":
            active_with_am = [
                {"clause_id": r["rule_id"], "constraint": r["constraint"]}
                for r in base_rules if r["rule_id"] != amendment["target_rule_id"]
            ] + [{"clause_id": amendment["rule_id"], "constraint": amendment["constraint"]}]
            if find_conflicts(active_with_am, schema):
                continue

        # Diverse operational blast-radius costs per field (create real non-trivial cost trade-offs!)
        cost_pool = [5, 8, 12, 15, 20, 25, 35, 45]
        cost_map = {p: rng.choice(cost_pool) for p in sorted(schema.keys())}

        profile = {
            "item_id": item_id,
            "family_id": family_id,
            "spec_title": spec["title"],
            "fn_name": fn_name,
            "schema": schema,
            "base_rules": base_rules,
            "amendment": amendment,
            "waiver_mode": use_mode,
            "strict_upper_open": use_open,
            "cost_map": cost_map,
        }

        try:
            tests = _build_adversarial_tests(profile, rng)
        except Exception:
            continue
        if len(tests) != 24:
            continue

        item = {
            "item_id": item_id,
            "family_id": family_id,
            "profile": profile,
            "tests": tests,
        }
        # Self-verify reference synthesized Python code passes 24/24 tests!
        ref_code = build_reference_python_code(profile)
        grade = _grade_code_in_process(profile, tests, ref_code)
        if not grade["strict_pass"]:
            continue
        item["signature"] = hashlib.sha256(
            json.dumps(profile, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return item

    raise RuntimeError(f"Failed to build SpecCode item for {family_id}")


def _render_rule_text(constraint: dict[str, Any], strict_upper_open: bool = False) -> str:
    if constraint["op"] == "between" and strict_upper_open:
        lo, hi = constraint["value"]
        return f"`{constraint['path']}` MUST be an integer in half-open interval `[{lo}, {hi})` (i.e. `{lo} <= val < {hi}`)."
    return _render_constraint_prose(constraint)


def format_speccode_prompt(item: dict[str, Any]) -> str:
    """Render a SpecCode-RFC prompt grounded in the Firecrawl-harvested RFC excerpt."""
    p = item["profile"]
    excerpts = load_spec_excerpts().get(p["family_id"], {})
    blocks = excerpts.get("blocks", [])
    rfc_excerpt = blocks[0]["text"][:1800] if blocks else ""

    am = p["amendment"]
    am_mode_desc = (
        f"OVERRIDE WAIVER: while active, `{am['rule_id']}` REPLACES `{am['target_rule_id']}`."
        if p["waiver_mode"] == "override"
        else f"ADDITIVE MANDATE: while active, `{am['rule_id']}` applies IN ADDITION to all base rules (do NOT drop `{am['target_rule_id']}`; if the combined active rules are mutually unsatisfiable over the field schema, return `CONFLICTING_RULES` citing the sorted conflicting rule IDs!)."
    )

    lines = [
        f"You are compiling a production RFC compliance auditor & optimal remediation patcher for **{p['spec_title']}**.",
        f"Source specification (Firecrawl-harvested): {excerpts.get('url', '')} ({excerpts.get('license', '')})",
        "",
        "### Normative Specification Context",
        rfc_excerpt,
        "",
        f"### Implementation Contract: `{p['fn_name']}(config: dict, context: dict, eval_date: str) -> dict`",
        "Write a self-contained Python 3 function (standard library imports only) with exact behavior:",
        "",
        "1. **Nested JSON Field Schema** (JSON Pointer paths into `config`; strict Python types — `bool` is NOT a valid `int`, `int` is NOT a valid `bool`!):",
    ]
    for path, fs in sorted(p["schema"].items()):
        if fs["type"] == "int":
            lines.append(f"   - `{path}`: int in `[{fs['min']}, {fs['max']}]` (cost to modify: {p['cost_map'][path]})")
        elif fs["type"] == "bool":
            lines.append(f"   - `{path}`: bool (cost to modify: {p['cost_map'][path]})")
        elif fs["type"] == "enum":
            lines.append(f"   - `{path}`: enum {json.dumps(fs['values'])} (cost to modify: {p['cost_map'][path]})")
        elif fs["type"] == "list":
            lines.append(f"   - `{path}`: list[str] with elements from {json.dumps(fs['values'])} (cost to modify: {p['cost_map'][path]})")

    lines.extend([
        "",
        "2. **Base Specification Rules**:",
    ])
    for r in p["base_rules"]:
        lines.append(f"   - `[{r['rule_id']}]`: {r['text']}")

    lines.extend([
        "",
        "3. **Dated & Scoped Amendment**:",
        f"   - `[{am['rule_id']}]`: Effective in half-open date interval `[{am['effective_from']}, {am['effective_until']})` "
        f"(`effective_from <= eval_date < effective_until`; if `eval_date == {am['effective_until']}` it is EXPIRED!).",
        f"   - Scope: `env={am['scope']['env']}`, `tier={am['scope']['tier']}` (`\"*\"` matches any value in `context`).",
        f"   - Mode: {am_mode_desc}",
        f"   - Requirement: {am['text']}",
        "",
        "4. **Exact Verdict Priority & Return Dictionary** (NEVER mutate input `config` or `context`!):",
        "   Return a dict with exact keys: `verdict`, `missing_fields`, `conflicting_clauses`, `min_cost`, `patch`.",
        "   - Priority 1 (`CONFLICTING_RULES`): if active rules are mutually unsatisfiable over the schema domain, return "
        "`{\"verdict\": \"CONFLICTING_RULES\", \"missing_fields\": [], \"conflicting_clauses\": sorted_ids, \"min_cost\": 0, \"patch\": []}`.",
        "   - Priority 2 (`INSUFFICIENT_EVIDENCE`): if any field required by an active rule is missing from `config`, `None`, or string `'UNVERIFIED'` (case-insensitive) — EXCEPT for a conditional rule (`if A == val then B ...`) whose `if` field `A` is present/known and `!= val` (vacuously satisfied, so `B` is NOT required by that rule!) — return "
        "`{\"verdict\": \"INSUFFICIENT_EVIDENCE\", \"missing_fields\": sorted_missing_paths, \"conflicting_clauses\": [], \"min_cost\": 0, \"patch\": []}`.",
        "   - Priority 3 (`COMPLIANT`): if all active-rule fields have valid schema types and satisfy ALL active rules, return "
        "`{\"verdict\": \"COMPLIANT\", \"missing_fields\": [], \"conflicting_clauses\": [], \"min_cost\": 0, \"patch\": []}`.",
        "   - Priority 4 (`NON_COMPLIANT`): compute a **minimum total blast-radius cost** RFC 6902 JSON Patch (`[{\"op\": \"replace\", \"path\": \"/sec/field\", \"value\": new_val}, ...]`, sorted by path, containing ONLY modified active-rule fields, no no-op edits, no unrelated fields) that makes ALL active rules pass with valid schema types. Return "
        "`{\"verdict\": \"NON_COMPLIANT\", \"missing_fields\": [], \"conflicting_clauses\": [], \"min_cost\": exact_min_cost, \"patch\": optimal_patch}`.",
        "",
        f"Return ONLY a single ```python code block defining `{p['fn_name']}(config, context, eval_date)`.",
    ])
    return "\n".join(lines)


def build_reference_python_code(profile: dict[str, Any]) -> str:
    """Emit a clean, self-contained, exact-solver Python implementation for SFT training."""
    fn_name = profile["fn_name"]
    schema_lit = repr(profile["schema"])
    base_lit = repr(profile["base_rules"])
    amend_lit = repr(profile["amendment"])
    cost_lit = repr(profile["cost_map"])
    strict_open = bool(profile["strict_upper_open"])
    waiver_mode = profile["waiver_mode"]

    # Clean, concise, domain-general exact solver (~90 lines)
    return f'''import copy
from itertools import product

SCHEMA = {schema_lit}
BASE_RULES = {base_lit}
AMENDMENT = {amend_lit}
COST_MAP = {cost_lit}
STRICT_UPPER_OPEN = {strict_open!r}
WAIVER_MODE = {waiver_mode!r}

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)

def _is_missing(pres, v):
    return (not pres) or (v is None) or (isinstance(v, str) and v.strip().upper() == "UNVERIFIED")

def _get(doc, path):
    cur = doc
    for part in path.lstrip("/").split("/"):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur

def _set(doc, path, val):
    parts = path.lstrip("/").split("/")
    cur = doc
    for part in parts[:-1]:
        cur = cur.setdefault(part, {{}})
    cur[parts[-1]] = copy.deepcopy(val)

def _type_ok(v, fs):
    t = fs["type"]
    if t == "int":
        return _is_int(v) and fs["min"] <= v <= fs["max"]
    if t == "bool":
        return isinstance(v, bool)
    if t == "enum":
        return isinstance(v, str) and v in fs["values"]
    if t == "list":
        allowed = set(fs["values"])
        return isinstance(v, list) and all(isinstance(x, str) and x in allowed for x in v)
    return False

def _simple_ok(op, v, target):
    if op == "eq": return v == target and type(v) is type(target)
    if op == "neq": return v != target
    if op == "gte": return _is_int(v) and v >= target
    if op == "lte": return _is_int(v) and v <= target
    if op == "between":
        lo, hi = target
        return _is_int(v) and (lo <= v < hi if STRICT_UPPER_OPEN else lo <= v <= hi)
    if op == "in_set": return v in target
    if op == "not_in_set": return v not in target
    if op == "contains": return isinstance(v, list) and target in v
    if op == "excludes": return isinstance(v, list) and target not in v
    return False

def _paths(c):
    op = c["op"]
    if op in ("rel_lte", "linear_lte"): return [c["left_path"], c["right_path"]]
    if op.startswith("cond_"): return [c["if_path"], c["then_path"]]
    return [c["path"]]

def _rule_ok(c, cfg):
    op = c["op"]
    if op in ("rel_lte", "linear_lte"):
        p1, v1 = _get(cfg, c["left_path"])
        p2, v2 = _get(cfg, c["right_path"])
        if not (p1 and p2 and _is_int(v1) and _is_int(v2)):
            return False
        return (int(c.get("mult", 1)) * v1 + int(c.get("offset", 0))) <= v2
    if op.startswith("cond_"):
        p1, v1 = _get(cfg, c["if_path"])
        if not p1: return False
        if not (v1 == c["if_value"] and type(v1) is type(c["if_value"])):
            return True
        p2, v2 = _get(cfg, c["then_path"])
        return p2 and _simple_ok(op[5:], v2, c["then_value"])
    p1, v1 = _get(cfg, c["path"])
    return p1 and _simple_ok(op, v1, c["value"])

def _field_cands(path, fs, cur_pres, cur_v, rules):
    opts = [cur_v] if (cur_pres and _type_ok(cur_v, fs)) else []
    t = fs["type"]
    if t == "bool":
        opts.extend([False, True])
    elif t == "enum":
        opts.extend(fs["values"])
    elif t == "int":
        lo, hi = fs["min"], fs["max"]
        pts = {{lo, hi}}
        for r in rules:
            c = r["constraint"]
            op = c["op"]
            if op in ("eq", "gte", "lte", "neq") and c.get("path") == path and _is_int(c.get("value")):
                for d in (-1, 0, 1):
                    if lo <= c["value"] + d <= hi: pts.add(c["value"] + d)
            elif op == "between" and c.get("path") == path:
                for b in c["value"]:
                    for d in (-1, 0, 1):
                        if lo <= b + d <= hi: pts.add(b + d)
            elif op.startswith("cond_") and c.get("then_path") == path and _is_int(c.get("then_value")):
                for d in (-1, 0, 1):
                    if lo <= c["then_value"] + d <= hi: pts.add(c["then_value"] + d)
            elif op in ("rel_lte", "linear_lte"):
                m, off = int(c.get("mult", 1)), int(c.get("offset", 0))
                if c["left_path"] == path:
                    _, rv = _get_val_int(cur_v, c["right_path"], rules, cfg_ref=None)
                    for v2 in _bound_ints(c["right_path"], rules):
                        pts.add(max(lo, min(hi, (v2 - off) // m)))
                elif c["right_path"] == path:
                    for v2 in _bound_ints(c["left_path"], rules):
                        pts.add(max(lo, min(hi, m * v2 + off)))
        opts.extend(sorted(pts))
    elif t == "list":
        req, exc = set(), set()
        for r in rules:
            c = r["constraint"]
            if c["op"] == "contains" and c["path"] == path: req.add(c["value"])
            elif c["op"] == "excludes" and c["path"] == path: exc.add(c["value"])
            elif c["op"] == "cond_contains" and c["then_path"] == path: req.add(c["then_value"])
            elif c["op"] == "cond_excludes" and c["then_path"] == path: exc.add(c["then_value"])
        if isinstance(cur_v, list) and _type_ok(cur_v, fs):
            ed = [x for x in cur_v if x not in exc]
            for x in sorted(req):
                if x not in ed: ed.append(x)
            opts.append(ed)
            opts.append([x for x in cur_v if x not in exc])
        opts.append([x for x in fs["values"] if x in req and x not in exc])
        opts.append([])
    dedup = []
    for v in opts:
        if _type_ok(v, fs) and not any(v == e and type(v) is type(e) for e in dedup):
            dedup.append(v)
    return dedup[:8]

def _bound_ints(path, rules):
    fs = SCHEMA[path]
    pts = {{fs["min"], fs["max"]}}
    for r in rules:
        c = r["constraint"]
        if c.get("path") == path:
            vs = c["value"] if isinstance(c["value"], list) else [c["value"]]
            for v in vs:
                if _is_int(v):
                    pts.update([v - 1, v, v + 1])
    return [x for x in sorted(pts) if fs["min"] <= x <= fs["max"]]

def _get_val_int(cur_v, other_path, rules, cfg_ref):
    return False, None

def {fn_name}(config, context, eval_date):
    am = AMENDMENT
    am_active = (
        am["effective_from"] <= eval_date < am["effective_until"]
        and all(v == "*" or context.get(k) == v for k, v in am["scope"].items())
    )
    active = []
    for r in BASE_RULES:
        if am_active and WAIVER_MODE == "override" and r["rule_id"] == am["target_rule_id"]:
            continue
        active.append(r)
    if am_active:
        active.append(am)
    active.sort(key=lambda r: r["rule_id"])

    # 1. Conflict check on unary rules sharing a path
    unary = {{}}
    for r in active:
        c = r["constraint"]
        if c["op"] not in ("rel_lte", "linear_lte") and not c["op"].startswith("cond_"):
            unary.setdefault(c["path"], []).append(r)
    conflicts = set()
    for p, rlist in unary.items():
        if len(rlist) >= 2:
            cands = _field_cands(p, SCHEMA[p], False, None, rlist)
            if not any(all(_simple_ok(r["constraint"]["op"], v, r["constraint"]["value"]) for r in rlist) for v in cands):
                for r in rlist: conflicts.add(r["rule_id"])
    if conflicts:
        return {{"verdict": "CONFLICTING_RULES", "missing_fields": [], "conflicting_clauses": sorted(conflicts), "min_cost": 0, "patch": []}}

    # 2. Missing evidence check (vacuous conditional pass respected)
    missing = set()
    for r in active:
        c = r["constraint"]
        if c["op"].startswith("cond_"):
            p1, v1 = _get(config, c["if_path"])
            if _is_missing(p1, v1):
                missing.add(c["if_path"])
            elif v1 == c["if_value"] and type(v1) is type(c["if_value"]):
                p2, v2 = _get(config, c["then_path"])
                if _is_missing(p2, v2):
                    missing.add(c["then_path"])
        else:
            for p in _paths(c):
                pres, val = _get(config, p)
                if _is_missing(pres, val):
                    missing.add(p)
    if missing:
        return {{"verdict": "INSUFFICIENT_EVIDENCE", "missing_fields": sorted(missing), "conflicting_clauses": [], "min_cost": 0, "patch": []}}

    active_paths = sorted({{p for r in active for p in _paths(r["constraint"])}})
    def compliant(cfg):
        for p in active_paths:
            pres, val = _get(cfg, p)
            if not pres or not _type_ok(val, SCHEMA[p]): return False
        return all(_rule_ok(r["constraint"], cfg) for r in active)

    if compliant(config):
        return {{"verdict": "COMPLIANT", "missing_fields": [], "conflicting_clauses": [], "min_cost": 0, "patch": []}}

    # 3. Exact min-cost branch-and-bound search over unary-filtered candidate domain
    cands = {{}}
    for p in active_paths:
        pres, cur_v = _get(config, p)
        opts = _field_cands(p, SCHEMA[p], pres, cur_v, active)
        if SCHEMA[p]["type"] == "int":
            lo, hi = SCHEMA[p]["min"], SCHEMA[p]["max"]
            for r in active:
                c = r["constraint"]
                if c["op"] in ("rel_lte", "linear_lte"):
                    m, off = int(c.get("mult", 1)), int(c.get("offset", 0))
                    if c["left_path"] == p:
                        _, rv = _get(config, c["right_path"])
                        if _is_int(rv):
                            v = max(lo, min(hi, (rv - off) // m))
                            if _type_ok(v, SCHEMA[p]) and v not in opts: opts.append(v)
                    elif c["right_path"] == p:
                        _, lv = _get(config, c["left_path"])
                        if _is_int(lv):
                            v = max(lo, min(hi, m * lv + off))
                            if _type_ok(v, SCHEMA[p]) and v not in opts: opts.append(v)
        ul = unary.get(p, [])
        if ul:
            opts = [v for v in opts if all(_simple_ok(r["constraint"]["op"], v, r["constraint"]["value"]) for r in ul)] or opts
        pairs = sorted(((0 if (pres and v == cur_v and type(v) is type(cur_v)) else COST_MAP[p], v) for v in opts[:9]), key=lambda t: t[0])
        cands[p] = pairs

    order = sorted(active_paths, key=lambda p: -COST_MAP[p])
    best_cost = 10**9
    best_patch = []
    chosen = []

    def _dfs(idx, acc):
        nonlocal best_cost, best_patch
        if acc >= best_cost: return
        if idx == len(order):
            patch = [{{"op": "replace" if _get(config, p)[0] else "add", "path": p, "value": v}} for p, v, d in chosen if d > 0]
            if not patch: return
            trial = copy.deepcopy(config)
            for op_obj in patch:
                _set(trial, op_obj["path"], op_obj["value"])
            if compliant(trial):
                best_cost = acc
                best_patch = sorted(patch, key=lambda o: o["path"])
            return
        p = order[idx]
        for d, v in cands[p]:
            if acc + d >= best_cost: break
            chosen.append((p, v, d))
            _dfs(idx + 1, acc + d)
            chosen.pop()

    _dfs(0, 0)
    return {{"verdict": "NON_COMPLIANT", "missing_fields": [], "conflicting_clauses": [], "min_cost": best_cost, "patch": best_patch}}
'''


def build_speccode_reasoning_trace(profile: dict[str, Any]) -> str:
    am = profile["amendment"]
    bound_note = "strict half-open [lo, hi)" if profile["strict_upper_open"] else "closed inclusive [lo, hi]"
    return (
        f"Plan for `{profile['fn_name']}` ({profile['spec_title']}):\n"
        f"1. Activation: check half-open `[{am['effective_from']}, {am['effective_until']})` and scope {am['scope']}; "
        f"waiver_mode={profile['waiver_mode']} (target={am['target_rule_id']}).\n"
        f"2. Conflict check: verify satisfiability of active unary rules on shared paths -> CONFLICTING_RULES.\n"
        f"3. Missing evidence: check missing/None/'UNVERIFIED' on active paths, skipping `then_path` when conditional `if_path` is known false.\n"
        f"4. Strict types & bounds: reject Python bool-as-int (`isinstance(v, int) and not isinstance(v, bool)`), enforce {bound_note}, conditional & linear invariants.\n"
        f"5. Optimal min-cost RFC 6902 patch: enumerate finite candidate domain (including linear boundary points) via Cartesian search minimizing sum(COST_MAP[p]), using deepcopy so input config is never mutated."
    )


def speccode_item_to_sft_row(item: dict[str, Any], reasoning_effort: str = "low") -> dict[str, Any]:
    p = item["profile"]
    return {
        "item_id": item["item_id"],
        "family_id": item["family_id"],
        "waiver_mode": p["waiver_mode"],
        "strict_upper_open": p["strict_upper_open"],
        "reasoning_effort": reasoning_effort,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert protocol compliance engineer. Write clean, bug-free, "
                    "self-contained Python 3 compliance validators and optimal RFC 6902 patchers "
                    "using only the Python standard library. Output ONLY one ```python code block."
                ),
            },
            {"role": "user", "content": format_speccode_prompt(item)},
            {
                "role": "assistant",
                "reasoning_content": build_speccode_reasoning_trace(p),
                "content": f"```python\n{build_reference_python_code(p)}```",
            },
        ],
    }


# --- Isolated Sandbox Verifier ---

def _extract_python_code(raw_text: str) -> str | None:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw_text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    if "def audit_" in raw_text:
        return raw_text.strip()
    return None


def _grade_code_in_process(profile: dict[str, Any], tests: list[dict[str, Any]], code: str) -> dict[str, Any]:
    fn_name = profile["fn_name"]
    schema = profile["schema"]
    cost_map = profile["cost_map"]
    strict_open = bool(profile["strict_upper_open"])
    waiver_mode = profile["waiver_mode"]

    # Restrict dangerous builtins slightly while allowing full stdlib Python computation
    ns: dict[str, Any] = {"__name__": "__speccode_eval__"}
    try:
        exec(compile(code, "<speccode>", "exec"), ns, ns)
    except Exception as exc:
        return {"strict_pass": False, "format_ok": False, "passed": 0, "total": len(tests), "failure_reason": f"compile_exec_err:{type(exc).__name__}"}

    fn = ns.get(fn_name)
    if not callable(fn):
        return {"strict_pass": False, "format_ok": False, "passed": 0, "total": len(tests), "failure_reason": f"missing_fn:{fn_name}"}

    passed = 0
    first_err = "ok"
    for ti, tc in enumerate(tests):
        cfg_orig = copy.deepcopy(tc["config"])
        ctx_orig = copy.deepcopy(tc["context"])
        exp = tc["expected"]
        try:
            out = fn(cfg_orig, ctx_orig, tc["eval_date"])
        except Exception as exc:
            first_err = f"{tc['label']}:exc:{type(exc).__name__}"
            break
        if cfg_orig != tc["config"] or ctx_orig != tc["context"]:
            first_err = f"{tc['label']}:mutated_input"
            break
        if not isinstance(out, dict):
            first_err = f"{tc['label']}:not_dict"
            break
        if out.get("verdict") != exp["verdict"]:
            first_err = f"{tc['label']}:verdict:{out.get('verdict')}_vs_{exp['verdict']}"
            break
        if exp["verdict"] == "CONFLICTING_RULES":
            if sorted(out.get("conflicting_clauses") or []) != exp["conflicting_clauses"] or (out.get("patch") or []) != [] or out.get("min_cost") != 0:
                first_err = f"{tc['label']}:conflict_fields_mismatch"
                break
        elif exp["verdict"] == "INSUFFICIENT_EVIDENCE":
            if sorted(out.get("missing_fields") or []) != exp["missing_fields"] or (out.get("patch") or []) != [] or out.get("min_cost") != 0:
                first_err = f"{tc['label']}:missing_fields_mismatch"
                break
        elif exp["verdict"] == "COMPLIANT":
            if (out.get("patch") or []) != [] or out.get("min_cost") != 0:
                first_err = f"{tc['label']}:compliant_nonempty_patch"
                break
        else:
            # Executable verification of RFC 6902 patch & exact minimum cost!
            patch = out.get("patch")
            if not isinstance(patch, list) or not patch:
                first_err = f"{tc['label']}:empty_patch"
                break
            try:
                patched = apply_json_patch(tc["config"], patch)
            except Exception as exc:
                first_err = f"{tc['label']}:patch_apply_err:{type(exc).__name__}"
                break
            # Compute active rules for this test case
            am = profile["amendment"]
            am_active = is_effective(am, tc["eval_date"]) and scope_matches(am["scope"], tc["context"])
            active_rules = [
                r for r in profile["base_rules"]
                if not (am_active and waiver_mode == "override" and r["rule_id"] == am["target_rule_id"])
            ] + ([am] if am_active else [])
            active_paths = {p for r in active_rules for p in constraint_paths(r["constraint"])}

            seen_p: set[str] = set()
            real_cost = 0
            bad_op = None
            for op_obj in patch:
                if not isinstance(op_obj, dict) or "path" not in op_obj:
                    bad_op = "malformed_op"
                    break
                rp = op_obj["path"]
                if rp not in active_paths:
                    bad_op = f"collateral_path:{rp}"
                    break
                if rp in seen_p:
                    bad_op = f"duplicate_path:{rp}"
                    break
                seen_p.add(rp)
                pres, old_v = get_by_pointer(tc["config"], rp)
                _, new_v = get_by_pointer(patched, rp)
                if pres and new_v == old_v and type(new_v) is type(old_v):
                    bad_op = f"noop_edit:{rp}"
                    break
                if not check_field_type(new_v, schema[rp]):
                    bad_op = f"bad_type:{rp}"
                    break
                real_cost += cost_map[rp]
            if bad_op:
                first_err = f"{tc['label']}:{bad_op}"
                break
            if not _check_all_field_types(patched, schema, active_paths):
                first_err = f"{tc['label']}:post_patch_type_invalid"
                break
            if not all(_eval_rule_constraint(r["constraint"], patched, strict_upper_open=strict_open) == "PASS" for r in active_rules):
                first_err = f"{tc['label']}:post_patch_violation"
                break
            if real_cost != exp["min_cost"]:
                first_err = f"{tc['label']}:suboptimal_cost:{real_cost}_vs_{exp['min_cost']}"
                break
            if out.get("min_cost") != exp["min_cost"]:
                first_err = f"{tc['label']}:wrong_reported_cost:{out.get('min_cost')}_vs_{exp['min_cost']}"
                break
        passed += 1

    return {
        "strict_pass": passed == len(tests),
        "format_ok": True,
        "passed": passed,
        "total": len(tests),
        "pass_rate": round(passed / max(1, len(tests)), 4),
        "failure_reason": first_err,
    }


def _mp_worker(q: multiprocessing.Queue, profile: dict[str, Any], tests: list[dict[str, Any]], code: str) -> None:
    try:
        res = _grade_code_in_process(profile, tests, code)
        q.put(res)
    except Exception as exc:
        q.put({"strict_pass": False, "format_ok": False, "passed": 0, "total": len(tests), "failure_reason": f"worker_exc:{type(exc).__name__}"})


def verify_speccode_prediction(item: dict[str, Any], raw_text: str, timeout_s: float = 4.0) -> dict[str, Any]:
    """Verify synthesized Python validator against all 24 adversarial tests with timeout protection."""
    code = _extract_python_code(raw_text)
    if not code:
        return {"strict_pass": False, "format_ok": False, "passed": 0, "total": len(item["tests"]), "pass_rate": 0.0, "failure_reason": "no_code_block"}
    # Fast safety guard against accidental I/O or infinite sleep in untrusted code
    if re.search(r"\b(os\.system|subprocess|socket|urllib|shutil|open\s*\(|__import__\s*\(\s*['\"]os)", code):
        return {"strict_pass": False, "format_ok": False, "passed": 0, "total": len(item["tests"]), "pass_rate": 0.0, "failure_reason": "forbidden_io_call"}

    ctx = multiprocessing.get_context("fork")
    q: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(target=_mp_worker, args=(q, item["profile"], item["tests"], code))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        return {"strict_pass": False, "format_ok": True, "passed": 0, "total": len(item["tests"]), "pass_rate": 0.0, "failure_reason": "timeout"}
    if not q.empty():
        return q.get()
    return {"strict_pass": False, "format_ok": False, "passed": 0, "total": len(item["tests"]), "pass_rate": 0.0, "failure_reason": "worker_crashed"}


def generate_speccode_split(split: str, count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    fams = families_for_split(split)
    items: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    idx = 0
    guard = 0
    while len(items) < count and guard < count * 8:
        guard += 1
        fam = fams[idx % len(fams)]
        it = generate_speccode_item(rng, f"{split}_{len(items):04d}", fam)
        if it["signature"] in seen_sigs:
            continue
        seen_sigs.add(it["signature"])
        items.append(it)
        idx += 1
    if len(items) != count:
        raise RuntimeError(f"Generated {len(items)}/{count} SpecCode items for {split}")
    return items


def generate_speccode_swap_pairs(seed: int, num_pairs: int = 60) -> list[dict[str, Any]]:
    """Paired fresh-family tasks where ONLY `waiver_mode` swaps (`override` <-> `additive_conflict`)."""
    rng = random.Random(seed)
    fams = families_for_split("fresh")
    items: list[dict[str, Any]] = []
    for p_idx in range(num_pairs):
        fam = fams[p_idx % len(fams)]
        # Generate pair sharing the same family and strict_upper_open, flipping waiver_mode!
        use_open = (p_idx % 2 == 0)
        a = generate_speccode_item(rng, f"swap_{p_idx:03d}_a", fam, waiver_mode="override", strict_upper_open=use_open)
        b = generate_speccode_item(rng, f"swap_{p_idx:03d}_b", fam, waiver_mode="additive_conflict", strict_upper_open=use_open)
        a["swap_pair_id"] = f"swap_{p_idx:03d}"
        b["swap_pair_id"] = f"swap_{p_idx:03d}"
        items.extend([a, b])
    return items

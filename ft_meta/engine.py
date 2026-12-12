"""Deterministic SpecPatch v2 compliance engine, DAG resolver, RFC 6902 executor, and verifier.

Resolution pipeline (100% deterministic, zero ambiguity):
1. Date & Scope filter: keep clauses with `effective_from <= eval_date < effective_until`
   and matching context scope (`"*"` matches any value). Dropped clauses have no effect.
2. Acyclic DAG revocation & superseding: each clause may specify `supersedes` or `revokes`
   referencing other clauses (strictly acyclic). Evaluate in reverse topological order:
   a surviving clause is DEACTIVATED iff at least one surviving, non-deactivated clause
   lists it in `supersedes` or `revokes`. (If C revokes B and B supersedes A, C deactivates
   B so A is restored!)
3. Per-group precedence resolution: group all live (non-deactivated) clauses by `rule_group`
   and keep ONLY the top-ranked winner(s) under the stated `precedence_rule`. Exact ties
   remain jointly active.
4. Conflict detection: detect unsatisfiable active constraints (`CONFLICTING_RULES`).
5. Clause evaluation & verdict priority:
   `CONFLICTING_RULES > INSUFFICIENT_EVIDENCE > NON_COMPLIANT > COMPLIANT`.
6. Executable RFC 6902 JSON Patch verification (including array `-` and index pointers):
   empty `[]` unless `NON_COMPLIANT`; for `NON_COMPLIANT`, must apply cleanly, make 100%
   of active clauses PASS (including coupled conditional and arithmetic invariants),
   preserve schema types, touch only violated/coupled paths, and contain zero redundant ops.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from datetime import date
from itertools import combinations, product
from typing import Any


SEVERITY_RANK: dict[str, int] = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}

VALID_VERDICTS = (
    "COMPLIANT",
    "NON_COMPLIANT",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_RULES",
)


@dataclass(frozen=True)
class PrecedenceSpec:
    rule_id: str
    split_tier: str  # "train", "dev_test_unseen", "fresh_unseen"
    description: str


PRECEDENCE_RULES: dict[str, PrecedenceSpec] = {
    # --- Train-seen precedence rules (4) ---
    "most_specific_then_latest_start": PrecedenceSpec(
        rule_id="most_specific_then_latest_start",
        split_tier="train",
        description=(
            "Within each rule_group, the live clause with the highest scope specificity "
            "(count of non-wildcard scope fields matched) wins; ties are broken by the "
            "latest effective_from date; remaining ties stay jointly active."
        ),
    ),
    "highest_priority_then_most_specific": PrecedenceSpec(
        rule_id="highest_priority_then_most_specific",
        split_tier="train",
        description=(
            "Within each rule_group, the live clause with the highest numeric priority wins; "
            "ties are broken by the highest scope specificity; remaining ties stay jointly active."
        ),
    ),
    "latest_start_then_highest_priority": PrecedenceSpec(
        rule_id="latest_start_then_highest_priority",
        split_tier="train",
        description=(
            "Within each rule_group, the live clause with the latest effective_from date wins; "
            "ties are broken by the highest numeric priority; remaining ties stay jointly active."
        ),
    ),
    "highest_severity_then_most_specific": PrecedenceSpec(
        rule_id="highest_severity_then_most_specific",
        split_tier="train",
        description=(
            "Within each rule_group, the live clause with the highest severity "
            "(CRITICAL > HIGH > MEDIUM > LOW) wins; ties are broken by the highest scope "
            "specificity; remaining ties stay jointly active."
        ),
    ),
    # --- Held-out unseen rules for Dev & Test (2) ---
    "lowest_priority_num_then_most_specific": PrecedenceSpec(
        rule_id="lowest_priority_num_then_most_specific",
        split_tier="dev_test_unseen",
        description=(
            "Within each rule_group, the live clause with the LOWEST numeric priority number "
            "(e.g. priority 10 beats priority 50) wins; ties are broken by the highest scope "
            "specificity; remaining ties stay jointly active."
        ),
    ),
    "earliest_start_then_highest_severity": PrecedenceSpec(
        rule_id="earliest_start_then_highest_severity",
        split_tier="dev_test_unseen",
        description=(
            "Within each rule_group, the grandfathered live clause with the EARLIEST effective_from "
            "date wins; ties are broken by the highest severity (CRITICAL > HIGH > MEDIUM > LOW); "
            "remaining ties stay jointly active."
        ),
    ),
    # --- Completely unseen rules for Fresh families & Instruction-Swap (3) ---
    "earliest_start_then_lowest_priority_num": PrecedenceSpec(
        rule_id="earliest_start_then_lowest_priority_num",
        split_tier="fresh_unseen",
        description=(
            "Within each rule_group, the grandfathered live clause with the EARLIEST effective_from "
            "date wins; ties are broken by the LOWEST numeric priority number (e.g. 10 beats 50); "
            "remaining ties stay jointly active."
        ),
    ),
    "least_specific_then_latest_start": PrecedenceSpec(
        rule_id="least_specific_then_latest_start",
        split_tier="fresh_unseen",
        description=(
            "Within each rule_group, the global baseline live clause with the LOWEST scope specificity "
            "(fewest non-wildcard scope fields) overrides local rules; ties are broken by the "
            "latest effective_from date; remaining ties stay jointly active."
        ),
    ),
    "shortest_window_then_highest_priority": PrecedenceSpec(
        rule_id="shortest_window_then_highest_priority",
        split_tier="fresh_unseen",
        description=(
            "Within each rule_group, the emergency live clause with the SHORTEST active window "
            "duration in days (effective_until minus effective_from) wins; ties are broken by "
            "the highest numeric priority; remaining ties stay jointly active."
        ),
    ),
}


def parse_iso_date(d: str) -> date:
    y, m, day = d.split("-")
    return date(int(y), int(m), int(day))


def scope_matches(clause_scope: dict[str, str], context: dict[str, str]) -> bool:
    for k, v in clause_scope.items():
        if v != "*" and context.get(k) != v:
            return False
    return True


def scope_specificity(clause_scope: dict[str, str]) -> int:
    return sum(1 for v in clause_scope.values() if v != "*")


def clause_window_days(clause: dict[str, Any]) -> int:
    return (parse_iso_date(clause["effective_until"]) - parse_iso_date(clause["effective_from"])).days


def is_effective(clause: dict[str, Any], eval_date: str) -> bool:
    d = parse_iso_date(eval_date)
    return parse_iso_date(clause["effective_from"]) <= d < parse_iso_date(clause["effective_until"])


def precedence_rank_key(clause: dict[str, Any], rule_id: str) -> tuple[int, int]:
    """Return a comparable tuple where LARGER tuple wins under `rule_id`."""
    spec = scope_specificity(clause["scope"])
    start_ord = parse_iso_date(clause["effective_from"]).toordinal()
    prio = int(clause["priority"])
    sev = SEVERITY_RANK[clause["severity"]]
    dur = clause_window_days(clause)

    if rule_id == "most_specific_then_latest_start":
        return (spec, start_ord)
    if rule_id == "highest_priority_then_most_specific":
        return (prio, spec)
    if rule_id == "latest_start_then_highest_priority":
        return (start_ord, prio)
    if rule_id == "highest_severity_then_most_specific":
        return (sev, spec)
    if rule_id == "lowest_priority_num_then_most_specific":
        return (-prio, spec)
    if rule_id == "earliest_start_then_highest_severity":
        return (-start_ord, sev)
    if rule_id == "earliest_start_then_lowest_priority_num":
        return (-start_ord, -prio)
    if rule_id == "least_specific_then_latest_start":
        return (-spec, start_ord)
    if rule_id == "shortest_window_then_highest_priority":
        return (-dur, prio)
    raise ValueError(f"Unknown precedence rule: {rule_id}")


# --- Acyclic DAG Revocation / Superseding / Dependency Resolver ---

def resolve_dag_liveness(surviving_clauses: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Resolve `supersedes`, `revokes`, and `requires_active` edges over Stage-1 surviving clauses.

    Topological evaluation (guaranteed acyclic):
    - Every edge `Y -> X` where Y supersedes/revokes X, or `X -> Y` where Y requires_active X,
      means the upstream node's liveness is determined strictly before the downstream node's.
    - A surviving clause `X` is LIVE iff:
        1. ALL clause IDs in `X.requires_active` are surviving AND LIVE, AND
        2. NO surviving LIVE clause `Y` lists `X` in `Y.supersedes` or `Y.revokes`.
    Returns `(live_clauses, deactivated_reason)` where `deactivated_reason[cid]` explains
    why `cid` was deactivated (e.g. `revoked_by:<Y>` or `missing_dep:<D>`).
    """
    by_id = {cl["clause_id"]: cl for cl in surviving_clauses}
    # Directed evaluation order: u must be evaluated before v if:
    # - u attacks v (u supersedes/revokes v), OR
    # - v requires_active u (v depends on u's liveness)
    preds: dict[str, set[str]] = {cid: set() for cid in by_id}
    succs: dict[str, set[str]] = {cid: set() for cid in by_id}
    attackers_of: dict[str, list[str]] = {cid: [] for cid in by_id}

    for cid, cl in by_id.items():
        for t in list(cl.get("supersedes") or []) + list(cl.get("revokes") or []):
            if t in by_id:
                attackers_of[t].append(cid)
                preds[t].add(cid)
                succs[cid].add(t)
        for dep in list(cl.get("requires_active") or []):
            if dep in by_id:
                preds[cid].add(dep)
                succs[dep].add(cid)

    in_deg = {cid: len(preds[cid]) for cid in by_id}
    queue = sorted(cid for cid, d in in_deg.items() if d == 0)
    topo: list[str] = []
    while queue:
        u = queue.pop(0)
        topo.append(u)
        for v in sorted(succs[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
                queue.sort()

    if len(topo) != len(by_id):
        raise ValueError("Cycle detected in supersedes/revokes/requires_active graph")

    is_live: dict[str, bool] = {}
    deactivated_reason: dict[str, str] = {}
    for cid in topo:
        cl = by_id[cid]
        # Check dependencies first: every required clause must survive Stage 1 AND be LIVE
        missing_deps = [d for d in (cl.get("requires_active") or []) if not is_live.get(d, False)]
        if missing_deps:
            is_live[cid] = False
            deactivated_reason[cid] = f"missing_dep:{missing_deps[0]}"
            continue
        live_attackers = sorted(a for a in attackers_of[cid] if is_live.get(a, False))
        if live_attackers:
            is_live[cid] = False
            deactivated_reason[cid] = f"attacked_by:{live_attackers[0]}"
            continue
        is_live[cid] = True

    live = [cl for cl in surviving_clauses if is_live[cl["clause_id"]]]
    return live, deactivated_reason


# --- JSON Pointer & Full RFC 6902 JSON Patch (Object + Array ops) ---

def split_pointer(path: str) -> list[str]:
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError(f"Invalid JSON Pointer: {path!r}")
    parts = path[1:].split("/")
    return [p.replace("~1", "/").replace("~0", "~") for p in parts]


def get_by_pointer(doc: dict[str, Any], path: str) -> tuple[bool, Any]:
    parts = split_pointer(path)
    cur: Any = doc
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
                cur = cur[idx]
            except (ValueError, IndexError):
                return False, None
        else:
            return False, None
    return True, cur


def canonical_schema_path(path: str, schema: dict[str, dict[str, Any]]) -> str | None:
    """Map an RFC 6902 pointer (including `/sec/list/-` or `/sec/list/2`) to its schema field path."""
    if path in schema:
        return path
    parts = split_pointer(path)
    if len(parts) >= 3:
        parent_path = "/" + "/".join(parts[:-1])
        if parent_path in schema and schema[parent_path]["type"] == "list":
            leaf = parts[-1]
            if leaf == "-" or leaf.isdigit():
                return parent_path
    return None


def apply_json_patch(doc: dict[str, Any], patch: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute RFC 6902 JSON Patch (`add`, `replace`, `remove`) on objects and arrays."""
    if not isinstance(patch, list):
        raise ValueError("patch must be a list")
    out = copy.deepcopy(doc)
    for idx, op_obj in enumerate(patch):
        if not isinstance(op_obj, dict):
            raise ValueError(f"patch[{idx}] is not an object")
        op = op_obj.get("op")
        path = op_obj.get("path")
        if op not in ("add", "replace", "remove"):
            raise ValueError(f"Unsupported patch op {op!r} at index {idx}")
        parts = split_pointer(path)
        if not parts:
            raise ValueError(f"Empty path at index {idx}")
        parent: Any = out
        for p in parts[:-1]:
            if isinstance(parent, dict) and p in parent:
                parent = parent[p]
            elif isinstance(parent, list) and p.isdigit() and int(p) < len(parent):
                parent = parent[int(p)]
            else:
                raise ValueError(f"Parent path missing for {path!r} at index {idx}")
        leaf = parts[-1]
        if isinstance(parent, dict):
            if op == "replace":
                if leaf not in parent:
                    raise ValueError(f"Cannot replace missing path {path!r}")
                if "value" not in op_obj:
                    raise ValueError(f"Missing 'value' for replace at {path!r}")
                parent[leaf] = copy.deepcopy(op_obj["value"])
            elif op == "add":
                if "value" not in op_obj:
                    raise ValueError(f"Missing 'value' for add at {path!r}")
                parent[leaf] = copy.deepcopy(op_obj["value"])
            elif op == "remove":
                if leaf not in parent:
                    raise ValueError(f"Cannot remove missing path {path!r}")
                del parent[leaf]
        elif isinstance(parent, list):
            if op == "add":
                if "value" not in op_obj:
                    raise ValueError(f"Missing 'value' for array add at {path!r}")
                if leaf == "-":
                    parent.append(copy.deepcopy(op_obj["value"]))
                elif leaf.isdigit() and 0 <= int(leaf) <= len(parent):
                    parent.insert(int(leaf), copy.deepcopy(op_obj["value"]))
                else:
                    raise ValueError(f"Invalid array index {leaf!r} for add at {path!r}")
            elif op == "replace":
                if "value" not in op_obj:
                    raise ValueError(f"Missing 'value' for array replace at {path!r}")
                if leaf.isdigit() and 0 <= int(leaf) < len(parent):
                    parent[int(leaf)] = copy.deepcopy(op_obj["value"])
                else:
                    raise ValueError(f"Invalid array index {leaf!r} for replace at {path!r}")
            elif op == "remove":
                if leaf.isdigit() and 0 <= int(leaf) < len(parent):
                    parent.pop(int(leaf))
                else:
                    raise ValueError(f"Invalid array index {leaf!r} for remove at {path!r}")
        else:
            raise ValueError(f"Parent of {path!r} is neither object nor list")
    return out


# --- Constraint evaluation ---

def _is_missing(present: bool, val: Any) -> bool:
    if not present or val is None:
        return True
    if isinstance(val, str) and val.strip().upper() == "UNVERIFIED":
        return True
    return False


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def constraint_paths(constraint: dict[str, Any]) -> list[str]:
    op = constraint["op"]
    if op == "none":
        return []
    if op in ("rel_lte", "linear_lte"):
        return [constraint["left_path"], constraint["right_path"]]
    if op.startswith("cond_"):
        return [constraint["if_path"], constraint["then_path"]]
    return [constraint["path"]]


def evaluate_simple_op(op: str, val: Any, target: Any) -> bool:
    if op == "eq":
        return val == target and type(val) is type(target)
    if op == "neq":
        return val != target
    if op == "gte":
        return _is_int(val) and val >= target
    if op == "lte":
        return _is_int(val) and val <= target
    if op == "between":
        lo, hi = target
        return _is_int(val) and lo <= val <= hi
    if op == "in_set":
        return val in target
    if op == "not_in_set":
        return val not in target
    if op == "contains":
        return isinstance(val, list) and target in val
    if op == "excludes":
        return isinstance(val, list) and target not in val
    raise ValueError(f"Unknown simple op: {op}")


def evaluate_constraint(constraint: dict[str, Any], config: dict[str, Any]) -> str:
    """Return 'PASS', 'FAIL', or 'UNKNOWN'."""
    op = constraint["op"]
    if op == "none":
        # Pure revocation/administrative directive with no direct field requirement
        return "PASS"

    if op == "rel_lte":
        p1, v1 = get_by_pointer(config, constraint["left_path"])
        p2, v2 = get_by_pointer(config, constraint["right_path"])
        if _is_missing(p1, v1) or _is_missing(p2, v2):
            return "UNKNOWN"
        if not (_is_int(v1) and _is_int(v2)):
            return "FAIL"
        return "PASS" if v1 <= v2 else "FAIL"

    if op == "linear_lte":
        # mult * left + offset <= right
        p1, v1 = get_by_pointer(config, constraint["left_path"])
        p2, v2 = get_by_pointer(config, constraint["right_path"])
        if _is_missing(p1, v1) or _is_missing(p2, v2):
            return "UNKNOWN"
        if not (_is_int(v1) and _is_int(v2)):
            return "FAIL"
        mult = int(constraint.get("mult", 1))
        offset = int(constraint.get("offset", 0))
        return "PASS" if (mult * v1 + offset) <= v2 else "FAIL"

    if op.startswith("cond_"):
        p_if, v_if = get_by_pointer(config, constraint["if_path"])
        if _is_missing(p_if, v_if):
            return "UNKNOWN"
        triggered = v_if == constraint["if_value"] and type(v_if) is type(constraint["if_value"])
        if not triggered:
            return "PASS"
        p_th, v_th = get_by_pointer(config, constraint["then_path"])
        if _is_missing(p_th, v_th):
            return "UNKNOWN"
        sub_op = op[len("cond_"):]
        return "PASS" if evaluate_simple_op(sub_op, v_th, constraint["then_value"]) else "FAIL"

    present, val = get_by_pointer(config, constraint["path"])
    if _is_missing(present, val):
        return "UNKNOWN"
    return "PASS" if evaluate_simple_op(op, val, constraint["value"]) else "FAIL"


def check_field_type(val: Any, field_schema: dict[str, Any]) -> bool:
    ftype = field_schema["type"]
    if ftype == "int":
        if not _is_int(val):
            return False
        lo = field_schema.get("min")
        hi = field_schema.get("max")
        if lo is not None and val < lo:
            return False
        if hi is not None and val > hi:
            return False
        return True
    if ftype == "bool":
        return isinstance(val, bool)
    if ftype == "enum":
        return isinstance(val, str) and val in field_schema["values"]
    if ftype == "list":
        if not isinstance(val, list):
            return False
        allowed = set(field_schema["values"])
        return all(isinstance(x, str) and x in allowed for x in val)
    return False


# --- Satisfiability / Conflict Detector & Minimal Gold Patch Solver ---

def _valid_single_field_candidates(
    path: str,
    field_schema: dict[str, Any],
    constraints: list[dict[str, Any]],
) -> list[Any]:
    ftype = field_schema["type"]
    if ftype == "bool":
        domain: list[Any] = [False, True]
    elif ftype == "enum":
        domain = list(field_schema["values"])
    elif ftype == "int":
        lo = int(field_schema["min"])
        hi = int(field_schema["max"])
        pts = {lo, hi}
        for c in constraints:
            op = c["op"]
            v = c.get("value")
            if op in ("eq", "gte", "lte") and _is_int(v):
                for delta in (-1, 0, 1):
                    if lo <= v + delta <= hi:
                        pts.add(v + delta)
            elif op == "neq" and _is_int(v):
                for delta in (-1, 1):
                    if lo <= v + delta <= hi:
                        pts.add(v + delta)
            elif op == "between":
                for b in v:
                    for delta in (-1, 0, 1):
                        if lo <= b + delta <= hi:
                            pts.add(b + delta)
        domain = sorted(pts)
    elif ftype == "list":
        all_vals = list(field_schema["values"])
        req = {c["value"] for c in constraints if c["op"] == "contains"}
        exc = {c["value"] for c in constraints if c["op"] == "excludes"}
        if req & exc:
            return []
        base = [x for x in all_vals if x in req]
        extras = [x for x in all_vals if x not in req and x not in exc]
        domain = [base]
        if extras:
            domain.append(base + [extras[0]])
        for c in constraints:
            if c["op"] == "eq" and isinstance(c["value"], list):
                domain.append(c["value"])
    else:
        return []

    valid = []
    for cand in domain:
        if all(evaluate_simple_op(c["op"], cand, c["value"]) for c in constraints):
            valid.append(cand)
    return valid


def find_conflicts(
    active_clauses: list[dict[str, Any]],
    schema: dict[str, dict[str, Any]],
) -> list[str]:
    """Detect all clauses participating in an unsatisfiable constraint conflict."""
    conflicting_ids: set[str] = set()

    unary_by_path: dict[str, list[dict[str, Any]]] = {}
    for cl in active_clauses:
        c = cl["constraint"]
        if c["op"] not in ("none", "rel_lte", "linear_lte") and not c["op"].startswith("cond_"):
            unary_by_path.setdefault(c["path"], []).append(cl)

    valid_by_path: dict[str, list[Any]] = {}
    for path, clist in unary_by_path.items():
        cands = _valid_single_field_candidates(path, schema[path], [x["constraint"] for x in clist])
        valid_by_path[path] = cands
        if len(clist) >= 2 and not cands:
            for x in clist:
                conflicting_ids.add(x["clause_id"])

    # Check forced conditional conflicts
    for cl in active_clauses:
        c = cl["constraint"]
        if not c["op"].startswith("cond_"):
            continue
        if_path, then_path = c["if_path"], c["then_path"]
        if if_path in valid_by_path and len(valid_by_path[if_path]) == 1 and valid_by_path[if_path][0] == c["if_value"]:
            sub_c = {"op": c["op"][len("cond_"):], "path": then_path, "value": c["then_value"]}
            existing = [x["constraint"] for x in unary_by_path.get(then_path, [])]
            cands = _valid_single_field_candidates(then_path, schema[then_path], existing + [sub_c])
            if not cands:
                conflicting_ids.add(cl["clause_id"])
                for x in unary_by_path.get(if_path, []):
                    conflicting_ids.add(x["clause_id"])
                for x in unary_by_path.get(then_path, []):
                    conflicting_ids.add(x["clause_id"])

    # Check rel_lte / linear_lte conflicts
    for cl in active_clauses:
        c = cl["constraint"]
        if c["op"] not in ("rel_lte", "linear_lte"):
            continue
        lp, rp = c["left_path"], c["right_path"]
        mult = int(c.get("mult", 1))
        offset = int(c.get("offset", 0))
        lcands = valid_by_path.get(lp) or [schema[lp]["min"], schema[lp]["max"]]
        rcands = valid_by_path.get(rp) or [schema[rp]["min"], schema[rp]["max"]]
        if lcands and rcands and (mult * min(lcands) + offset) > max(rcands):
            conflicting_ids.add(cl["clause_id"])
            for x in unary_by_path.get(lp, []):
                conflicting_ids.add(x["clause_id"])
            for x in unary_by_path.get(rp, []):
                conflicting_ids.add(x["clause_id"])

    return sorted(conflicting_ids)


def resolve_active_clauses(
    clauses: list[dict[str, Any]],
    eval_date: str,
    context: dict[str, str],
    precedence_rule: str,
) -> list[dict[str, Any]]:
    """Step 1: Date & scope filter -> Step 2: DAG revocation -> Step 3: Per-group precedence."""
    surviving = [
        cl for cl in clauses
        if is_effective(cl, eval_date) and scope_matches(cl["scope"], context)
    ]
    live, _ = resolve_dag_liveness(surviving)
    # Exclude pure administrative revocation-only clauses (op == "none") from governing active_clauses?
    # NO: include every live winning clause in its rule_group so revokers in group="revocation_directive"
    # are cleanly tracked — OR even cleaner: revokers live in their own real rule_group with real constraints
    # or `op == "none"` administrative revocation clauses that are NOT included in `active_clauses`!
    # Let's make revokers carry `kind: "directive"` (pure revocation/superseding notices are NOT compliance
    # requirements; or even cleaner, EVERY clause has a real compliance requirement and `rule_group`!).
    # Making EVERY clause a real compliance clause with a `rule_group` keeps the schema 100% uniform:
    # every surviving, non-deactivated winning clause per `rule_group` is in `active_clauses`!
    by_group: dict[str, list[dict[str, Any]]] = {}
    for cl in live:
        by_group.setdefault(cl["rule_group"], []).append(cl)

    active: list[dict[str, Any]] = []
    for group in sorted(by_group):
        group_clauses = by_group[group]
        best_key = max(precedence_rank_key(cl, precedence_rule) for cl in group_clauses)
        winners = [cl for cl in group_clauses if precedence_rank_key(cl, precedence_rule) == best_key]
        active.extend(winners)
    active.sort(key=lambda cl: cl["clause_id"])
    return active


def solve_minimal_patch(
    config: dict[str, Any],
    active_clauses: list[dict[str, Any]],
    schema: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute a minimal valid RFC 6902 JSON Patch making all `active_clauses` PASS."""
    failed = [cl for cl in active_clauses if evaluate_constraint(cl["constraint"], config) == "FAIL"]
    if not failed:
        return []

    candidate_paths: set[str] = set()
    for cl in failed:
        candidate_paths.update(constraint_paths(cl["constraint"]))

    changed = True
    while changed:
        changed = False
        for cl in active_clauses:
            cpaths = set(constraint_paths(cl["constraint"]))
            if cpaths & candidate_paths and not cpaths.issubset(candidate_paths):
                candidate_paths.update(cpaths)
                changed = True

    unary_by_path: dict[str, list[dict[str, Any]]] = {}
    for cl in active_clauses:
        c = cl["constraint"]
        if c["op"] not in ("none", "rel_lte", "linear_lte") and not c["op"].startswith("cond_"):
            unary_by_path.setdefault(c["path"], []).append(c)

    options_by_path: dict[str, list[Any]] = {}
    for path in sorted(candidate_paths):
        present, cur_val = get_by_pointer(config, path)
        fschema = schema[path]
        c_list = list(unary_by_path.get(path, []))
        extra_vals: list[Any] = []
        if present and not _is_missing(present, cur_val):
            extra_vals.append(cur_val)
        for cl in active_clauses:
            c = cl["constraint"]
            if c["op"].startswith("cond_") and c["then_path"] == path:
                sub_op = c["op"][len("cond_"):]
                extra_vals.extend(_valid_single_field_candidates(path, fschema, c_list + [{"op": sub_op, "path": path, "value": c["then_value"]}]))
            elif c["op"] in ("rel_lte", "linear_lte"):
                mult = int(c.get("mult", 1))
                offset = int(c.get("offset", 0))
                if c["left_path"] == path:
                    _, rval = get_by_pointer(config, c["right_path"])
                    if _is_int(rval):
                        target_l = (rval - offset) // mult
                        extra_vals.append(max(fschema["min"], min(fschema["max"], target_l)))
                elif c["right_path"] == path:
                    _, lval = get_by_pointer(config, c["left_path"])
                    if _is_int(lval):
                        target_r = mult * lval + offset
                        extra_vals.append(max(fschema["min"], min(fschema["max"], target_r)))
        base_cands = _valid_single_field_candidates(path, fschema, c_list)
        if fschema["type"] == "list" and isinstance(cur_val, list):
            edited = list(cur_val)
            for c in c_list:
                if c["op"] == "contains" and c["value"] not in edited:
                    edited.append(c["value"])
                elif c["op"] == "excludes" and c["value"] in edited:
                    edited = [x for x in edited if x != c["value"]]
            for cl in active_clauses:
                c = cl["constraint"]
                if c["op"] == "cond_contains" and c["then_path"] == path and c["then_value"] not in edited:
                    edited.append(c["then_value"])
                elif c["op"] == "cond_excludes" and c["then_path"] == path and c["then_value"] in edited:
                    edited = [x for x in edited if x != c["then_value"]]
            extra_vals.insert(0, edited)

        dedup: list[Any] = []
        for v in extra_vals + base_cands:
            if check_field_type(v, fschema) and not any(v == e and type(v) is type(e) for e in dedup):
                dedup.append(v)
        if fschema["type"] == "int" and _is_int(cur_val) and len(dedup) > 1:
            first = [v for v in dedup if v == cur_val]
            rest = sorted([v for v in dedup if v != cur_val], key=lambda x: abs(x - cur_val))
            dedup = first + rest[:8]
        else:
            dedup = dedup[:8]
        options_by_path[path] = dedup

    paths = sorted(candidate_paths)
    for k in range(1, min(len(paths), 4) + 1):
        for chosen_paths in combinations(paths, k):
            val_lists = []
            skip = False
            for p in chosen_paths:
                _, cur_v = get_by_pointer(config, p)
                alts = [v for v in options_by_path[p] if not (v == cur_v and type(v) is type(cur_v))]
                if not alts:
                    skip = True
                    break
                val_lists.append(alts)
            if skip:
                continue
            for combo in product(*val_lists):
                patch = []
                for p, new_v in zip(chosen_paths, combo):
                    present, _ = get_by_pointer(config, p)
                    patch.append({"op": "replace" if present else "add", "path": p, "value": new_v})
                patched = apply_json_patch(config, patch)
                if all(evaluate_constraint(cl["constraint"], patched) == "PASS" for cl in active_clauses):
                    return patch
    raise RuntimeError("No valid minimal patch found for NON_COMPLIANT instance")


def solve_item(item: dict[str, Any]) -> dict[str, Any]:
    """Compute exact ground truth for a SpecPatch v2 item."""
    active = resolve_active_clauses(
        clauses=item["clauses"],
        eval_date=item["eval_date"],
        context=item["context"],
        precedence_rule=item["precedence_rule"],
    )
    active_ids = [cl["clause_id"] for cl in active]
    schema = item["schema"]
    config = item["config"]

    conflicts = find_conflicts(active, schema)
    if conflicts:
        return {
            "verdict": "CONFLICTING_RULES",
            "active_clauses": active_ids,
            "triggered_clauses": conflicts,
            "patch": [],
        }

    statuses = {cl["clause_id"]: evaluate_constraint(cl["constraint"], config) for cl in active}
    unknown_ids = sorted(cid for cid, st in statuses.items() if st == "UNKNOWN")
    if unknown_ids:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "active_clauses": active_ids,
            "triggered_clauses": unknown_ids,
            "patch": [],
        }

    failed_ids = sorted(cid for cid, st in statuses.items() if st == "FAIL")
    if failed_ids:
        patch = solve_minimal_patch(config, active, schema)
        return {
            "verdict": "NON_COMPLIANT",
            "active_clauses": active_ids,
            "triggered_clauses": failed_ids,
            "patch": patch,
        }

    return {
        "verdict": "COMPLIANT",
        "active_clauses": active_ids,
        "triggered_clauses": [],
        "patch": [],
    }


# --- Independent Parser & Verifier ---

def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_response"
    txt = raw_text.strip()
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S | re.I)
    candidates = fenced[-1:] + [txt] if fenced else [txt]
    if "{" in txt and "}" in txt:
        start = txt.find("{")
        end = txt.rfind("}")
        if end > start:
            candidates.append(txt[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            continue
    return None, "invalid_json"


def _allowed_patch_paths(
    config: dict[str, Any],
    active_clauses: list[dict[str, Any]],
) -> set[str]:
    failed = [cl for cl in active_clauses if evaluate_constraint(cl["constraint"], config) == "FAIL"]
    allowed: set[str] = set()
    for cl in failed:
        allowed.update(constraint_paths(cl["constraint"]))
    changed = True
    while changed:
        changed = False
        for cl in active_clauses:
            cpaths = set(constraint_paths(cl["constraint"]))
            if cpaths & allowed and not cpaths.issubset(allowed):
                allowed.update(cpaths)
                changed = True
    return allowed


def verify_prediction(item: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Deterministically grade a model completion against `item`."""
    gold = item.get("gold") or solve_item(item)
    pred, parse_err = extract_json_object(raw_text)
    if pred is None:
        return {
            "strict_pass": False,
            "format_ok": False,
            "active_exact": False,
            "verdict_exact": False,
            "triggered_exact": False,
            "patch_ok": False,
            "failure_reason": parse_err or "invalid_json",
            "gold_verdict": gold["verdict"],
            "pred_verdict": None,
        }

    required_keys = {"verdict", "active_clauses", "triggered_clauses", "patch"}
    if set(pred.keys()) != required_keys:
        return {
            "strict_pass": False,
            "format_ok": False,
            "active_exact": False,
            "verdict_exact": False,
            "triggered_exact": False,
            "patch_ok": False,
            "failure_reason": f"schema_keys_mismatch:{sorted(pred.keys())}",
            "gold_verdict": gold["verdict"],
            "pred_verdict": pred.get("verdict"),
        }

    pred_verdict = pred["verdict"]
    pred_active = pred["active_clauses"]
    pred_triggered = pred["triggered_clauses"]
    pred_patch = pred["patch"]

    if (
        pred_verdict not in VALID_VERDICTS
        or not isinstance(pred_active, list)
        or not all(isinstance(x, str) for x in pred_active)
        or not isinstance(pred_triggered, list)
        or not all(isinstance(x, str) for x in pred_triggered)
        or not isinstance(pred_patch, list)
    ):
        return {
            "strict_pass": False,
            "format_ok": False,
            "active_exact": False,
            "verdict_exact": False,
            "triggered_exact": False,
            "patch_ok": False,
            "failure_reason": "field_type_error",
            "gold_verdict": gold["verdict"],
            "pred_verdict": pred_verdict if isinstance(pred_verdict, str) else None,
        }

    active_exact = sorted(set(pred_active)) == gold["active_clauses"] and len(pred_active) == len(gold["active_clauses"])
    verdict_exact = pred_verdict == gold["verdict"]
    triggered_exact = (
        sorted(set(pred_triggered)) == gold["triggered_clauses"]
        and len(pred_triggered) == len(gold["triggered_clauses"])
    )

    patch_ok = False
    patch_err = None
    if gold["verdict"] != "NON_COMPLIANT":
        patch_ok = len(pred_patch) == 0
        if not patch_ok:
            patch_err = "unexpected_patch_on_non_repair_verdict"
    else:
        if len(pred_patch) == 0:
            patch_err = "missing_patch"
        else:
            try:
                active = resolve_active_clauses(
                    item["clauses"], item["eval_date"], item["context"], item["precedence_rule"]
                )
                allowed_paths = _allowed_patch_paths(item["config"], active)
                touched_schema_paths: set[str] = set()
                seen_exact_paths: set[str] = set()
                for op_obj in pred_patch:
                    if not isinstance(op_obj, dict) or "path" not in op_obj:
                        raise ValueError("malformed_patch_op")
                    raw_p = op_obj["path"]
                    canon_p = canonical_schema_path(raw_p, item["schema"])
                    if canon_p is None or canon_p not in allowed_paths:
                        raise ValueError(f"collateral_path_edit:{raw_p}")
                    if raw_p in seen_exact_paths and not raw_p.endswith("/-"):
                        raise ValueError(f"duplicate_path_edit:{raw_p}")
                    seen_exact_paths.add(raw_p)
                    touched_schema_paths.add(canon_p)
                patched = apply_json_patch(item["config"], pred_patch)
                for p in touched_schema_paths:
                    present, val = get_by_pointer(patched, p)
                    if not present or not check_field_type(val, item["schema"][p]):
                        raise ValueError(f"invalid_patched_value:{p}")
                still_failing = [
                    cl["clause_id"]
                    for cl in active
                    if evaluate_constraint(cl["constraint"], patched) != "PASS"
                ]
                if still_failing:
                    raise ValueError(f"post_patch_violations:{still_failing}")
                # Strict minimality: removing any single op must leave >=1 failing clause or fail apply
                for drop_idx in range(len(pred_patch)):
                    sub_patch = pred_patch[:drop_idx] + pred_patch[drop_idx + 1 :]
                    try:
                        sub_patched = apply_json_patch(item["config"], sub_patch)
                    except Exception:
                        continue
                    if all(evaluate_constraint(cl["constraint"], sub_patched) == "PASS" for cl in active):
                        raise ValueError(f"redundant_patch_op:{pred_patch[drop_idx]['path']}")
                patch_ok = True
            except Exception as exc:
                patch_ok = False
                patch_err = str(exc)

    strict_pass = active_exact and verdict_exact and triggered_exact and patch_ok
    if strict_pass:
        reason = "ok"
    elif not active_exact:
        reason = "wrong_active_clauses"
    elif not verdict_exact:
        reason = f"wrong_verdict:{pred_verdict}_vs_{gold['verdict']}"
    elif not triggered_exact:
        reason = "wrong_triggered_clauses"
    else:
        reason = f"patch_failed:{patch_err}"

    return {
        "strict_pass": strict_pass,
        "format_ok": True,
        "active_exact": active_exact,
        "verdict_exact": verdict_exact,
        "triggered_exact": triggered_exact,
        "patch_ok": patch_ok,
        "failure_reason": reason,
        "gold_verdict": gold["verdict"],
        "pred_verdict": pred_verdict,
    }

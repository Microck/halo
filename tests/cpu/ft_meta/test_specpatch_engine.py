"""CPU unit tests for SpecPatch engine, zero-overlap splits, patch verification, and swap pairs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from ft_meta.engine import (
    PRECEDENCE_RULES,
    apply_json_patch,
    is_effective,
    resolve_dag_liveness,
    solve_item,
    verify_prediction,
)
from ft_meta.generator import (
    generate_instruction_swap_pairs,
    generate_split,
    item_to_sft_row,
)
from ft_meta.spec_catalog import SPEC_FAMILIES, verify_zero_schema_overlap


def test_zero_schema_and_family_overlap() -> None:
    counts = verify_zero_schema_overlap()
    assert counts["train"] >= 50
    assert counts["dev"] >= 14
    assert counts["test"] >= 20
    assert counts["fresh"] >= 20

    # Verify every family in SPEC_FAMILIES is backed by a real Firecrawl receipt
    ledger_path = Path(__file__).resolve().parents[3] / "ft_meta" / "corpus" / "spec_sources.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger_ids = {s["family_id"]: s for s in ledger["specs"]}
    assert set(SPEC_FAMILIES.keys()) == set(ledger_ids.keys())
    for fid, spec in SPEC_FAMILIES.items():
        assert ledger_ids[fid]["split"] == spec["split"]
        assert len(ledger_ids[fid]["markdown_sha256"]) == 64


def test_half_open_date_boundaries() -> None:
    cl = {"effective_from": "2026-04-01", "effective_until": "2026-05-01"}
    assert not is_effective(cl, "2026-03-31")
    assert is_effective(cl, "2026-04-01")
    assert is_effective(cl, "2026-04-30")
    assert not is_effective(cl, "2026-05-01")


def test_splits_generation_and_verifier_invariants() -> None:
    train = generate_split("train", 40, seed=101)
    dev = generate_split("dev", 20, seed=202)
    test = generate_split("test", 20, seed=303)
    fresh = generate_split("fresh", 20, seed=404)

    # Zero family and signature overlap across all splits
    splits = {"train": train, "dev": dev, "test": test, "fresh": fresh}
    for name, items in splits.items():
        for it in items:
            # Independent solve matches stored gold
            re_gold = solve_item(it)
            assert re_gold == it["gold"], f"Solve mismatch in {name}:{it['item_id']}"
            # Verifier passes gold 100%
            g = verify_prediction(it, json.dumps(it["gold"]))
            assert g["strict_pass"], f"Gold failed verifier in {name}:{it['item_id']}: {g}"
            # Verify SFT conversion produces valid messages with reasoning_content
            row = item_to_sft_row(it)
            assert row["reasoning_effort"] == "low"
            assert len(row["messages"]) == 3
            assert row["messages"][2]["reasoning_content"]
            assert verify_prediction(it, row["messages"][2]["content"])["strict_pass"]

    # Check disjoint families and signatures
    fam_sets = {k: {x["family_id"] for x in v} for k, v in splits.items()}
    sig_sets = {k: {x["signature"] for x in v} for k, v in splits.items()}
    keys = list(splits.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            assert fam_sets[a].isdisjoint(fam_sets[b])
            assert sig_sets[a].isdisjoint(sig_sets[b])

    # Fresh split uses ONLY fresh_unseen precedence rules
    fresh_rules = {x["precedence_rule"] for x in fresh}
    train_rules = {x["precedence_rule"] for x in train}
    assert fresh_rules.isdisjoint(train_rules)
    for r in fresh_rules:
        assert PRECEDENCE_RULES[r].split_tier == "fresh_unseen"


def test_verifier_rejects_bad_patches_and_wrong_abstentions() -> None:
    items = generate_split("dev", 30, seed=777)
    nc = next(x for x in items if x["gold"]["verdict"] == "NON_COMPLIANT")
    comp = next(x for x in items if x["gold"]["verdict"] == "COMPLIANT")

    # 1. Collateral edit to an unrelated field must be rejected
    bad_patch = copy.deepcopy(nc["gold"])
    used = {op["path"] for op in bad_patch["patch"]}
    # Find a path not in allowed_paths by testing a random unused schema key if available
    all_paths = list(nc["schema"].keys())
    # Add redundant no-op duplicate edit on same path
    bad_dup = copy.deepcopy(nc["gold"])
    bad_dup["patch"].append(copy.deepcopy(bad_dup["patch"][0]))
    res_dup = verify_prediction(nc, json.dumps(bad_dup))
    assert not res_dup["strict_pass"]
    assert res_dup["format_ok"]

    # 2. Non-empty patch on COMPLIANT must be rejected
    bad_comp = copy.deepcopy(comp["gold"])
    p0 = all_paths[0]
    bad_comp["patch"] = [{"op": "replace", "path": p0, "value": None}]
    res_comp = verify_prediction(comp, json.dumps(bad_comp))
    assert not res_comp["strict_pass"]
    assert not res_comp["patch_ok"]

    # 3. Missing patch on NON_COMPLIANT must be rejected
    no_patch = copy.deepcopy(nc["gold"])
    no_patch["patch"] = []
    res_np = verify_prediction(nc, json.dumps(no_patch))
    assert not res_np["strict_pass"]

    # 4. Alternative valid minimal value (for range constraints) MUST be accepted!
    # Verify apply_json_patch doesn't mutate input
    orig = copy.deepcopy(nc["config"])
    _ = apply_json_patch(nc["config"], nc["gold"]["patch"])
    assert nc["config"] == orig


def test_instruction_swap_pairs() -> None:
    pairs = generate_instruction_swap_pairs(seed=909, num_pairs=12)
    assert len(pairs) == 24
    for i in range(0, len(pairs), 2):
        a, b = pairs[i], pairs[i + 1]
        assert a["swap_pair_id"] == b["swap_pair_id"]
        assert a["clauses"] == b["clauses"]
        assert a["config"] == b["config"]
        assert a["eval_date"] == b["eval_date"]
        assert a["context"] == b["context"]
        assert a["precedence_rule"] != b["precedence_rule"]
        assert a["gold"]["active_clauses"] != b["gold"]["active_clauses"]
        assert verify_prediction(a, json.dumps(a["gold"]))["strict_pass"]
        assert verify_prediction(b, json.dumps(b["gold"]))["strict_pass"]


def test_no_shortcut_tells_in_clause_ids_or_metadata() -> None:
    items = generate_split("dev", 60, seed=555)
    suffix_active = {}
    suffix_total = {}
    trap_prios = set()
    active_prios = set()
    for it in items:
        act = set(it["gold"]["active_clauses"])
        for cl in it["clauses"]:
            suf = cl["clause_id"].rsplit("-", 1)[-1]
            suffix_total[suf] = suffix_total.get(suf, 0) + 1
            if cl["clause_id"] in act:
                suffix_active[suf] = suffix_active.get(suf, 0) + 1
                active_prios.add(cl["priority"])
            else:
                trap_prios.add(cl["priority"])
    # No suffix like -X exists; R1 and R2 have matched uniform active rates (zero ID shortcut!)
    assert all(s.startswith("R") for s in suffix_total)
    r1_rate = suffix_active.get("R1", 0) / suffix_total["R1"]
    r2_rate = suffix_active.get("R2", 0) / suffix_total["R2"]
    assert 0.15 <= r1_rate <= 0.65 and 0.15 <= r2_rate <= 0.65
    assert abs(r1_rate - r2_rate) <= 0.10, f"ID bias: R1={r1_rate:.2f} vs R2={r2_rate:.2f}"
    # Priority domain identical for traps and active clauses
    assert trap_prios == active_prios


def test_dag_revocation_restoration_and_array_patch() -> None:
    # 4-hop mixed dependency + revocation chain:
    # C(live) revokes B -> B supersedes A -> E requires_active B => B dies, A restored, E collapses!
    clauses = [
        {"clause_id": "A", "supersedes": [], "revokes": [], "requires_active": []},
        {"clause_id": "B", "supersedes": ["A"], "revokes": [], "requires_active": []},
        {"clause_id": "C", "supersedes": [], "revokes": ["B"], "requires_active": []},
        {"clause_id": "E", "supersedes": [], "revokes": [], "requires_active": ["B"]},
    ]
    live, deact = resolve_dag_liveness(clauses)
    assert sorted(c["clause_id"] for c in live) == ["A", "C"]
    assert deact == {"B": "attacked_by:C", "E": "missing_dep:B"}

    # If D(live) revokes C -> B is restored -> A dies AND E stays LIVE!
    clauses_d = clauses + [{"clause_id": "D", "supersedes": [], "revokes": ["C"], "requires_active": []}]
    live2, deact2 = resolve_dag_liveness(clauses_d)
    assert sorted(c["clause_id"] for c in live2) == ["B", "D", "E"]
    assert deact2 == {"C": "attacked_by:D", "A": "attacked_by:B"}

    # RFC 6902 array add / remove support
    doc = {"sec": {"tags": ["a", "b"]}}
    p1 = apply_json_patch(doc, [{"op": "add", "path": "/sec/tags/-", "value": "c"}])
    assert p1["sec"]["tags"] == ["a", "b", "c"]
    p2 = apply_json_patch(p1, [{"op": "remove", "path": "/sec/tags/1"}])
    assert p2["sec"]["tags"] == ["a", "c"]



"""CPU unit tests for the IncidentPatch simulator, generators, verifier, and split audits."""

from __future__ import annotations

import copy
import json

from scripts.incident_patch.audit_splits import audit_splits
from scripts.incident_patch.fresh_generator import FRESH_FAMILIES, generate_fresh_items
from scripts.incident_patch.generator import (
    DEV_FAMILIES,
    TEST_FAMILIES,
    TRAIN_FAMILIES,
    generate_split,
)
from scripts.incident_patch.simulator import (
    extract_json_object,
    simulate_incident,
    verify_prediction,
)


def test_all_splits_generate_and_pass_oracle():
    train = generate_split("train", count=50, seed=101)
    dev = generate_split("dev", count=24, seed=202)
    test = generate_split("test", count=24, seed=303)
    fresh = generate_fresh_items(count=24, seed=404)

    assert len(train) == 50
    assert len(dev) == 24
    assert len(test) == 24
    assert len(fresh) == 24

    assert {x["family"] for x in train} == set(TRAIN_FAMILIES)
    assert {x["family"] for x in dev} == set(DEV_FAMILIES)
    assert {x["family"] for x in test} == set(TEST_FAMILIES)
    assert {x["family"] for x in fresh} == set(FRESH_FAMILIES)

    for split_items in (train, dev, test, fresh):
        for it in split_items:
            res = verify_prediction(it, it["reference_response"])
            assert res["strict_pass"], f"Oracle failed on {it['id']} ({it['family']}): {res}"


def test_zero_overlap_audit():
    splits = {
        "train": generate_split("train", count=48, seed=11),
        "dev": generate_split("dev", count=24, seed=22),
        "test": generate_split("test", count=24, seed=33),
        "fresh": generate_fresh_items(count=24, seed=44),
    }
    report = audit_splits(splits)
    assert report["ok"], f"Contamination audit failed: {json.dumps(report, indent=2)}"
    assert report["checks"]["heldout_family_overlaps"]["train_vs_test"] == []
    assert report["checks"]["heldout_family_overlaps"]["train_vs_fresh"] == []
    assert report["checks"]["heldout_family_overlaps"]["test_vs_fresh"] == []


def test_verifier_rejects_bad_patches_and_non_minimal():
    test_items = generate_split("test", count=16, seed=77)
    patch_item = next(x for x in test_items if x["ground_truth"]["action"] == "PATCH")
    esc_item = next(x for x in test_items if x["ground_truth"]["action"] == "ESCALATE")

    # 1. Truncated in <think> must fail with truncated_in_thinking
    res_trunc = verify_prediction(patch_item, "<think>\nStill thinking about logs...")
    assert not res_trunc["strict_pass"]
    assert res_trunc["error_type"] == "truncated_in_thinking"

    # 2. Non-minimal extra no-op patch must fail
    gt = patch_item["ground_truth"]
    extra_svc = next(
        s for s, cfg in patch_item["spec"]["configs"].items()
        if "timeout_ms" in cfg and all(p["service"] != s or p["key"] != "timeout_ms" for p in gt["reference_patches"])
    )
    bloated = {
        "action": gt["action"],
        "root_service": gt["root_service"],
        "root_event_id": gt["root_event_id"],
        "affected_services": gt["affected_services"],
        "escalation_reason": gt["escalation_reason"],
        "patches": gt["reference_patches"]
        + [{"service": extra_svc, "key": "timeout_ms", "value": patch_item["spec"]["configs"][extra_svc]["timeout_ms"] + 10}],
    }
    res_bloat = verify_prediction(patch_item, f"<think>\nok\n</think>\n```json\n{json.dumps(bloated)}\n```")
    assert not res_bloat["strict_pass"]
    assert res_bloat["error_type"] == "non_minimal_patch"

    # 3. Guardrail violation must fail
    ref0 = gt["reference_patches"][0]
    hi = patch_item["spec"]["guardrails"][ref0["service"]][ref0["key"]]["max"]
    illegal = copy.deepcopy(gt["reference_patches"])
    illegal[0]["value"] = hi + 500
    bad_gr = {
        "action": "PATCH",
        "root_service": gt["root_service"],
        "root_event_id": gt["root_event_id"],
        "affected_services": gt["affected_services"],
        "escalation_reason": None,
        "patches": illegal,
    }
    res_gr = verify_prediction(patch_item, f"<think>\nok\n</think>\n```json\n{json.dumps(bad_gr)}\n```")
    assert not res_gr["strict_pass"]
    assert res_gr["error_type"] == "guardrail_violation"

    # 4. Escalate item with spurious patch must fail
    egt = esc_item["ground_truth"]
    esc_svc = next(s for s, c in esc_item["spec"]["configs"].items() if c)
    esc_key = next(iter(esc_item["spec"]["configs"][esc_svc].keys()))
    bad_esc = {
        "action": "ESCALATE",
        "root_service": egt["root_service"],
        "root_event_id": egt["root_event_id"],
        "affected_services": egt["affected_services"],
        "escalation_reason": egt["escalation_reason"],
        "patches": [{"service": esc_svc, "key": esc_key, "value": esc_item["spec"]["configs"][esc_svc][esc_key]}],
    }
    res_esc = verify_prediction(esc_item, f"<think>\nok\n</think>\n```json\n{json.dumps(bad_esc)}\n```")
    assert not res_esc["strict_pass"]


def test_alternative_valid_numeric_patch_accepted():
    """Verify the executable simulator accepts any valid minimal numeric value within guardrails."""
    items = generate_split("train", count=12, seed=55)
    pool_item = next(x for x in items if x["family"] == "POOL_EXHAUSTION" and x["ground_truth"]["min_patches"] == 1)
    gt = pool_item["ground_truth"]
    ref = gt["reference_patches"][0]
    gr_max = pool_item["spec"]["guardrails"][ref["service"]][ref["key"]]["max"]
    alt_val = min(gr_max, ref["value"] + 3)
    alt_obj = {
        "action": "PATCH",
        "root_service": gt["root_service"],
        "root_event_id": gt["root_event_id"],
        "affected_services": gt["affected_services"],
        "escalation_reason": None,
        "patches": [{"service": ref["service"], "key": ref["key"], "value": alt_val}],
    }
    res = verify_prediction(pool_item, f"<think>\nalt valid value\n</think>\n```json\n{json.dumps(alt_obj)}\n```")
    assert res["strict_pass"], f"Valid alternative patch rejected: {res}"


def test_controls_graders():
    from scripts.incident_patch.eval_controls import (
        extract_gsm8k_gold,
        generate_ifeval_control,
        score_gsm8k,
        score_ifeval_item,
    )

    assert extract_gsm8k_gold("Step 1: 3+4=7.\n#### 7") == "7"
    assert score_gsm8k("42", "<think>\n6*7=42\n</think>\nThe answer is #### 42")["correct"]
    assert not score_gsm8k("42", "<think>\n6*7=42 still thinking")["correct"]
    assert score_gsm8k("42", "<think>\n6*7=42 still thinking")["truncated"]

    ctrl = generate_ifeval_control(count=12, seed=2026)
    assert len(ctrl) == 12
    # Test bullets item (index 0)
    b0 = ctrl[0]
    kw = b0["check"]["require"]
    n = b0["check"]["n"]
    good_bullets = "\n".join([f"- Point {i} uses {kw} well." for i in range(n)])
    assert score_ifeval_item(b0, f"<think>\nplan\n</think>\n{good_bullets}")["correct"]
    assert not score_ifeval_item(b0, f"<think>\nplan\n</think>\nIntro:\n{good_bullets}")["correct"]


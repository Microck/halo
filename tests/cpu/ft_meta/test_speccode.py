"""CPU unit tests for SpecCode-RFC generator, sandbox verifier, zero-overlap splits, and swap pairs."""

from __future__ import annotations

import json
import random

from ft_meta.speccode import (
    build_reference_python_code,
    generate_speccode_item,
    generate_speccode_split,
    generate_speccode_swap_pairs,
    speccode_item_to_sft_row,
    verify_speccode_prediction,
)


def test_speccode_zero_overlap_and_reference_passes() -> None:
    splits = {
        "train": generate_speccode_split("train", 16, seed=101),
        "dev": generate_speccode_split("dev", 8, seed=202),
        "test": generate_speccode_split("test", 9, seed=303),
        "fresh": generate_speccode_split("fresh", 9, seed=404),
    }
    fam_sets = {k: {x["family_id"] for x in v} for k, v in splits.items()}
    path_sets = {k: {p for x in v for p in x["profile"]["schema"].keys()} for k, v in splits.items()}
    keys = list(splits.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            assert fam_sets[a].isdisjoint(fam_sets[b])
            assert path_sets[a].isdisjoint(path_sets[b])

    for name, items in splits.items():
        for it in items:
            assert len(it["tests"]) == 24
            row = speccode_item_to_sft_row(it)
            assert row["reasoning_effort"] == "low"
            res = verify_speccode_prediction(it, row["messages"][2]["content"])
            assert res["strict_pass"], f"Reference failed on {name}:{it['item_id']}: {res}"
            assert res["passed"] == 24


def test_speccode_verifier_catches_bugs_and_mutation() -> None:
    rng = random.Random(777)
    it = generate_speccode_item(rng, "dev_bug", "rfc6797_hsts", waiver_mode="override", strict_upper_open=True)
    fn = it["profile"]["fn_name"]

    # 1. Input mutation caught
    mut_code = f"```python\ndef {fn}(config, context, eval_date):\n    config['hack'] = 1\n    return {{'verdict': 'COMPLIANT', 'missing_fields': [], 'conflicting_clauses': [], 'min_cost': 0, 'patch': []}}\n```"
    r1 = verify_speccode_prediction(it, mut_code)
    assert not r1["strict_pass"]
    assert "mutated_input" in r1["failure_reason"]

    # 2. Infinite loop caught by timeout
    loop_code = f"```python\ndef {fn}(config, context, eval_date):\n    while True: pass\n```"
    r2 = verify_speccode_prediction(it, loop_code, timeout_s=0.5)
    assert not r2["strict_pass"]
    assert r2["failure_reason"] == "timeout"

    # 3. Forbidden OS call caught
    bad_io = f"```python\nimport os\ndef {fn}(config, context, eval_date):\n    os.system('echo hi')\n```"
    r3 = verify_speccode_prediction(it, bad_io)
    assert not r3["strict_pass"]
    assert r3["failure_reason"] == "forbidden_io_call"


def test_speccode_swap_pairs() -> None:
    pairs = generate_speccode_swap_pairs(seed=888, num_pairs=6)
    assert len(pairs) == 12
    for i in range(0, len(pairs), 2):
        a, b = pairs[i], pairs[i + 1]
        assert a["family_id"] == b["family_id"]
        assert a["profile"]["waiver_mode"] == "override"
        assert b["profile"]["waiver_mode"] == "additive_conflict"
        assert verify_speccode_prediction(a, f"```python\n{build_reference_python_code(a['profile'])}\n```")["strict_pass"]
        assert verify_speccode_prediction(b, f"```python\n{build_reference_python_code(b['profile'])}\n```")["strict_pass"]

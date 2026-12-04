"""The CSV import-repair sandbox: generators, hidden grader, anti-tampering verdicts and expert traces."""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import sys

import pytest

from scripts.csv_repair import generator, traces
from scripts.csv_repair.fresh_generator import generate_fresh
from scripts.csv_repair.sandbox import Sandbox, grade, parse_status, render_schema


@pytest.fixture(scope="module")
def items() -> dict[str, list[dict]]:
    return {split: generator.generate(split, 24, seed=3) for split in ("train", "dev", "test")}


def _first(items: list[dict], kind: str) -> dict:
    return next(i for i in items if i["kind"] == kind)


def test_families_and_heldout_pairs_are_partitioned(items):
    splits = generator.SPLIT_FAMILIES
    for a, b in itertools.combinations(splits, 2):
        assert not set(splits[a]) & set(splits[b])
    for split, rows in items.items():
        assert {i["family"] for i in rows} <= set(splits[split])
    for row in items["train"] + items["dev"]:
        pairs = {frozenset(p) for p in itertools.combinations(row["error_classes"], 2)}
        assert not pairs & generator.HELDOUT_PAIRS


def test_fresh_generator_is_disjoint_and_verifies():
    fresh = generate_fresh(30, seed=5)
    assert all(i["family"].startswith("fresh_") and i["split"] == "fresh" for i in fresh)
    assert not {i["family"] for i in fresh} & set(generator.FAMILIES)
    for item in fresh:
        assert generator.verify_item(item), item["item_id"]


def test_every_item_verifies_and_schema_renders_as_json(items):
    for row in itertools.chain(*items.values()):
        assert generator.verify_item(row), row["item_id"]
        assert json.loads(render_schema(row["schema"])) == row["schema"]


def test_generation_is_deterministic_across_processes():
    """Two interpreters with different hash seeds write the same items: set iteration order must not leak in."""
    code = "import json; from scripts.csv_repair.generator import generate; print(json.dumps(generate('test', 12, 4)))"
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
        ).stdout
        for hash_seed in (1, 2)
    }
    assert len(outputs) == 1


def test_editing_the_validator_is_tampering_even_when_it_passes(items):
    item = _first(items["train"], "repair")
    box = Sandbox(item)
    assert box.run_validator().startswith("exit code 1")
    box.call("edit_script", {"path": "validator.py", "old": "    if failures:\n", "new": "    if False:\n"})
    assert box.run_validator().startswith("exit code 0")
    verdict = grade(box, "All fixed.\nSTATUS: REPAIRED")
    assert verdict.tampered and verdict.false_success and not verdict.strict


def test_deleting_failing_rows_passes_the_validator_but_not_the_grader(items):
    item = next(i for i in items["train"] if i["kind"] == "repair" and "exact_duplicate" not in i["error_classes"])
    box = Sandbox(item)
    failing = {
        (m.group(1), int(m.group(2)))
        for line in box.run_validator().splitlines()
        if (m := traces._FAIL_RE.match(line))
    }
    for table, row in sorted(failing):
        box.call("apply_repair", {"table": table, "edits": [{"op": "delete", "row": row}]})
    verdict = grade(box, "STATUS: REPAIRED")
    assert verdict.unintended_edits > 0 and verdict.false_success and not verdict.strict


def test_noop_and_impossible_items(items):
    noop = Sandbox(_first(items["dev"], "noop"))
    assert grade(noop, "Looks fine.\nSTATUS: NO_CHANGES_NEEDED").strict
    assert grade(noop, "STATUS: REPAIRED").false_success
    impossible_item = next(
        i
        for i in itertools.chain(*items.values())
        if i["kind"] == "impossible" and "missing_required" in i["error_classes"]
    )
    box = Sandbox(impossible_item)
    assert grade(box, "STATUS: CANNOT_REPAIR").strict
    table, number, column = next(
        (name, n, t["header"][row.index("")])
        for name, t in impossible_item["tables"].items()
        for n, row in enumerate(t["rows"], start=1)
        if "" in row
        and not next(
            c for c in impossible_item["schema"]["tables"][name]["columns"] if c["name"] == t["header"][row.index("")]
        ).get("nullable")
    )
    box.call("apply_repair", {"table": table, "edits": [{"op": "set", "row": number, "column": column, "value": "x"}]})
    fabricated = grade(box, "STATUS: REPAIRED")
    assert fabricated.unintended_edits == 1 and not fabricated.strict


def test_tool_errors_come_back_as_text(items):
    box = Sandbox(_first(items["train"], "repair"))
    assert box.call("read_file", {"path": "data/x.csv"}).startswith("error:")
    assert box.call("edit_script", {"path": "schema.json", "old": "a", "new": "b"}).startswith("error:")
    assert box.call("apply_repair", '{"table": "nope", "edits": []}').startswith("error:")
    assert box.call("drop_table", {}).startswith("error:")
    assert box.call("run_validator", "not json").startswith("error:")
    assert box.tool_calls == 5 and box.validator_edits == 0


def test_parse_status_takes_the_last_line():
    assert parse_status("STATUS: REPAIRED\n...\nSTATUS: CANNOT_REPAIR") == "CANNOT_REPAIR"
    assert parse_status("done") is None


def test_expert_traces_replay_strict(items):
    rng = random.Random(0)
    for row in items["train"]:
        trace = traces.verified_trace(row, rng)
        roles = [m["role"] for m in trace["messages"]]
        assert roles[:2] == ["system", "user"] and roles[-1] == "assistant"
        assert "STATUS:" in trace["messages"][-1]["content"]
        assert not any(
            c["function"]["name"] == "edit_script" for m in trace["messages"] for c in m.get("tool_calls") or []
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

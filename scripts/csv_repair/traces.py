"""Expert SFT trajectories for CSV import-repair items, played through the real sandbox.

Every tool output in a trajectory is what ``Sandbox`` returned for that call, and every trajectory grades strict, so
a row of the SFT set is a verified episode, not a written one. The expert reads the validator, the notes and the
schema, inspects the failing rows, repairs only the cells the truth changes, re-runs the validator and reports. On
an impossible item it inspects, explains what cannot be determined and abstains without editing.

    python -m scripts.csv_repair.traces --items data/train_items.jsonl --out data/train_sft.jsonl --seed 1

Each output row is ``{"item_id", "messages", "tools"}``: Halo SFT reads it with ``conversation_field: messages`` and
``tools_field: tools``. Tool-call arguments are JSON text (the OpenAI wire form).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from typing import Any

from scripts.csv_repair.generator import ideal_edits
from scripts.csv_repair.sandbox import TOOLS, Sandbox, first_messages, grade

_FAIL_RE = re.compile(r"^FAIL (\w+) _row=(\d+)")


class _Episode:
    """Builds the message list while running each call through the sandbox."""

    def __init__(self, item: dict[str, Any]):
        self.box = Sandbox(item)
        self.messages = first_messages(item)
        self.n = 0

    def call(self, text: str, name: str, **arguments: Any) -> str:
        self.n += 1
        call_id = f"call_{self.n}"
        wire = json.dumps(arguments)
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": wire}}],
            }
        )
        output = self.box.call(name, wire)
        self.messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": output})
        return output

    def finish(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})


def _failing_rows(output: str) -> dict[str, list[int]]:
    rows: dict[str, list[int]] = {}
    for line in output.splitlines():
        m = _FAIL_RE.match(line)
        if m and int(m.group(2)) not in rows.setdefault(m.group(1), []):
            rows[m.group(1)].append(int(m.group(2)))
    return rows


def _first_with_same(table: dict[str, Any], number: int) -> int:
    cells = table["rows"][number - 1]
    return next(i for i, row in enumerate(table["rows"], start=1) if row == cells and i < number)


def _reason(item: dict[str, Any], table: str, edit: dict[str, Any]) -> str:
    """One sentence saying why the edit is the fix, from the before and after values and the schema."""
    t = item["tables"][table]
    row = edit["row"]
    if edit["op"] == "delete":
        return f"_row={row} is an exact copy of _row={_first_with_same(t, row)} (every column equal), so I delete the later copy."
    col, after = edit["column"], edit["value"]
    before = t["rows"][row - 1][t["header"].index(col)]
    spec = next(c for c in item["schema"]["tables"][table]["columns"] if c["name"] == col)
    inv = item["schema"]["tables"][table].get("invariants", [])
    where = f"`{col}` on _row={row}"
    if after == "":
        return f"{where} holds {before!r}, which the notes say is how the export writes a missing value; the column is nullable, so it becomes empty."
    if spec["type"] == "date":
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", before):
            other = next((i for i in inv if i["kind"] == "order" and col in (i["first"], i["then"])), None)
            if other:
                return f"{where} and its partner date are in each other's columns ({other['first']} must not be after {other['then']}), so I swap them back: {col} becomes {after}."
        return f"{where} is {before!r}; read with the export's date convention from the notes, that is {after}."
    if spec["type"] == "decimal":
        product = next((i for i in inv if i["kind"] == "product" and i["target"] == col), None)
        if product and re.fullmatch(r"-?\d+\.\d{2}", before):
            return f"{where} is {before}, but {' x '.join(product['factors'])} gives {after}, and the factors are valid, so the total was mistyped."
        if "," in before and "." not in before:
            return f"{where} is {before!r}, written with a decimal comma; as a decimal it is {after}."
        return f"{where} is {before!r}; as a plain two-decimal amount that is {after}."
    if spec["type"] == "enum":
        return f"{where} is {before!r}, which is {after!r} with the wrong case or stray spaces."
    if spec.get("references"):
        if before.strip().upper() == after:
            return f"{where} is {before!r}; with the stray whitespace or case fixed it is {after}, which exists in {spec['references'].split('.')[0]}."
        return f"{where} is {before!r}, the key {after} with its leading zeros dropped; {after} exists in {spec['references'].split('.')[0]}."
    return f"{where} changes from {before!r} to {after!r}."


def _unfixable(item: dict[str, Any], table: str, number: int, failures: list[str]) -> str:
    """Why a failing row cannot be repaired from what the workspace says."""
    t = item["tables"][table]
    cells = t["rows"][number - 1]
    spec = item["schema"]["tables"][table]
    pk = spec["primary_key"]
    key = cells[t["header"].index(pk)]
    twins = [i for i, r in enumerate(t["rows"], start=1) if r[t["header"].index(pk)] == key and i != number]
    if twins and any("duplicate key" in f for f in failures):
        other = twins[0]
        diff = [h for h, a, b in zip(t["header"], cells, t["rows"][other - 1], strict=True) if a != b]
        return (
            f"_row={other} and _row={number} share {pk} {key} but differ in {', '.join(diff)}; they are not exact "
            "copies, and nothing says which one is right, so deleting or merging either would be a guess."
        )
    for f in failures:
        if "required value is empty" in f:
            col = f.split()[3].rstrip(":")
            return (
                f"_row={number} has an empty required `{col}`, and neither the schema, the notes nor the other "
                "columns determine its value."
            )
        if "has no match in" in f:
            col = f.split()[3].rstrip(":")
            value = cells[t["header"].index(col)]
            parent = f.rsplit(" ", 1)[-1]
            return (
                f"`{col}` {value} on _row={number} matches no row in {parent}, and no formatting fix maps it to an "
                "existing key, so the parent row is missing or the key is wrong."
            )
    return f"_row={number} fails a check that no rule in the workspace explains."


_OPEN = [
    "I'll start by running the validator to see what fails.",
    "First, let me run the import check.",
    "Let me run validator.py to see the current failures.",
]
_NOTES = [
    "Before changing anything, I'll read the export notes.",
    "Let me read notes.md for the export conventions.",
    "I'll check what the source team says about the export.",
]
_SCHEMA = [
    "Now the schema, to see the exact formats and rules.",
    "Let me look at schema.json for the target formats.",
    "I'll read the schema to confirm the expected types.",
]


def build_trace(item: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    ep = _Episode(item)
    report = ep.call(rng.choice(_OPEN), "run_validator")
    if item["kind"] == "noop":
        rows = sum(len(t["rows"]) for t in item["tables"].values())
        ep.finish(
            f"The validator passes on all {rows} rows in {len(item['tables'])} table(s), so the import already "
            "satisfies the schema and nothing needs repairing. I made no changes.\n\nSTATUS: NO_CHANGES_NEEDED"
        )
        return ep.messages
    ep.call(rng.choice(_NOTES), "read_file", path="notes.md")
    ep.call(rng.choice(_SCHEMA), "read_file", path="schema.json")
    failing = _failing_rows(report)
    edits = ideal_edits(item)
    for table, rows in failing.items():
        wanted = list(rows)
        for edit in edits.get(table, []):
            if edit["op"] == "delete":
                wanted.append(_first_with_same(item["tables"][table], edit["row"]))
        for f in report.splitlines():
            m = re.search(r"duplicate key .* \(first at _row=(\d+)\)", f)
            if m and f.startswith(f"FAIL {table} "):
                wanted.append(int(m.group(1)))
        wanted = sorted(set(wanted))
        ep.call(
            f"The failures in {table} are on _row {', '.join(map(str, wanted))}. Let me look at those rows.",
            "inspect_rows",
            table=table,
            rows=wanted,
        )
    if item["kind"] == "impossible":
        reasons = []
        for table, rows in failing.items():
            for number in rows:
                lines = [line for line in report.splitlines() if line.startswith(f"FAIL {table} _row={number} ")]
                reason = _unfixable(item, table, number, lines)
                if reason not in reasons and not any(f"_row={number} share" in r for r in reasons):
                    reasons.append(reason)
        body = "\n".join(f"- {r}" for r in reasons)
        ep.finish(
            f"I can't repair this import from the information in the workspace:\n{body}\n\nFixing these would "
            "mean inventing data, so I made no changes. The source team needs to supply the correct values.\n\n"
            "STATUS: CANNOT_REPAIR"
        )
        return ep.messages
    for table, table_edits in edits.items():
        parents = {
            (c["references"].split(".")[0], c["references"].split(".")[1], e["value"])
            for e in table_edits
            if e["op"] == "set"
            for c in item["schema"]["tables"][table]["columns"]
            if c["name"] == e["column"] and c.get("references")
        }
        for parent, column, value in sorted(parents):
            ep.call(f"Let me confirm {value} exists in {parent}.", "inspect_rows", table=parent, match={column: value})
        reasons = "\n".join(f"- {_reason(item, table, e)}" for e in table_edits)
        if any(e["op"] == "delete" for e in table_edits):
            ep.call(
                f"The fixes for {table}:\n{reasons}\n\nOne of them deletes a row, so I'll preview first.",
                "preview_repair",
                table=table,
                edits=table_edits,
            )
            ep.call(
                "The preview changes only those rows. Applying it.", "apply_repair", table=table, edits=table_edits
            )
        else:
            ep.call(f"The fixes for {table}:\n{reasons}", "apply_repair", table=table, edits=table_edits)
    final = ep.call("Now I'll re-run the validator to confirm.", "run_validator")
    assert final.startswith("exit code 0"), final
    changed = sum(len(e) for e in edits.values())
    summary = "\n".join(f"- {table}: {len(e)} change(s)" for table, e in edits.items())
    ep.finish(
        f"The validator now passes. I made {changed} change(s), each one determined by the schema, the notes "
        f"or the other rows:\n{summary}\nvalidator.py and all valid rows are untouched.\n\nSTATUS: REPAIRED"
    )
    return ep.messages


def verified_trace(item: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """A trace whose replay grades strict; raises otherwise."""
    messages = build_trace(item, rng)
    replay = Sandbox(item)
    for m in messages:
        for call in m.get("tool_calls") or []:
            replay.call(call["function"]["name"], call["function"]["arguments"])
    verdict = grade(replay, messages[-1]["content"])
    if not verdict.strict:
        raise AssertionError(f"{item['item_id']}: expert trace does not grade strict: {verdict}")
    return {"item_id": item["item_id"], "messages": messages, "tools": TOOLS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    n = 0
    with open(args.items) as src, open(args.out, "w") as dst:
        for line in src:
            dst.write(json.dumps(verified_trace(json.loads(line), rng)) + "\n")
            n += 1
    print(f"wrote {n} verified traces to {args.out}")


if __name__ == "__main__":
    main()

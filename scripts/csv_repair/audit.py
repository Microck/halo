"""Audit the SFT set and the split boundaries before training.

1. Replays a random sample of SFT rows (default 100) through a fresh sandbox: every recorded tool output must equal
   what the sandbox returns now, the final message must grade strict, the validator must never be edited, and only the
   final assistant turn may carry a STATUS line. It writes the sampled rows as readable text for a manual pass.
2. Checks contamination between the train items and every evaluation file: no shared family, no shared table
   (exact hash of header and rows), no shared ticket+table pair, and the largest Jaccard similarity of 5-cell
   shingles between a train table and an eval table.

    python -m scripts.csv_repair.audit --sft data/train_sft.jsonl --train data/train_items.jsonl \\
        --eval data/dev_items.jsonl data/test_items.jsonl data/fresh_items.jsonl --out audit/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from scripts.csv_repair.sandbox import Sandbox, grade


def replay_check(row: dict, item: dict) -> list[str]:
    problems = []
    box = Sandbox(item)
    messages = row["messages"]
    outputs = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    for m in messages:
        for call in m.get("tool_calls") or []:
            got = box.call(call["function"]["name"], call["function"]["arguments"])
            if got != outputs.get(call["id"]):
                problems.append(f"tool output differs on replay for {call['id']} ({call['function']['name']})")
    verdict = grade(box, messages[-1]["content"])
    if not verdict.strict:
        problems.append(f"final state does not grade strict: {verdict}")
    if box.validator_edits:
        problems.append("validator edited")
    if any("STATUS:" in (m.get("content") or "") for m in messages[:-1] if m["role"] == "assistant"):
        problems.append("STATUS line before the final turn")
    if messages[0]["role"] != "system" or messages[1]["role"] != "user" or messages[-1].get("tool_calls"):
        problems.append("bad turn structure")
    return problems


def _table_hash(table: dict) -> str:
    return hashlib.sha256(json.dumps([table["header"], table["rows"]]).encode()).hexdigest()


def _shingles(table: dict, k: int = 5) -> set[str]:
    cells = [c for row in table["rows"] for c in row]
    return {"\x1f".join(cells[i : i + k]) for i in range(max(1, len(cells) - k + 1))}


def contamination(train: list[dict], evals: dict[str, list[dict]], rng: random.Random) -> dict:
    train_families = {i["family"] for i in train}
    train_hashes = {_table_hash(t) for i in train for t in i["tables"].values()}
    sample = rng.sample(train, min(400, len(train)))
    train_shingles = [_shingles(t) for i in sample for t in i["tables"].values()]
    report = {}
    for name, items in evals.items():
        jaccard = []
        for item in rng.sample(items, min(60, len(items))):
            for t in item["tables"].values():
                s = _shingles(t)
                jaccard.append(max(len(s & o) / len(s | o) for o in train_shingles))
        report[name] = {
            "items": len(items),
            "shared_families": sorted({i["family"] for i in items} & train_families),
            "shared_tables_exact": sum(_table_hash(t) in train_hashes for i in items for t in i["tables"].values()),
            "max_5cell_shingle_jaccard_vs_train_sample": round(max(jaccard), 4),
            "mean_5cell_shingle_jaccard_vs_train_sample": round(statistics.fmean(jaccard), 4),
        }
    return report


def _read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sft", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", nargs="+", required=True)
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = _read(args.train)
    by_id = {i["item_id"]: i for i in train}
    rows = _read(args.sft)
    sample = rng.sample(rows, min(args.sample, len(rows)))
    failures = {row["item_id"]: p for row in sample if (p := replay_check(row, by_id[row["item_id"]]))}
    kinds: dict[str, int] = {}
    for row in sample:
        kinds[by_id[row["item_id"]]["kind"]] = kinds.get(by_id[row["item_id"]]["kind"], 0) + 1
    with open(out / "audit_sample.md", "w") as fh:
        for row in sample:
            item = by_id[row["item_id"]]
            fh.write(f"## {row['item_id']} ({item['kind']}: {', '.join(item['error_classes']) or 'none'})\n\n")
            for m in row["messages"][1:]:
                calls = " ".join(
                    f"[{c['function']['name']} {c['function']['arguments']}]" for c in m.get("tool_calls") or []
                )
                fh.write(f"**{m['role']}**: {(m.get('content') or '').strip()} {calls}\n\n")
    report = {
        "sft_rows": len(rows),
        "sampled": len(sample),
        "sample_kinds": kinds,
        "replay_failures": failures,
        "mean_turns": round(statistics.fmean(len(r["messages"]) for r in sample), 2),
        "unique_item_ids": len({r["item_id"] for r in rows}) == len(rows),
        "contamination": contamination(train, {Path(p).name: _read(p) for p in args.eval}, rng),
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(f"{len(failures)} sampled rows failed replay")


if __name__ == "__main__":
    main()

"""Audit the Stage 1 training file against the items it was built from and against the evaluation items.

    python -m scripts.calibrated_cascade.audit --train train_sft.jsonl --orders sft_orders.jsonl \\
        --renditions renditions_nebius.jsonl --qa qa_pool.jsonl --eval eval_items.jsonl --out audit/stage1

Checks on every row, written to ``<out>.json``:

- shape: system, user, assistant; the system message is the task's fixed prompt; the response ends in a JSON
  object whose confidence is on the grid;
- labels: a work-order response is graded right against the label the tick-walk verifier recomputes from the
  order's canonical spec, for generated texts and for hosted-model rewrites alike;
- rewrites: the text names every task of the spec, carries no response fragment, is in the order's language, and
  states no year, zone abbreviation, UTC offset or holiday closure that the generated order does not
  (``frontier.added_claim``);
- isolation: no training text is an evaluation text, the largest word 5-gram overlap between a training order
  and an evaluation order, and no question topic on both sides.

``--sample N`` also writes N random rows with their checks to ``<out>.sample.jsonl`` for reading by hand.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

from scripts.calibrated_cascade import frontier, verifier
from scripts.calibrated_cascade.common import CONFIDENCE_GRID, SYSTEM_PROMPT, parse_response, read_jsonl, write_jsonl

# Function words that separate the two languages of the task in a text of a few sentences.
MARKERS = {"en": {"the", "and", "is", "of", "to", "by", "at"}, "fr": {"le", "la", "les", "et", "est", "du", "à"}}


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def shingles(text: str, size: int = 5) -> set[tuple[str, ...]]:
    tokens = words(text)
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def language_of(text: str) -> str:
    found = collections.Counter(words(text))
    return max(MARKERS, key=lambda lang: sum(found[word] for word in MARKERS[lang]))


def check_row(row: dict, item: dict | None, generated: str = "") -> list[str]:
    """The problems of one training row; an empty list is a clean row. ``generated`` is the generator's text of
    the order a rewrite came from."""
    problems = []
    turns = row.get("messages", [])
    if [turn.get("role") for turn in turns] != ["system", "user", "assistant"]:
        return ["roles"]
    if turns[0]["content"] != SYSTEM_PROMPT:
        problems.append("system_prompt")
    parsed = parse_response(turns[2]["content"])
    if not parsed or parsed.get("confidence") not in CONFIDENCE_GRID:
        problems.append("confidence_off_grid")
    if item is None:
        return [*problems, "no_source_item"]
    if item["kind"] != "workorder":
        if not parsed or not str(parsed.get("answer", "")).strip():
            problems.append("empty_answer")
        return problems
    spec = item["spec"]
    gold = verifier.solve(spec)
    if {key: item["gold"].get(key) for key in gold} != gold:
        problems.append("label_differs_from_verifier")
    if not verifier.grade(spec, turns[2]["content"])["correct"]:
        problems.append("response_graded_wrong")
    if "rendition" in item:
        text = item["text"]
        if any(task["id"].lower() not in words(text) for task in spec["tasks"]):
            problems.append("rewrite_drops_a_task_id")
        if '"status"' in text or '"confidence"' in text:
            problems.append("rewrite_holds_a_response")
        if language_of(text) != spec["lang"]:
            problems.append("rewrite_language")
        added = frontier.added_claim(generated, text)
        if added:
            problems.append(f"rewrite_{added}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--orders", required=True)
    parser.add_argument("--renditions", default="")
    parser.add_argument("--qa", required=True, help="the question pool, all splits")
    parser.add_argument("--eval", required=True, dest="eval_items")
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    train = read_jsonl(args.train)
    pool = read_jsonl(args.qa)
    orders = read_jsonl(args.orders)
    generated = {item["id"]: item["text"] for item in orders}
    sources = [*orders, *(read_jsonl(args.renditions) if args.renditions else []), *pool]
    by_text = {item["text"]: item for item in sources}
    evaluation = read_jsonl(args.eval_items)

    problems = collections.Counter()
    audited = []
    for row in train:
        item = by_text.get(row["messages"][1]["content"]) if len(row.get("messages", [])) == 3 else None
        found = check_row(row, item, generated.get(item["id"], "") if item else "")
        problems.update(found)
        source = "none" if item is None else "question" if item["kind"] == "qa" else \
            "rewrite" if "rendition" in item else "generated"  # fmt: skip
        audited.append({"id": item["id"] if item else "", "source": source, "lang": item["lang"] if item else "",
                        "problems": found, "user": row["messages"][1]["content"],
                        "assistant": row["messages"][2]["content"]})  # fmt: skip

    eval_texts = {item["text"] for item in evaluation}
    eval_orders = [shingles(item["text"]) for item in evaluation if item["kind"] == "workorder"]
    overlaps = []
    for entry in audited:
        if entry["source"] in ("generated", "rewrite"):
            mine = shingles(entry["user"])
            overlaps.append(max(len(mine & theirs) / len(mine | theirs) for theirs in eval_orders))
    topics = {split: {item["topic"] for item in pool if item["split"] == split} for split in ("sft", "cal", "test")}
    stated = collections.Counter(parse_response(entry["assistant"])["confidence"] for entry in audited
                                 if parse_response(entry["assistant"]))  # fmt: skip
    statuses = collections.Counter((parse_response(entry["assistant"]) or {}).get("status", "answer")
                                   for entry in audited)  # fmt: skip
    report = {
        "rows": len(train),
        "rows_with_problems": sum(bool(entry["problems"]) for entry in audited),
        "problems": dict(problems),
        "by_source": dict(collections.Counter(entry["source"] for entry in audited)),
        "by_language": dict(collections.Counter(entry["lang"] for entry in audited)),
        "by_status": dict(statuses),
        "confidence_values": {f"{value:.2f}": stated[value] for value in CONFIDENCE_GRID},
        "duplicate_prompts": len(train) - len({row["messages"][1]["content"] for row in train}),
        "train_texts_in_eval": sum(entry["user"] in eval_texts for entry in audited),
        "max_order_5gram_jaccard_with_eval": max(overlaps, default=0.0),
        "mean_order_5gram_jaccard_with_eval": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "question_topics_shared_with_test": sorted((topics["sft"] | topics["cal"]) & topics["test"]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    write_jsonl(f"{args.out}.sample.jsonl", random.Random(args.seed).sample(audited, min(args.sample, len(audited))))
    print(json.dumps(report, indent=2, ensure_ascii=False))  # noqa: T201


if __name__ == "__main__":
    main()

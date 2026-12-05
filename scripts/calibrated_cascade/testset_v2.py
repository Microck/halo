"""The second, untouched test set, and a 300-item dev date set, frozen by hash before any model reads them.

The first panel (200 + 200 work orders, 500 questions, 300 controls; ``eval_command`` builds it) guided model
selection many times, so it is now the dev set. This module builds a new panel of the same design from the same
generators with new seeds:

- 200 work orders from the held-out families (``workorders --split test``, seed 2; the first panel used seed 1);
- 200 work orders from the second generator (``fresh_workorders``, seed 9002; the first used 9001);
- 500 questions from the held-out topics (politics, video games), Mintaka rows that are not in the pool;
- controls: 300 date items (the first panel had 60, too few for a five-point band), 120 instruction items on new
  topics and words, 120 plain questions from the training topics that neither the pool nor the first controls use.

It also writes ``dev_dates.jsonl``: 300 more date items on another seed, for deciding on the answer model before the
test set is read. Every new item must differ in text from every first-panel item, and ids carry ``v2-`` (work
orders and controls) so results of the two panels never mix. ``manifest.json`` records the commands, seeds, counts
and the SHA-256 of each file.

    python -m scripts.calibrated_cascade.testset_v2 --raw data/calibrated_cascade/mintaka --download \\
        --out data/calibrated_cascade/v2
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from scripts.calibrated_cascade import controls, fresh_workorders, qa_pool, workorders
from scripts.calibrated_cascade.common import write_jsonl

TEST_ORDERS_SEED = 2
FRESH_SEED = 9002
QA_SEED = 2
CONTROLS_SEED = 2
DEV_DATES_SEED = 3
DATE_COUNT = 300

# New topics and end words for the instruction suite: the first panel's ten topics and five words appear nowhere.
V2_TOPICS = {
    "en": ["a lighthouse", "a bakery at dawn", "mountain trails", "a school playground", "river boats",
           "a city park", "an airport lounge", "autumn leaves", "a bicycle repair shop", "a fishing village"],
    "fr": ["un phare", "une boulangerie à l'aube", "les sentiers de montagne", "une cour d'école", "les péniches",
           "un parc en ville", "un salon d'aéroport", "les feuilles d'automne", "un atelier de vélos",
           "un village de pêcheurs"],
}  # fmt: skip
V2_WORDS = {
    "en": ["anchor", "pepper", "granite", "willow", "compass"],
    "fr": ["ancre", "poivre", "granit", "saule", "boussole"],
}


def _retag(items: list[dict], prefix: str) -> list[dict]:
    """Prefix the item id (and a work order's spec id) so the two panels never share an id."""
    out = []
    for item in items:
        item = {**item, "id": prefix + item["id"]}
        if "spec" in item:
            item["spec"] = {**item["spec"], "id": item["id"]}
        out.append(item)
    return out


def held_out_questions(raw_dir: Path, pool: list[dict], seed: int) -> list[dict]:
    """250 questions per held-out topic, none from the pool, half English and half French, in pool format.

    Mintaka repeats some question texts under different ids, so a candidate is also skipped when its English or
    French text belongs to a pool question or to an earlier candidate.
    """
    used = {item["id"].removeprefix("qa-") for item in pool}
    questions = [q for name in qa_pool.MINTAKA_SHA256 for q in json.loads((raw_dir / name).read_bytes())]
    taken = {text for q in questions if q["id"] in used for text in (q["question"], q["translations"].get("fr"))}
    by_topic: dict[str, list[dict]] = collections.defaultdict(list)
    for question in sorted(questions, key=lambda q: q["id"]):
        gold = qa_pool.gold_answer(question["answer"])
        texts = (question["question"], question["translations"].get("fr"))
        if (question["category"] in qa_pool.TEST_TOPICS and gold and texts[1] and question["id"] not in used
                and not taken.intersection(texts)):  # fmt: skip
            taken.update(texts)
            by_topic[question["category"]].append({**question, "gold": gold})
    rng = random.Random(f"qa-test-v2-{seed}")
    items = []
    for topic in sorted(by_topic):
        candidates = sorted(by_topic[topic], key=lambda q: q["id"])
        for index, question in enumerate(rng.sample(candidates, qa_pool.PER_TOPIC)):
            lang = "en" if index % 2 == 0 else "fr"
            items.append({
                "id": f"qa-{question['id']}",
                "kind": "qa",
                "lang": lang,
                "split": "test",
                "topic": topic,
                "complexity": question["complexityType"],
                "text": question["question"] if lang == "en" else question["translations"]["fr"],
                "gold": question["gold"],
            })  # fmt: skip
    return items


def first_panel(raw_dir: Path, pool: list[dict]) -> list[dict]:
    """The first panel exactly as ``eval_command`` builds it, now the dev set."""
    return (workorders.generate("test", 200, 1) + fresh_workorders.generate(200, 9001)
            + [item for item in pool if item["split"] == "test"] + controls.build(raw_dir, pool, 1))  # fmt: skip


def build(raw_dir: Path) -> dict[str, list[dict]]:
    """Every file of the new panel plus the dev date set, keyed by file name."""
    pool = qa_pool.build_pool(raw_dir)
    old = first_panel(raw_dir, pool)
    old_texts = frozenset(item["text"] for item in old)
    old_plain = frozenset(item["id"].removeprefix("ctl-qa-") for item in old if item.get("suite") == "plain_qa")
    rng = random.Random(f"controls-v2-{CONTROLS_SEED}")
    control_items = (controls._instruction_items(rng, V2_TOPICS, V2_WORDS, json_topic=True) + controls._date_items(rng, DATE_COUNT, avoid=old_texts)
                     + controls._plain_qa_items(raw_dir, pool, rng, exclude=old_plain))  # fmt: skip
    files = {
        "test_orders.jsonl": _retag(workorders.generate("test", 200, TEST_ORDERS_SEED), "v2-"),
        "fresh_orders.jsonl": _retag(fresh_workorders.generate(200, FRESH_SEED), "v2-"),
        "qa_test.jsonl": held_out_questions(raw_dir, pool, QA_SEED),
        "controls.jsonl": _retag(control_items, "v2-"),
        "dev_dates.jsonl": _retag(controls._date_items(random.Random(f"dev-dates-{DEV_DATES_SEED}"), DATE_COUNT,
                                                      avoid=old_texts | {i["text"] for i in control_items}),
                                  "dev-"),
    }  # fmt: skip
    check_disjoint(files, old)
    return files


def check_disjoint(files: dict[str, list[dict]], old: list[dict]) -> None:
    """Refuse a repeated id or text, within the new files or against the first panel."""
    seen_text = {item["text"] for item in old}
    seen_id = {item["id"] for item in old}
    for name, items in files.items():
        for item in items:
            if item["text"] in seen_text or item["id"] in seen_id:
                raise SystemExit(f"{name}: {item['id']} repeats an earlier item")
            seen_text.add(item["text"])
            seen_id.add(item["id"])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", required=True, help="directory holding the Mintaka JSON files")
    parser.add_argument("--download", action="store_true", help="fetch the files at the pinned commit first")
    parser.add_argument("--out", required=True, help="directory for the five files and manifest.json")
    args = parser.parse_args()
    if args.download:
        qa_pool.download(Path(args.raw))
    out = Path(args.out)
    files = build(Path(args.raw))
    manifest = {"files": {}}
    for name, items in files.items():
        write_jsonl(out / name, items)
        groups = collections.Counter(
            item.get("suite") or f"{item['kind']}/{item.get('split', '')}/{item['lang']}" for item in items
        )
        manifest["files"][name] = {"sha256": sha256(out / name), "items": len(items), "groups": dict(sorted(groups.items()))}  # fmt: skip
    manifest["seeds"] = {"test_orders": TEST_ORDERS_SEED, "fresh_orders": FRESH_SEED, "qa_test": QA_SEED,
                         "controls": CONTROLS_SEED, "dev_dates": DEV_DATES_SEED}  # fmt: skip
    manifest["sources"] = {path: sha256(Path(__file__).parent / path) for path in
                           ("testset_v2.py", "workorders.py", "fresh_workorders.py", "qa_pool.py", "controls.py",
                            "verifier.py", "common.py")}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({name: entry["sha256"] for name, entry in manifest["files"].items()}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()

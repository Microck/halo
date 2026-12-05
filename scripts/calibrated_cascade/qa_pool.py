"""A 2,000-prompt EN/FR question pool with checkable answers, split by topic cluster.

Source: Mintaka (Sen, Aji and Saffari, 2022), CC-BY-4.0, https://github.com/amazon-science/mintaka at commit
``b6146ffb41562803c45df3c028b4cdad8c09dd4d``. Its questions are multi-step (comparative, superlative, multi-hop,
count, ...) and come with a professional French translation, Wikidata answer labels in both languages, and one
of eight topics. The pool keeps questions with one entity, number or yes/no answer, 250 per topic, half asked in
English and half in French.

Topics are the clusters: ``politics`` and ``videogames`` are held out whole as the test set the cascade is measured
on; the other six supply the Stage 1 rows (``sft``), the Stage 2 prompts (``cal``) and the pilot items (``dev``).

    python -m scripts.calibrated_cascade.qa_pool --raw raw/mintaka --download --out data/qa_pool.jsonl
    python -m scripts.calibrated_cascade.qa_pool --raw raw/mintaka --split test --out data/qa_test.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

from scripts.calibrated_cascade.common import confidence_of, parse_response, write_jsonl

MINTAKA_COMMIT = "b6146ffb41562803c45df3c028b4cdad8c09dd4d"
MINTAKA_URL = f"https://raw.githubusercontent.com/amazon-science/mintaka/{MINTAKA_COMMIT}/data/"
MINTAKA_SHA256 = {
    "mintaka_train.json": "c417cdb0631ae075ff366ec814a7c09bf8542c3aeb0d2a5483e33c7a50f1dff7",
    "mintaka_dev.json": "2970c155e656d3d869afa79137c67ba7b6c07ec17c40cdd0ffc4eacf00488148",
    "mintaka_test.json": "d2c94a7363d6374c67dacec3bd0ff26ab47c974d9fc5d85de91b555a89163221",
}
TEST_TOPICS = ("politics", "videogames")
PER_TOPIC = 250
# Per training topic: Stage 1 rows, Stage 2 prompts, pilot items.
TRAIN_TOPIC_SPLIT = (("sft", 100), ("cal", 130), ("dev", 20))

_ARTICLES = {"the", "a", "an", "le", "la", "les", "l", "un", "une"}
_YES = {"yes", "oui", "true", "vrai"}
_NO = {"no", "non", "false", "faux"}


def normalize(text: str) -> list[str]:
    """Lowercase tokens without accents, punctuation or a leading article."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    tokens = re.sub(r"[^a-z0-9]+", " ", plain).split()
    while tokens and tokens[0] in _ARTICLES:
        tokens = tokens[1:]
    return tokens


def answer_matches(gold: dict, answer: object) -> bool:
    """Whether a model's short answer equals the gold answer of a pool item."""
    if answer is None:
        return False
    if gold["type"] == "boolean":
        tokens = set(normalize(answer))
        said_yes, said_no = bool(tokens & _YES), bool(tokens & _NO)
        return said_yes != said_no and said_yes == gold["value"]
    if gold["type"] == "numerical":
        number = re.search(r"-?\d+(?:\.\d+)?", str(answer).replace(",", "").replace(" ", ""))
        return number is not None and float(number.group()) == float(gold["value"])
    tokens = normalize(answer)
    for alias in gold["aliases"]:
        wanted = normalize(alias)
        if not wanted or len(tokens) > len(wanted) + 3:
            continue
        # The alias as a contiguous run inside a short answer ("Tom Cruise (actor)") passes; a longer sentence
        # that merely mentions it does not.
        if any(tokens[i : i + len(wanted)] == wanted for i in range(len(tokens) - len(wanted) + 1)):
            return True
    return False


def grade(item: dict, response: str) -> dict:
    """Score one response to a pool question."""
    parsed = parse_response(response)
    return {
        "parsed": parsed is not None,
        "correct": answer_matches(item["gold"], (parsed or {}).get("answer")),
        "confidence": confidence_of(parsed),
    }


def gold_answer(answer: dict) -> dict | None:
    values = answer.get("answer")
    if not isinstance(values, list) or len(values) != 1:
        return None
    kind, value = answer["answerType"], values[0]
    if kind == "boolean":
        return {"type": "boolean", "value": bool(value)}
    if kind == "numerical" and isinstance(value, (int, float)):
        return {"type": "numerical", "value": value}
    if kind == "entity":
        labels = value.get("label") or {}
        aliases = [text for text in (labels.get("en"), labels.get("fr"), answer.get("mention")) if text]
        # Both languages must have a label, so a French answer to a French question can match.
        if labels.get("en") and labels.get("fr"):
            return {"type": "entity", "aliases": sorted(set(aliases))}
    return None


def download(raw_dir: Path) -> None:
    """Fetch the three Mintaka files at the pinned commit."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in MINTAKA_SHA256:
        if not (raw_dir / name).exists():
            urllib.request.urlretrieve(MINTAKA_URL + name, raw_dir / name)  # noqa: S310 - fixed https URL


def build_pool(raw_dir: Path, seed: int = 1) -> list[dict]:
    """The pool, identical for identical inputs. Refuses source files that are not the pinned ones."""
    questions = []
    for name, digest in MINTAKA_SHA256.items():
        payload = (raw_dir / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise SystemExit(f"{name} is not the pinned Mintaka file")
        questions.extend(json.loads(payload))

    by_topic: dict[str, list[dict]] = {}
    for question in sorted(questions, key=lambda q: q["id"]):
        gold = gold_answer(question["answer"])
        if gold and question["translations"].get("fr"):
            by_topic.setdefault(question["category"], []).append({**question, "gold": gold})

    rng = random.Random(f"qa-pool-{seed}")
    pool = []
    for topic in sorted(by_topic):
        picked = rng.sample(by_topic[topic], PER_TOPIC)
        if topic in TEST_TOPICS:
            splits = ["test"] * PER_TOPIC
        else:
            splits = [split for split, count in TRAIN_TOPIC_SPLIT for _ in range(count)]
        for index, (question, split) in enumerate(zip(picked, splits, strict=True)):
            lang = "en" if index % 2 == 0 else "fr"
            pool.append({
                "id": f"qa-{question['id']}",
                "kind": "qa",
                "lang": lang,
                "split": split,
                "topic": topic,
                "complexity": question["complexityType"],
                "text": question["question"] if lang == "en" else question["translations"]["fr"],
                "gold": question["gold"],
            })  # fmt: skip
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", required=True, help="directory holding the Mintaka JSON files")
    parser.add_argument("--download", action="store_true", help="fetch the files at the pinned commit first")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split", choices=("sft", "cal", "dev", "test"), help="write this split only")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.download:
        download(Path(args.raw))
    pool = build_pool(Path(args.raw), args.seed)
    write_jsonl(args.out, [item for item in pool if args.split in (None, item["split"])])


if __name__ == "__main__":
    main()

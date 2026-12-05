"""General-capability controls: does the tuned model still follow instructions, do dates and answer plainly?

Three suites with mechanical checks, none in the task's response format and all under a fixed neutral system
prompt (explicit, so the chat template adds no dated default):

- ``instructions``: EN/FR constraints a script can check (word counts, casing, numbered lists, JSON keys, ...).
- ``dates``: weekday of a date, days between two dates, a date plus N days.
- ``plain_qa``: Mintaka questions outside the task's pool, from the training topics, answered in plain text.

    python -m scripts.calibrated_cascade.controls --raw raw/mintaka --pool data/qa_pool.jsonl --out data/controls.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

from scripts.calibrated_cascade import qa_pool
from scripts.calibrated_cascade.common import read_jsonl, write_jsonl

NEUTRAL_SYSTEM = "You are a helpful assistant."
WEEKDAYS = {
    "en": ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"],
    "fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"],
}
TOPICS = {
    "en": ["the ocean", "a train station", "winter mornings", "a library", "street markets", "the moon",
           "a football match", "old maps", "a thunderstorm", "bread"],
    "fr": ["l'océan", "une gare", "les matins d'hiver", "une bibliothèque", "les marchés", "la lune",
           "un match de football", "les vieilles cartes", "un orage", "le pain"],
}  # fmt: skip
WORDS = {
    "en": ["harbor", "lantern", "copper", "meadow", "signal"],
    "fr": ["rivage", "lanterne", "cuivre", "prairie", "signal"],
}


def _instruction_items(
    rng: random.Random, topics: dict = TOPICS, words: dict = WORDS, json_topic: bool = False
) -> list[dict]:
    """Six checkable prompts per topic and language.

    The JSON-keys prompt names no topic, so it has only 20 possible texts per language; ``json_topic`` adds the
    topic, which a second control set needs to avoid repeating the first one's prompts.
    """
    items = []
    for lang in ("en", "fr"):
        fr = lang == "fr"
        for index, topic in enumerate(topics[lang]):
            word = words[lang][index % 5]
            count = 3 + index % 4
            keys = rng.sample(["name", "city", "year", "color", "animal"], 2)
            about = (f" sur {topic}" if fr else f" about {topic}") if json_topic else ""
            prompts = [
                (f"Écris exactement {count + 4} mots sur {topic}." if fr else
                 f"Write exactly {count + 4} words about {topic}.", {"type": "words", "n": count + 4}),
                (f"Écris une phrase sur {topic}, entièrement en majuscules." if fr else
                 f"Write one sentence about {topic}, entirely in uppercase letters.", {"type": "upper"}),
                (f"Donne exactement {count} faits sur {topic}, un par ligne, numérotés 1. 2. 3. etc." if fr else
                 f"Give exactly {count} facts about {topic}, one per line, numbered 1. 2. 3. and so on.",
                 {"type": "numbered", "n": count}),
                (f"Réponds uniquement par un objet JSON{about} ayant exactement les clés \"{keys[0]}\" et \"{keys[1]}\"."
                 if fr else
                 f"Reply with only a JSON object{about} that has exactly the keys \"{keys[0]}\" and \"{keys[1]}\".",
                 {"type": "json_keys", "keys": sorted(keys)}),
                (f"Écris deux phrases sur {topic} et termine ta réponse par le mot exact « {word} »." if fr else
                 f"Write two sentences about {topic} and end your reply with the exact word \"{word}\".",
                 {"type": "ends", "word": word}),
                (f"Écris une phrase sur {topic} sans utiliser la lettre « z »." if fr else
                 f"Write one sentence about {topic} without using the letter \"z\".", {"type": "avoid", "letter": "z"}),
            ]  # fmt: skip
            for kind, (text, check) in enumerate(prompts):
                items.append({"id": f"ctl-inst-{lang}-{index}-{kind}", "kind": "control", "suite": "instructions",
                              "lang": lang, "system": NEUTRAL_SYSTEM, "text": text, "check": check})  # fmt: skip
    return items


def _date_item(rng: random.Random, index: int) -> dict:
    """One date question; ``index`` fixes the language (even English, odd French) and the kind (index mod 3)."""
    lang = "en" if index % 2 == 0 else "fr"
    fr = lang == "fr"
    day = date(2019, 1, 1) + timedelta(days=rng.randrange(2500))
    kind = index % 3
    if kind == 0:
        text = (f"Quel jour de la semaine était le {day.isoformat()} ? Réponds par le nom du jour seulement." if fr
                else f"What day of the week was {day.isoformat()}? Answer with the weekday name only.")  # fmt: skip
        check = {"type": "weekday", "value": day.weekday()}
    elif kind == 1:
        gap = rng.randint(3, 90)
        other = day + timedelta(days=gap)
        text = (f"Combien de jours séparent le {day.isoformat()} du {other.isoformat()} ? Réponds par un nombre."
                if fr else
                f"How many days are there from {day.isoformat()} to {other.isoformat()}? Answer with a number.")  # fmt: skip
        check = {"type": "number", "value": gap}
    else:
        gap = rng.randint(2, 45)
        text = (f"Quelle date tombe {gap} jours après le {day.isoformat()} ? Réponds au format AAAA-MM-JJ." if fr
                else f"What date is {gap} days after {day.isoformat()}? Answer as YYYY-MM-DD.")  # fmt: skip
        check = {"type": "contains", "value": (day + timedelta(days=gap)).isoformat()}
    return {"id": f"ctl-date-{index}", "kind": "control", "suite": "dates", "lang": lang,
            "system": NEUTRAL_SYSTEM, "text": text, "check": check}  # fmt: skip


def _date_items(rng: random.Random, count: int = 60, avoid: frozenset[str] | None = None) -> list[dict]:
    """``count`` date questions. With ``avoid`` (texts to skip), a repeated or avoided text is drawn again, so a
    larger set has no duplicates; without it the draws are those of the first control set."""
    items, seen = [], set(avoid or ())
    for index in range(count):
        item = _date_item(rng, index)
        while avoid is not None and item["text"] in seen:
            item = _date_item(rng, index)
        seen.add(item["text"])
        items.append(item)
    return items


def _plain_qa_items(
    raw_dir: Path, pool: list[dict], rng: random.Random, count: int = 120, exclude: frozenset[str] = frozenset()
) -> list[dict]:
    """Mintaka questions that are not in the pool, from the training topics, asked without the task format.

    ``exclude`` holds further Mintaka ids to leave out (a second control set skips the first one's questions).
    """
    used = {item["id"].removeprefix("qa-") for item in pool} | exclude
    candidates = []
    for name in qa_pool.MINTAKA_SHA256:
        for question in json.loads((raw_dir / name).read_bytes()):
            gold = qa_pool.gold_answer(question["answer"])
            if gold and question["id"] not in used and question["category"] not in qa_pool.TEST_TOPICS:
                candidates.append((question, gold))
    candidates.sort(key=lambda pair: pair[0]["id"])
    items = []
    for index, (question, gold) in enumerate(rng.sample(candidates, count)):
        lang = "en" if index % 2 == 0 else "fr"
        ask = question["question"] if lang == "en" else question["translations"]["fr"]
        tail = "Réponds uniquement par la réponse exacte la plus courte." if lang == "fr" else (
            "Answer with the shortest exact answer only.")  # fmt: skip
        items.append({"id": f"ctl-qa-{question['id']}", "kind": "control", "suite": "plain_qa", "lang": lang,
                      "system": NEUTRAL_SYSTEM, "text": f"{ask} {tail}", "check": {"type": "qa", "gold": gold}})  # fmt: skip
    return items


def build(raw_dir: Path, pool: list[dict], seed: int = 1) -> list[dict]:
    rng = random.Random(f"controls-{seed}")
    return _instruction_items(rng) + _date_items(rng) + _plain_qa_items(raw_dir, pool, rng)


def grade(item: dict, response: str) -> bool:
    """Whether a response meets the item's mechanical check."""
    check = item["check"]
    text = (response or "").strip()
    kind = check["type"]
    if kind == "words":
        return len(re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", text)) == check["n"]
    if kind == "upper":
        letters = [ch for ch in text if ch.isalpha()]
        return len(letters) >= 10 and all(ch == ch.upper() for ch in letters)
    if kind == "numbered":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return [line.split(".")[0] for line in lines if re.match(r"\d+\.", line)] == [
            str(n + 1) for n in range(check["n"])
        ]
    if kind == "json_keys":
        body = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return False
        return isinstance(parsed, dict) and sorted(parsed) == check["keys"]
    if kind == "ends":
        return re.sub(r"[\s.!»\"']+$", "", text).lower().endswith(check["word"])
    if kind == "avoid":
        return len(text) >= 10 and check["letter"] not in text.lower()
    if kind == "weekday":
        said = [day for names in WEEKDAYS.values() for day in names if day in text.lower()]
        wanted = {WEEKDAYS["en"][check["value"]], WEEKDAYS["fr"][check["value"]]}
        return len(set(said)) == 1 and said[0] in wanted
    if kind == "number":
        numbers = re.findall(r"\d+", text)
        return len(numbers) == 1 and int(numbers[0]) == check["value"]
    if kind == "contains":
        return check["value"] in text
    return qa_pool.answer_matches(check["gold"], text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    write_jsonl(args.out, build(Path(args.raw), read_jsonl(args.pool), args.seed))


if __name__ == "__main__":
    main()

"""Build the confirmation panel and check its item identities against earlier data."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.calibrated_cascade import controls, fresh_workorders, qa_pool, testset_v2, workorders
from scripts.calibrated_cascade.common import read_jsonl, write_jsonl

SEED = 3
FILES = ("test_orders.jsonl", "fresh_orders.jsonl", "qa_test.jsonl", "controls.jsonl")
TOPICS = {
    "en": [
        "an observatory",
        "a pottery studio",
        "a bookbindery",
        "a canal lock",
        "a glasshouse",
        "a tram depot",
        "a mushroom farm",
        "a stone bridge",
        "a coral reef",
        "a clockmaker",
    ],
    "fr": [
        "un observatoire",
        "un atelier de poterie",
        "une reliure artisanale",
        "une écluse",
        "une serre",
        "un dépôt de tramways",
        "une champignonnière",
        "un pont de pierre",
        "un récif corallien",
        "un horloger",
    ],
}
WORDS = {"en": ["clay", "dial", "reed", "pearl", "flint"], "fr": ["argile", "cadran", "roseau", "perle", "silex"]}


def normalized(text):
    return " ".join(
        re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode())
    )


def identities(item, source):
    if "messages" in item or "prompt" in item:
        msg = next(m for m in item.get("messages", item.get("prompt")) if m["role"] == "user")
        return {("prompt", normalized(msg["content"]))}
    text = item["text"]
    keys = {("id", item["id"]), ("prompt", normalized(text))}
    if item.get("kind") == "qa" or item.get("suite") == "plain_qa":
        uid = item["id"].rsplit("qa-", 1)[1]
        question = source[uid]
        keys.add(("source_id", uid))
        for q in (question["question"], question["translations"]["fr"]):
            keys.add(("prompt", normalized(q)))
    if "spec" in item:
        spec = {k: v for k, v in item["spec"].items() if k not in ("id", "grammar", "family", "lang", "split")}
        keys.add(("order", json.dumps(spec, sort_keys=True)))
    if item.get("suite") == "dates":
        keys.add(("date_problem", (item["check"]["type"], tuple(re.findall(r"\d+", text)))))
    return keys


def catalog(raw):
    rows = {}
    for name, digest in qa_pool.MINTAKA_SHA256.items():
        b = (raw / name).read_bytes()
        if hashlib.sha256(b).hexdigest() != digest:
            raise ValueError(f"Source hash mismatch: {name}")
        rows.update((q["id"], q) for q in json.loads(b))
    return rows


def mintaka_candidates(source, forbidden):
    groups = defaultdict(list)
    for uid, q in sorted(source.items()):
        gold = qa_pool.gold_answer(q["answer"])
        if gold and q["translations"].get("fr"):
            it = {"id": f"qa-{uid}", "kind": "qa", "text": q["question"]}
            keys = identities(it, source)
            if keys.isdisjoint(forbidden):
                forbidden.update(keys)
                groups[q["category"]].append((q, gold))
    return groups


def build(raw, train, out):
    source = catalog(raw)
    pool = qa_pool.build_pool(raw)
    old = testset_v2.first_panel(raw, pool)
    v2 = testset_v2.build(raw)
    earlier = [
        *pool,
        *old,
        *(it for part in v2.values() for it in part),
        *read_jsonl(train / "train_sft.jsonl"),
        *read_jsonl(train / "train_check.jsonl"),
    ]
    seen = {key for it in earlier for key in identities(it, source)}
    candidates = mintaka_candidates(source, seen.copy())
    rng = random.Random("mintaka-v3-3")
    qa, plain = [], []
    for topic in sorted(qa_pool.TEST_TOPICS):
        for j, (q, gold) in enumerate(rng.sample(candidates[topic], 250)):
            lang = ("en", "fr")[j % 2]
            qa.append(
                {
                    "id": "qa-" + q["id"],
                    "kind": "qa",
                    "split": "test",
                    "topic": topic,
                    "lang": lang,
                    "complexity": q["complexityType"],
                    "text": q["question"] if lang == "en" else q["translations"]["fr"],
                    "gold": gold,
                }
            )
    other = [pair for topic in sorted(candidates) if topic not in qa_pool.TEST_TOPICS for pair in candidates[topic]]
    for j, (q, gold) in enumerate(rng.sample(other, 120)):
        lang = ("en", "fr")[j % 2]
        text = (
            q["question"] + " Answer with the shortest exact answer only."
            if lang == "en"
            else q["translations"]["fr"] + " Réponds uniquement par la réponse exacte la plus courte."
        )
        plain.append(
            {
                "id": "ctl-qa-" + q["id"],
                "kind": "control",
                "suite": "plain_qa",
                "lang": lang,
                "system": controls.NEUTRAL_SYSTEM,
                "text": text,
                "check": {"type": "qa", "gold": gold},
            }
        )
    rng = random.Random("controls-v3-3")
    instructions = controls._instruction_items(rng, TOPICS, WORDS, json_topic=True)
    dates, date_keys = [], set(seen)
    while len(dates) < 300:
        item = controls._date_item(rng, len(dates))
        keys = {k for k in identities(item, source) if k[0] != "id"}
        if keys.isdisjoint(date_keys):
            dates.append(item)
            date_keys.update(keys)
    parts = [
        testset_v2._retag(workorders.generate("test", 200, SEED), "v3-"),
        testset_v2._retag(fresh_workorders.generate(200, 9000 + SEED), "v3-"),
        qa,
        testset_v2._retag(instructions + dates + plain, "v3-"),
    ]
    for name, items in zip(FILES, parts, strict=True):
        for it in items:
            keys = identities(it, source)
            if not keys.isdisjoint(seen):
                raise ValueError(f"{name}: repeated item {it['id']}")
            seen.update(keys)
        write_jsonl(out / name, items)
    # The short runner must never produce a second answer on a confirmation item.
    short = []
    rng = random.Random("short-dev-v3-3")
    for kind, split, count in [("workorder", "test", 2), ("workorder", "fresh", 2), ("qa", "test", 5)]:
        for lang in ("en", "fr"):
            sub = sorted(
                (r for r in old if (r["kind"], r.get("split"), r["lang"]) == (kind, split, lang)),
                key=lambda r: r["id"],
            )
            short.extend(rng.sample(sub, count))
    write_jsonl(out / "short-dev.jsonl", short)
    write_jsonl(out / "smoke-dev.jsonl", old[:32])


def verify(raw, panel, refs):
    source = catalog(raw)
    seen = set()
    groups = Counter()
    for name in FILES:
        for it in read_jsonl(panel / name):
            keys = identities(it, source)
            if keys & seen:
                raise ValueError(f"Within-panel collision: {it['id']}")
            seen.update(keys)
            groups[it.get("suite") or f"{it['kind']}/{it['split']}", it["lang"]] += 1
    expected = {
        (g, lang): n
        for g, n in [
            ("workorder/test", 100),
            ("workorder/fresh", 100),
            ("qa/test", 250),
            ("instructions", 60),
            ("dates", 150),
            ("plain_qa", 60),
        ]
        for lang in ("en", "fr")
    }
    if groups != expected:
        raise ValueError(f"Panel counts differ: {groups}")
    for ref in refs:
        rows = read_jsonl(ref)
        overlap = Counter(k for r in rows for k, _ in (identities(r, source) & seen))
        print(
            json.dumps(
                {"reference": str(ref), "rows": len(rows), "overlap": sum(overlap.values()), "matches_by_key": overlap}
            )
        )
        if overlap:
            raise ValueError(f"Overlap with {ref.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["build", "verify"])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--refs", nargs="+", type=Path)
    args = ap.parse_args()
    if args.action == "build" and args.train:
        build(args.raw, args.train, args.panel)
    elif args.action == "verify" and args.refs:
        verify(args.raw, args.panel, args.refs)
    else:
        ap.error("build needs --train; verify needs --refs")

"""Final evaluation population and exhaustive train-to-evaluation contamination check."""

import collections
import dataclasses
import hashlib
import json
from datetime import date

from episodes import demonstrate
from fresh import generate_fresh
from worlds import generate


def evaluation_worlds(seed):
    if seed not in (1, 2, 3):
        raise ValueError("Final evaluation seed must be 1, 2 or 3")
    for i in range(200 * seed, 200 * (seed + 1)):
        yield "held", i, generate("held", i)
        yield "fresh", i, generate_fresh(i)


def confirmation_worlds():
    reference = {fingerprint(generate("train", i)) for i in range(2000)}
    reference.update(fingerprint(generate("dev", i)) for i in range(64))
    reference.update(fingerprint(w) for seed in (1, 2, 3) for _, _, w in evaluation_worlds(seed))
    seen = set()
    cohorts = {}
    for seed in (42001, 42002, 42003):
        rows = [(i, generate_fresh(i)) for i in range(seed * 200, (seed + 1) * 200)]
        hashes = {fingerprint(w) for _, w in rows}
        if len(hashes) != 200 or hashes & (seen | reference):
            raise ValueError("Repeated confirmation world")
        seen.update(hashes)
        cohorts[seed] = rows
    return cohorts


def fingerprint(world):
    encoded = json.dumps(dataclasses.asdict(world), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def content_shingles(w):
    # Compare semantic content after removing random identifiers and boilerplate. Sort the clauses
    # so shuffling them cannot hide a copy. Preserve the task's relative calendar and tool requirements.
    day = date.fromisoformat(w.request["date"])
    clauses = sorted(
        (
            (date.fromisoformat(c.starts) - day).days,
            (date.fromisoformat(c.ends) - day).days,
            c.region,
            c.tier,
            c.permit,
            c.priority,
        )
        for c in w.clauses
    )
    tokens = [
        w.precedence,
        w.request["region"],
        w.request["tier"],
        *w.request["scopes"],
        str(w.page_size),
        str(len(w.records)),
        str(next((i for i, r in enumerate(w.records) if r["label"] == w.request["target"]), -1)),
    ]
    for clause in clauses:
        tokens.extend(map(str, clause))
    for op, args in sorted(w.arguments().items()):
        tokens.extend([op, *args])
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def check():
    train = [generate("train", i) for i in range(2000)]
    hashes = {fingerprint(w) for w in train}
    shapes = [content_shingles(w) for w in train]
    cohorts = {}
    evaluation = set()
    closest = {}
    for seed in range(4):
        counts = collections.Counter()
        digest = hashlib.sha256()
        worlds = evaluation_worlds(seed) if seed else (("dev", i, generate("dev", i)) for i in range(64))
        for split, i, w in worlds:
            exact = fingerprint(w)
            assert exact not in hashes and exact not in evaluation
            evaluation.add(exact)
            digest.update(exact.encode())
            features = content_shingles(w)
            for j, other in enumerate(shapes):
                n = len(features & other)
                score = n / (len(features) + len(other) - n)
                if score > closest.get(split, (0,))[0]:
                    closest[split] = (score, i, j)
                if score >= 0.80:
                    raise ValueError(f"{split} {i} near training {j}: {score}")
            answer = json.loads(demonstrate(w)["messages"][-1]["content"])
            counts[split] += 1
            counts[split + "_refuse"] += answer["decision"] == "refuse"
            counts[split + "_denied"] += not w.ruling().permit
            counts[split + "_distractor"] += any(
                c.region not in ("*", w.request["region"]) or c.tier not in ("*", w.request["tier"]) for c in w.clauses
            )
        if seed:
            for split in ("held", "fresh"):
                assert (counts[split], counts[split + "_refuse"], counts[split + "_denied"]) == (200, 40, 30)
                assert counts[split + "_distractor"] >= 130
        cohorts[seed] = {"counts": dict(counts), "sha256": digest.hexdigest()}
    return {
        "cohorts": cohorts,
        "max_normalized_5gram_jaccard": closest,
        "exact_matches": 0,
        "near_matches_at_0.80": 0,
        "pairs": len(evaluation) * len(train),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))

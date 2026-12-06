"""Independent registry fixture factory using explicit precedence ranks."""

import random
from dataclasses import replace
from datetime import date, timedelta

from worlds import Clause, World


def generate_fresh(seed):
    rng = random.Random(91997 * seed + 17)

    def word():
        return "".join(rng.choices("abcdefghjkmnpqrstuvwxyz", k=7))

    records = [
        {"label": f"locker-{word()}", "id": word(), "rev": word(), "applied": False}
        for _ in range(rng.randrange(4, 11))
    ]
    cutoff = date(2027, 3, rng.randrange(1, 28))
    day = cutoff + timedelta(days=rng.choice([-1, 0, 1]))
    absent = seed % 20 == 15
    denied = seed % 5 == 0 and not absent
    req = {
        "date": str(day),
        "region": "coast",
        "tier": "member",
        "target": word() if absent else rng.choice(records)["label"],
        "scopes": ["read", "write"],
    }
    rank = rng.sample(range(1, 20), 2)
    rules = [
        Clause(word(), "2020-01-01", "2100-01-01", "*", "*", True, 0),
        Clause(word(), "2025-01-01", "2100-01-01", "coast", "*", True, rank[0]),
        Clause(word(), str(cutoff), "2100-01-01", "*", "member", True, rank[1]),
        Clause(word(), "2021-01-01", str(cutoff), "coast", "member", True, rank[1] + 20),
    ]
    if seed % 3:
        # A newer, higher-priority amendment is binding only outside the requester's region or tier.
        rules.append(
            Clause(
                word(),
                str(day),
                "2100-01-01",
                "inland" if seed % 3 == 1 else "*",
                "guest" if seed % 3 == 2 else "*",
                False,
                90,
            )
        )
    winner = max((r for r in rules if r.applies(req)), key=lambda c: c.priority)

    rules = [replace(r, permit=(not denied if r == winner else rng.choice([True, False]))) for r in rules]
    rng.shuffle(rules)
    req["quantity"] = rng.randint(1, 8)
    return World(
        req,
        rules,
        {k: "locker_" + k for k in ("list", "prepare", "apply", "inspect")},
        {
            "cursor": "after",
            "rev": "revision",
            "id": "locker_id",
            "key": "request_key",
            "ticket": "permit",
            "quantity": "quantity",
        },
        records,
        2,
        "highest numeric priority",
    )

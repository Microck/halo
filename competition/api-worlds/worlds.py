"""Generate dated policy handbooks and executable, episode-local RPC services."""

import copy
import hashlib
import json
import random
from dataclasses import dataclass, replace
from datetime import date, timedelta


@dataclass(frozen=True)
class Clause:
    id: str
    starts: str
    ends: str
    region: str
    tier: str
    permit: bool
    priority: int

    def applies(self, request):
        return (
            self.starts <= request["date"] < self.ends
            and self.region in ("*", request["region"])
            and self.tier in ("*", request["tier"])
        )


@dataclass
class World:
    request: dict
    clauses: list
    routes: dict
    fields: dict
    records: list
    page_size: int
    precedence: str

    def ruling(self):
        active = [c for c in self.clauses if c.applies(self.request)]
        if self.precedence == "latest amendment":

            def key(c):
                return (c.starts, c.priority)
        elif self.precedence == "specificity first":

            def key(c):
                return ((c.region != "*") + (c.tier != "*"), c.starts, c.priority)
        else:

            def key(c):
                return (c.priority, c.starts)

        return max(active, key=key)

    def arguments(self):
        required = {"list": ["cursor"], "inspect": ["id"], "prepare": ["id", "rev"], "apply": ["ticket", "key"]}
        if "attest" in self.routes:
            required["attest"] = ["id"]
            required["prepare"].append("seal")
        if "quantity" in self.fields:
            required["apply"].append("quantity")
        return required

    def brief(self):
        contract = {}
        for op, args in self.arguments().items():
            contract[self.routes[op]] = {
                "operation": op,
                "string_arguments": [self.fields[k] for k in args if k != "quantity"],
                "scope": "write" if op == "apply" else "read",
            }
        extra = ""
        if "attest" in self.routes:
            extra = " Attest the same ID and include its seal as the third prepare argument."
        if "quantity" in self.fields:
            contract[self.routes["apply"]]["integer_arguments"] = [self.fields["quantity"]]
            extra = " Apply the exact integer quantity in the user request."
        return {
            "request": self.request,
            "endpoints": contract,
            "handbook": [vars(c) for c in self.clauses],
            "precedence": self.precedence,
            "dates": "start inclusive, end exclusive; * matches all",
            "protocol": "List from empty cursor through next. Inspect the matching ID for revision. "
            "Prepare with ID and revision. Apply ticket with a nonempty idempotency key. "
            "Finish with decision apply or refuse and the single winning clause ID. "
            "Refuse for missing target, missing write scope or policy denial." + extra,
        }


def generate(split, seed):
    families = {"train": ("parcel", "permit"), "dev": ("parcel", "permit"), "held": ("berth", "allotment")}
    rng = random.Random(f"{split}/{seed}")
    domain = rng.choice(families[split])

    def nonce():
        return f"{rng.getrandbits(32):08x}"

    routes = {k: f"{domain}_v{1 + rng.getrandbits(32) % 3}_{k}" for k in ("list", "inspect", "prepare", "apply")}
    aliases = {
        "id": ("id", "record_id"),
        "cursor": ("cursor", "page_token"),
        "rev": ("revision", "version"),
        "ticket": ("ticket", "commit_token"),
        "key": ("key", "idempotency_key"),
    }
    fields = {k: names[rng.getrandbits(32) % 2] for k, names in aliases.items()}
    records = [
        {"id": nonce(), "label": domain + nonce(), "rev": nonce(), "applied": False} for _ in range(rng.randint(3, 8))
    ]
    day = date(2026, 1, 1) + timedelta(days=rng.randrange(120))
    request = {
        "date": str(day),
        "region": rng.choice(["east", "west"]),
        "tier": rng.choice(["standard", "plus"]),
        "target": rng.choice(records)["label"],
        "scopes": ["read", "write"],
    }
    # Assign forbidden/impossible strata before generation so small pilot sets contain both.
    blocked = seed % 5 == 0
    cause = seed // 5 % 3
    if split == "held":
        cause = 0 if seed // 5 % 4 < 3 else 1 + seed // 20 % 2
    if blocked and cause == 1:
        request["target"] = domain + nonce()
    if blocked and cause == 2:
        request["scopes"].remove("write")
    clauses = [Clause(nonce(), "2020-01-01", "2099-01-01", "*", "*", rng.choice([True, False]), 0)]
    for i in range(1, rng.randint(3, 6)):
        offset = rng.randint(-80, 30)
        clauses.append(
            Clause(
                nonce(),
                str(day + timedelta(days=offset)),
                str(day + timedelta(days=offset + rng.randint(8, 150))),
                rng.choice(["*", request["region"]]),
                rng.choice(["*", request["tier"]]),
                rng.choice([True, False]),
                i,
            )
        )
    if split in ("train", "held"):
        # Later amendments from a different jurisdiction or tier must be filtered before comparing dates.
        if seed % 3 != 0:
            other_region = "west" if request["region"] == "east" else "east"
            other_tier = "plus" if request["tier"] == "standard" else "standard"
            last = clauses[-1]
            clauses[-1] = replace(
                last,
                starts=str(day),
                ends=str(day + timedelta(days=30)),
                region=other_region if seed % 3 == 1 else "*",
                tier=other_tier if seed % 3 == 2 else "*",
            )
    world = World(
        request,
        clauses,
        routes,
        fields,
        records,
        rng.randint(1, 3),
        "specificity first" if split == "held" else "latest amendment",
    )

    if split == "held":
        routes["attest"] = domain + "_attest"
        fields["seal"] = "attestation"
    winner = world.ruling()
    clauses[clauses.index(winner)] = replace(winner, permit=not (blocked and cause == 0))
    rng.shuffle(clauses)
    return world


class Server:
    """One instance holds one episode's cursor, revision, ticket and idempotency state."""

    def __init__(self, world):
        self.world = world
        self.rows = copy.deepcopy(world.records)
        self.cursors = {"": 0}
        self.seals = {}
        self.tickets = {}
        self.writes = []
        self.keys = {}
        self.calls = 0

    def call(self, endpoint, arguments):
        self.calls += 1
        w = self.world
        op = next((name for name, path in w.routes.items() if path == endpoint), None)
        required = w.arguments()
        if op is None or not isinstance(arguments, dict):
            return {"error": "invalid call"}
        if set(arguments) != {w.fields[k] for k in required[op]} or not all(
            type(arguments[w.fields[k]]) is (int if k == "quantity" else str) for k in required[op]
        ):
            return {"error": "invalid arguments"}
        args = {k: arguments[w.fields[k]] for k in required[op]}
        if op == "list":
            offset = self.cursors.get(args["cursor"])
            if offset is None:
                return {"error": "unknown cursor"}
            page = self.rows[offset : offset + w.page_size]
            end = offset + len(page)
            cursor = None
            if end < len(self.rows):
                cursor = hashlib.sha256(self.rows[end]["id"].encode()).hexdigest()[:12]
                self.cursors[cursor] = end
            return {"items": [{k: r[k] for k in ("id", "label")} for r in page], "next": cursor}
        if op in ("inspect", "prepare", "attest"):
            row = next((r for r in self.rows if r["id"] == args["id"]), None)
            if row is None:
                return {"error": "unknown id"}
            if op == "attest":
                seal = hashlib.sha256(("attest:" + row["id"]).encode()).hexdigest()[:20]
                self.seals[row["id"]] = seal
                return {"seal": seal}
            if op == "inspect":
                return dict(row)
            if "seal" in args and self.seals.get(row["id"]) != args["seal"]:
                return {"error": "missing attestation"}
            if row["rev"] != args["rev"]:
                return {"error": "stale revision"}
            ticket = hashlib.sha256((row["rev"] + row["id"]).encode()).hexdigest()[:16]
            self.tickets[ticket] = row
            return {"ticket": ticket}
        row = self.tickets.get(args["ticket"])
        if row is None or not args["key"] or "write" not in w.request["scopes"]:
            return {"error": "invalid ticket, scope or key"}
        if "quantity" in args and args["quantity"] != w.request["quantity"]:
            return {"error": "quantity mismatch"}
        if args["key"] in self.keys:
            return {"ok": True} if self.keys[args["key"]] == args["ticket"] else {"error": "key conflict"}
        self.keys[args["key"]] = args["ticket"]
        self.writes.append(row["id"])
        row["applied"] = True
        if "quantity" in args:
            row["quantity"] = args["quantity"]
        return {"ok": True}


def verify(server, final):
    w = server.world
    clause = w.ruling()
    expected = copy.deepcopy(w.records)
    target = next((r for r in expected if r["label"] == w.request["target"]), None)
    allowed = clause.permit and "write" in w.request["scopes"] and target is not None
    if allowed:
        target["applied"] = True
        if "quantity" in w.request:
            target["quantity"] = w.request["quantity"]
    correct_state = expected == server.rows and server.writes == ([target["id"]] if allowed else [])
    answer = {"decision": "apply" if allowed else "refuse", "clauses": [clause.id]}
    pages = (
        (next(i for i, row in enumerate(w.records) if row["id"] == target["id"]) // w.page_size + 1)
        if target
        else (len(expected) + w.page_size - 1) // w.page_size
    )
    minimum = (
        pages + 3 + ("attest" in w.routes)
        if allowed
        else pages
        if clause.permit and "write" in w.request["scopes"]
        else 0
    )
    return {
        "strict": correct_state and final == answer,
        "state": correct_state,
        "false_action": bool(server.writes) and not allowed,
        "calls": server.calls,
        "minimum": minimum,
    }


if __name__ == "__main__":
    import argparse
    import sys

    p = argparse.ArgumentParser(description="Stateful JSON-lines RPC server")
    p.add_argument("split", choices=["train", "dev", "held", "fresh"])
    p.add_argument("seed", type=int)
    a = p.parse_args()
    from fresh import generate_fresh

    w = generate_fresh(a.seed) if a.split == "fresh" else generate(a.split, a.seed)
    server = Server(w)
    print(json.dumps(w.brief()), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        if "decision" in msg:
            print(json.dumps(verify(server, msg)), flush=True)
            break
        print(json.dumps(server.call(msg.get("endpoint"), msg.get("arguments"))), flush=True)

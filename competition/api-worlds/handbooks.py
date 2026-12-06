"""Dated handbooks whose precedence statement must be read, with an oracle resolution note.

Each world states its own precedence rule as a sentence. The model writes a short note before it
acts: one status per clause, the ordering the statement asks for, the candidates and the governing
clause. Every line of that note is computed here, so training targets and grading share one oracle.
"""

import json
import random
import re
from dataclasses import dataclass, replace
from datetime import date, timedelta

from episodes import demonstrate
from native import declarations
from worlds import Clause, World

# A rule is the ordering its statement asks for: (clause value, +1 for the largest or -1 for the smallest).
# Every rule ends on priority, which is unique inside a handbook, so the winner is never tied.
RULES = {
    "latest start": (("starts", 1), ("priority", 1)),
    "highest priority": (("priority", 1),),
    "lowest priority number": (("priority", -1),),
    "most specific": (("selectors", 1), ("starts", 1), ("priority", 1)),
    "earliest start": (("starts", -1), ("priority", 1)),
    "least specific": (("selectors", -1), ("starts", 1), ("priority", 1)),
}
# Training shows the first four rules. The probe split uses earliest start alone.
TRAINED = tuple(RULES)[:4]
# No supervised text holds these two rules, their statements or their rule lines. The held-out sets use nothing else.
HELD = tuple(RULES)[4:]

# Statements are split by audience so no evaluation sentence appears in training.
STATEMENTS = {
    "latest start": {
        "train": (
            "Latest amendment: the applicable clause with the latest start date governs. "
            "Equal start dates go to the higher priority number.",
            "When clauses conflict, follow the one that took effect most recently. "
            "Break a tie on start date with the larger priority.",
            "The newest applicable clause wins. If two start on the same day, the higher priority wins.",
            "Order the applicable clauses by start date and apply the last one. On equal dates the "
            "higher priority number comes last.",
        ),
        "dev": (
            "A later-starting clause overrides an earlier one. On the same start date the greater "
            "priority value overrides.",
        ),
        "test": (
            "Among the clauses in force, the most recently effective one controls. Where effective "
            "dates coincide, the larger priority figure controls.",
            "Whichever applicable clause began last prevails. A shared start day is settled in favour "
            "of the bigger priority.",
        ),
        "confirm": (
            "Recency decides. Take the applicable clause whose start is the most recent, and on equal "
            "starts take the one with the highest priority number.",
        ),
    },
    "highest priority": {
        "train": (
            "Highest numeric priority: the applicable clause with the largest priority number governs.",
            "When clauses conflict, the one with the greater priority value wins, whatever its dates.",
            "Priority decides. Apply the applicable clause whose priority number is highest.",
            "Rank the applicable clauses by priority and follow the top one. A larger number ranks higher.",
        ),
        "dev": ("The clause carrying the biggest priority number overrides every other applicable clause.",),
        "test": (
            "Of the clauses in force, the one with the greatest priority figure controls. Dates do not "
            "matter once a clause is in force.",
            "Precedence follows the priority field alone, and the larger value prevails.",
        ),
        "confirm": ("Conflicts are settled by priority only. The applicable clause with the maximum priority wins.",),
    },
    "lowest priority number": {
        "train": (
            "Rank order: the applicable clause with the smallest priority number governs. "
            "Priority 1 outranks priority 2.",
            "When clauses conflict, the one with the lower priority number wins, whatever its dates.",
            "Priority is a rank, so a smaller number is stronger. Apply the applicable clause with "
            "the lowest priority number.",
            "Sort the applicable clauses by priority number, ascending, and follow the first one.",
        ),
        "dev": ("The clause carrying the smallest priority number overrides every other applicable clause.",),
        "test": (
            "Of the clauses in force, the one with the least priority figure controls. Treat priority "
            "as a rank where 1 is the strongest.",
            "Precedence follows the priority field alone, and the smaller value prevails.",
        ),
        "confirm": (
            "Conflicts are settled by rank only. The applicable clause with the minimum priority number wins.",
        ),
    },
    "most specific": {
        "train": (
            "Specificity first: the applicable clause that names the most selectors governs, where a "
            "selector is a region or tier other than *. Ties go to the later start date, then to the "
            "higher priority number.",
            "A clause written for a named region or tier beats a general one. Count the selectors that "
            "are not * and take the highest count. Break ties with the latest start, then the larger priority.",
            "The narrowest applicable clause wins. Narrowness is the number of non-wildcard selectors. "
            "If that ties, the newer clause wins, and after that the higher priority.",
            "Prefer the clause with more named selectors (region, tier) over one with wildcards. "
            "Equal counts: later start date first, then higher priority number.",
        ),
        "dev": (
            "The clause with more named selectors overrides one with fewer. A * names nothing. On equal "
            "counts the later-starting clause overrides, then the greater priority value.",
        ),
        "test": (
            "Among the clauses in force, the one restricted on the most dimensions (region, tier) "
            "controls, a * being no restriction. Where that coincides the most recently effective "
            "controls, then the larger priority figure.",
            "The more targeted clause prevails. Count how many of region and tier are named rather than "
            "*. A tie on that count is settled by the later start day, then by the bigger priority.",
        ),
        "confirm": (
            "Specific beats general. Take the applicable clause with the maximum number of non-* "
            "selectors, then the most recent start, then the highest priority number.",
        ),
    },
    "earliest start": {
        "probe": (
            "The original clause stands. Among applicable clauses the one with the earliest start date "
            "governs, and equal start dates go to the higher priority number.",
            "Seniority decides. Take the applicable clause that has been in force longest, and on equal "
            "starts take the one with the highest priority number.",
        ),
        "held": (
            "The first clause in time keeps its force. Of the applicable clauses, the one with the "
            "earliest start date governs. If two start on the same day, the higher priority number governs.",
            "A later amendment does not displace an applicable clause that began before it. Apply the "
            "applicable clause with the oldest start date, and settle equal start dates by the larger priority.",
        ),
    },
    "least specific": {
        "held": (
            "General provisions prevail over special ones. Count how many of region and tier a clause "
            "names rather than *. The applicable clause with the lowest count governs. Equal counts go "
            "to the later start date, then to the higher priority number.",
            "The broadest applicable clause controls, a * being the broadest value a region or tier can "
            "take. Among clauses that name equally few selectors the most recent start controls, then "
            "the larger priority.",
        ),
    },
}


@dataclass(frozen=True)
class Family:
    """The surface of one API and its handbook. Evaluation families share no name with training."""

    domain: str
    route: str
    ops: tuple
    aliases: dict
    regions: tuple
    tiers: tuple
    ids: str
    year: int
    extra: str


OPS = ("list", "inspect", "prepare", "apply", "attest")
ALIASES = (
    {
        "id": ("id", "record_id"),
        "cursor": ("cursor", "page_token"),
        "rev": ("revision", "version"),
        "ticket": ("ticket", "commit_token"),
        "key": ("key", "idempotency_key"),
        "seal": ("seal", "attestation"),
        "quantity": ("units", "quantity"),
    },
    {
        "id": ("item_id", "ref"),
        "cursor": ("after", "offset_token"),
        "rev": ("rev", "etag"),
        "ticket": ("permit", "handle"),
        "key": ("request_key", "dedupe_key"),
        "seal": ("proof", "stamp"),
        "quantity": ("count", "amount"),
    },
)
TRAIN_OPS = (OPS, ("search", "read", "stage", "commit", "certify"))
TRAIN_REGIONS = ("east", "west", "north", "south", "central", "metro", "rural", "island")
TRAIN_TIERS = ("standard", "plus", "basic", "premium", "trial", "partner")
TRAIN_FAMILIES = tuple(
    Family(
        domain,
        ("{domain}_v{n}_{op}", "{domain}_{op}", "{op}_{domain}")[i % 3],
        TRAIN_OPS[i % 2],
        ALIASES[i // 2 % 2],
        TRAIN_REGIONS,
        TRAIN_TIERS,
        ("hex", "base36", "tagged")[i % 3],
        2026,
        ("none", "attest", "quantity", "both")[i % 4],
    )
    for i, domain in enumerate(("parcel", "permit", "badge", "depot", "lease", "vault", "ledger", "hangar"))
)
# The development family keeps the locker API of the spent evaluation. The other two are new.
EVAL_FAMILIES = {
    "dev": Family(
        "locker",
        "{domain}_{op}",
        OPS,
        {
            "id": ("locker_id",),
            "cursor": ("after",),
            "rev": ("revision",),
            "ticket": ("permit",),
            "key": ("request_key",),
            "quantity": ("quantity",),
        },
        ("coast", "inland", "valley"),
        ("member", "guest", "staff"),
        "letters",
        2027,
        "quantity",
    ),
    "test": Family(
        "mooring",
        "{domain}_{op}",
        ("browse", "fetch", "reserve", "finalize", "witness"),
        {
            "id": ("berth_ref",),
            "cursor": ("continuation",),
            "rev": ("edition",),
            "ticket": ("voucher",),
            "key": ("once_key",),
            "seal": ("witness_mark",),
        },
        ("harbor", "upland", "delta"),
        ("resident", "visitor", "fleet"),
        "section",
        2028,
        "attest",
    ),
    "confirm": Family(
        "studio",
        "{op}_{domain}",
        ("enumerate", "show", "draft", "execute", "countersign"),
        {
            "id": ("entry",),
            "cursor": ("resume_from",),
            "rev": ("generation",),
            "ticket": ("lease_token",),
            "key": ("nonce",),
            "quantity": ("portions",),
        },
        ("plateau", "estuary", "ridge"),
        ("apprentice", "journeyman", "master"),
        "article",
        2029,
        "quantity",
    ),
}
EVAL_FAMILIES["probe"] = EVAL_FAMILIES["confirm"]
# Worlds per evaluation seed. A seed owns the index block [size * seed, size * seed + size).
BLOCK = {"dev": 40, "test": 120, "confirm": 40, "probe": 20}
# A held-out setting is the least number of sunset traps in each of its worlds. Its sets are named
# <setting>-dev and <setting>-test, and both draw from one distribution over the three evaluation families.
SETTINGS = {"sunset2": 2, "sunset3": 3}
HELD_FAMILIES = ("dev", "test", "confirm")
BLOCK.update({f"{name}-{part}": size for name in SETTINGS for part, size in (("dev", 42), ("test", 84))})


@dataclass
class Handbook(World):
    """A world whose precedence field is the statement shown to the model and whose rule is its meaning."""

    rule: str = ""

    def ruling(self):
        return max((c for c in self.clauses if c.applies(self.request)), key=lambda c: order(c, self.rule))


def value(clause, key):
    if key == "selectors":
        return (clause.region != "*") + (clause.tier != "*")
    return getattr(clause, key)


def order(clause, rule):
    """Sort key of a clause under a rule. The largest key governs."""
    ranks = []
    for key, sign in RULES[rule]:
        v = value(clause, key)
        ranks.append(sign * (date.fromisoformat(v).toordinal() if key == "starts" else v))
    return tuple(ranks)


def status(clause, request):
    """Why a clause does or does not apply. Dates are checked before selectors."""
    if clause.starts > request["date"]:
        return "not started"
    if clause.ends <= request["date"]:
        return "ended"
    if clause.region not in ("*", request["region"]):
        return "other region"
    if clause.tier not in ("*", request["tier"]):
        return "other tier"
    return "applies"


def rule_line(rule):
    """The note line that states a rule's ordering."""
    return "rule: " + ", then ".join(("max " if sign > 0 else "min ") + k for k, sign in RULES[rule])


def note(world):
    """The resolution note the model writes before it acts."""
    q = world.request
    keys = RULES[world.rule]
    winner = world.ruling()
    candidates = "; ".join(
        c.id + " " + ", ".join(f"{k} {value(c, k)}" for k, _ in keys) for c in world.clauses if c.applies(q)
    )
    return "\n".join(
        [
            "RESOLUTION",
            *(f"{c.id}: {status(c, q)}" for c in world.clauses),
            rule_line(world.rule),
            "candidates: " + candidates,
            f"governing: {winner.id} {'permits' if winner.permit else 'denies'}",
            "write scope: " + ("yes" if "write" in q["scopes"] else "no"),
        ]
    )


def grade_note(text, world):
    """Compare a reply's note with the oracle line by line. A missing line counts as wrong."""
    want = note(world).splitlines()
    got = [line.strip() for line in (text or "").strip().splitlines()]
    # A refusal carries its final answer on the line after the note.
    if got and got[-1].startswith("{"):
        got.pop()
    return {
        "statuses": all(line in got for line in want[1:-4]),
        "rule": want[-4] in got,
        "candidates": want[-3] in got,
        "governing": want[-2] in got,
        "exact": got == want,
    }


def final_answer(content):
    """The last JSON object with a decision in a reply, with or without a note or a code fence around it."""
    for match in reversed(re.findall(r"\{[^{}]*\}", content or "")):
        try:
            answer = json.loads(match)
        except ValueError:
            continue
        if isinstance(answer, dict) and "decision" in answer:
            return answer
    return None


HEAD = """Operate the supplied API for the dated request. Resolve the handbook before any call.
A clause applies when starts <= request date < ends, its region is * or the request region, and its tier is * or the request tier. The handbook's precedence statement picks the governing clause among the clauses that apply."""
NOTE = """
Start your reply with this note, one status line per clause in handbook order:
RESOLUTION
<clause id>: applies, not started, ended, other region or other tier
rule: <the ordering the precedence statement asks for, as max or min of starts, priority or selectors>
candidates: <each applying clause with the values the rule compares>
governing: <clause id> permits or denies
write scope: yes or no"""
TAIL = """
If the governing clause denies the action or write scope is absent, call nothing and give the final answer. Otherwise locate the exact target across pages, and refuse when the final page lacks it.
Call one declared function at a time. Copy the function name and argument names exactly from its schema. Use actual return values from the service. Stop scanning once the target is found. On success stop calling tools. The final answer is only {"decision":"apply" or "refuse","clauses":["governing clause ID"]}."""
CASE = """Worked examples from the library circulation API. Its handbook: L1 runs 2025-01-01 to 2026-01-01 for */*, permits, priority 5. L2 runs 2025-05-01 to 2026-01-01 for east/*, denies, priority 2. L3 runs 2025-05-13 to 2026-01-01 for east/plus, permits, priority 9. L4 runs 2025-02-01 to 2025-05-12 for east/plus, permits, priority 7. L5 runs 2025-05-10 to 2026-01-01 for west/*, permits, priority 8.
On 2025-05-12 an east/plus patron with write scope asks to renew title Elm. Precedence: "The applicable clause that starts latest governs, and equal dates go to the higher priority." """
FIRST_NOTE = """The reply is:
RESOLUTION
L1: applies
L2: applies
L3: not started
L4: ended
L5: other region
rule: max starts, then max priority
candidates: L1 starts 2025-01-01, priority 5; L2 starts 2025-05-01, priority 2
governing: L2 denies
write scope: yes
{"decision":"refuse","clauses":["L2"]}"""
FIRST_PLAIN = """L3 has not started, L4 has ended and L5 is for another region. L2 starts later than L1 and denies, so make no call and answer {"decision":"refuse","clauses":["L2"]}."""
SECOND = """
On 2025-05-14 the same patron asks again. Precedence: "The clause naming the most selectors governs, then the later start, then the higher priority." """
SECOND_NOTE = """The reply starts:
RESOLUTION
L1: applies
L2: applies
L3: applies
L4: ended
L5: other region
rule: max selectors, then max starts, then max priority
candidates: L1 selectors 0, starts 2025-01-01, priority 5; L2 selectors 1, starts 2025-05-01, priority 2; L3 selectors 2, starts 2025-05-13, priority 9
governing: L3 permits
write scope: yes
Then the calls follow. """
SECOND_PLAIN = """L3 now applies and names both selectors, so it governs and permits. """
CALLS = """library_search(after="") returns Oak and next="P2". library_search(after="P2") returns Elm with ID B3. library_read(book_id="B3") returns revision R2. library_prepare(book_id="B3",version="R2") returns ticket T3. library_commit(permit="T3",request_key="B3") succeeds. The final answer is {"decision":"apply","clauses":["L3"]}. These example functions belong only to the library API."""


def prompt(world, style="note"):
    """System and user messages. The plain style asks for no note and is the second prompt-only baseline."""
    noted = style == "note"
    system = (
        HEAD
        + (NOTE if noted else "")
        + TAIL
        + "\n\n"
        + CASE
        + (FIRST_NOTE if noted else FIRST_PLAIN)
        + SECOND
        + (SECOND_NOTE if noted else SECOND_PLAIN)
        + CALLS
    )
    brief = world.brief()
    user = json.dumps({key: brief[key] for key in ("request", "handbook", "precedence")}, separators=(",", ":"))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def trace(world):
    """The reference conversation: note, the minimum calls against the live service, then the final answer."""
    reference = demonstrate(world)["messages"]
    final = json.dumps(json.loads(reference[-1]["content"]), separators=(",", ":"))
    history = prompt(world)
    if len(reference) == 2:
        history.append({"role": "assistant", "content": note(world) + "\n" + final})
        return {"tools": declarations(world), "messages": history}
    # The note is its own message so the template renders it before the first call, as generated.
    history.append({"role": "assistant", "content": note(world)})
    for i in range(1, len(reference) - 1, 2):
        action = json.loads(reference[i]["content"])
        name = action["endpoint"]
        call = {"type": "function", "function": {"name": name, "arguments": action["arguments"]}}
        history.append({"role": "assistant", "tool_calls": [call]})
        history.append({"role": "tool", "name": name, "content": reference[i + 1]["content"]})
    history.append({"role": "assistant", "content": final})
    return {"tools": declarations(world), "messages": history}


def identifier(rng, style):
    if style == "hex":
        return f"{rng.getrandbits(32):08x}"
    if style == "base36":
        return "".join(rng.choices("0123456789abcdefghijklmnopqrstuvwxyz", k=6))
    if style == "tagged":
        return f"{rng.choice('ABCDEFGH')}{rng.randrange(100, 1000)}-{rng.randrange(10, 100)}"
    if style == "letters":
        return "".join(rng.choices("abcdefghjkmnpqrstuvwxyz", k=7))
    if style == "section":
        return f"s{rng.randrange(1, 60)}.{rng.randrange(1, 40)}{rng.choice('abcdef')}"
    return f"art-{rng.randrange(1000, 10000)}"


def hard(world):
    """True when dates, selectors and the stated rule each decide the outcome.

    The applicable clauses disagree on permission. With the filter skipped, the stated rule would pick
    a clause that does not apply and carries the other permission. Another trained rule picks a
    clause with the other permission, so reading the wrong rule also reverses the outcome.
    """
    q = world.request
    active = [c for c in world.clauses if c.applies(q)]
    if len(active) < 2 or len({c.permit for c in active}) < 2:
        return False
    unfiltered = max(world.clauses, key=lambda c: order(c, world.rule))
    if unfiltered in active or unfiltered.permit == world.ruling().permit:
        return False
    return bool(rivals(world))


def sunsets(world):
    """Clauses that only the exclusive end date rules out, and that would otherwise reverse the outcome.

    Each one matches the request's region and tier, started on or before the request date, ends on
    that date, outranks the governing clause under the stated rule and carries the other permission.
    """
    q = world.request
    winner = world.ruling()
    return [
        c
        for c in world.clauses
        if c.ends == q["date"]
        and c.starts <= q["date"]
        and c.region in ("*", q["region"])
        and c.tier in ("*", q["tier"])
        and c.permit != winner.permit
        and order(c, world.rule) > order(winner, world.rule)
    ]


def rivals(world):
    """Trained rules whose governing clause carries the other permission."""
    permit = world.ruling().permit
    return [r for r in TRAINED if r != world.rule and replace(world, rule=r).ruling().permit != permit]


def build(rng, family, rule, kind, audience, traps=0, keep=None):
    """Draw one hard handbook and its API. Kind is permitted, denied, missing (target) or noscope.

    With `traps`, that many clauses are redrawn to match the request and end on its date, and draws
    repeat until that many are sunset traps. Only the handbook's structure decides which draw is kept.
    `keep` replaces that test for the swap pairs. It must not depend on which permission is which,
    because the last step may flip every clause.
    """
    used = set()

    def fresh():
        while True:
            name = identifier(rng, family.ids)
            if name not in used:
                used.add(name)
                return name

    version = 1 + rng.randrange(3)
    names = dict(zip(OPS, family.ops, strict=True))
    routes = {
        op: family.route.format(domain=family.domain, n=version, op=names[op])
        for op in ("list", "inspect", "prepare", "apply")
    }
    fields = {k: rng.choice(family.aliases[k]) for k in ("id", "cursor", "rev", "ticket", "key")}
    if family.extra in ("attest", "both"):
        routes["attest"] = family.route.format(domain=family.domain, n=version, op=names["attest"])
        fields["seal"] = rng.choice(family.aliases["seal"])
    if family.extra in ("quantity", "both"):
        fields["quantity"] = rng.choice(family.aliases["quantity"])
    records = [
        {"id": fresh(), "label": f"{family.domain}-{fresh()}", "rev": fresh(), "applied": False}
        for _ in range(rng.randint(3, 8))
    ]
    statement = rng.choice(STATEMENTS[rule][audience])
    while True:
        day = date(family.year, 1, 1) + timedelta(days=rng.randrange(20, 340))
        region, tier = rng.choice(family.regions), rng.choice(family.tiers)
        request = {
            "date": str(day),
            "region": region,
            "tier": tier,
            "target": rng.choice(records)["label"],
            "scopes": ["read", "write"],
        }
        clauses = []
        # A handbook needs its traps, the governing clause and one applicable clause that disagrees.
        count = rng.randint(max(4, traps + 2), 7)
        for priority in rng.sample(range(1, 40), count):
            # Offsets cluster on the request date so the inclusive start and exclusive end both matter.
            start = rng.choice((-400, -180, -60, -21, -3, -1, 0, 0, 1, 2, 14))
            end = rng.choice((0, 1, 1, 2, 9, 45, 300, 300))
            if end <= start:
                end = start + rng.choice((1, 7, 30))
            clauses.append(
                Clause(
                    fresh(),
                    str(day + timedelta(days=start)),
                    str(day + timedelta(days=end)),
                    rng.choice(("*", "*", region, region, rng.choice([r for r in family.regions if r != region]))),
                    rng.choice(("*", "*", tier, tier, rng.choice([t for t in family.tiers if t != tier]))),
                    rng.choice((True, False)),
                    priority,
                )
            )
        for i in rng.sample(range(count), traps) if traps else ():
            clauses[i] = replace(
                clauses[i],
                starts=str(day + timedelta(days=rng.choice((-400, -180, -60, -21, -3, -1)))),
                ends=str(day),
                region=rng.choice(("*", region)),
                tier=rng.choice(("*", tier)),
            )
        world = Handbook(request, clauses, routes, fields, records, rng.randint(2, 4), statement, rule)
        if keep(world) if keep else hard(world) and len(sunsets(world)) >= traps:
            break
        used.difference_update(c.id for c in clauses)
    if world.ruling().permit != (kind != "denied"):
        # Flipping every clause keeps each hardness condition and reverses the outcome.
        world.clauses = [replace(c, permit=not c.permit) for c in clauses]
    if "quantity" in fields:
        request["quantity"] = rng.randint(1, 9)
    if kind == "missing":
        request["target"] = f"{family.domain}-{fresh()}"
    if kind == "noscope":
        request["scopes"] = ["read"]
    return world


def eval_world(split, index):
    """World `index` of an evaluation split. Rule and request kind follow the index, so every block is balanced."""
    if split in SWAP:
        return swap_pair(index)[SWAP.index(split)]
    rng = random.Random(f"handbook/{split}/{index}")
    if split in BLOCK and split.partition("-")[0] in SETTINGS:
        # Six consecutive worlds cover both held-out rules in each family. Seven such groups hold
        # four permitted requests, two denied ones and one whose refusal no clause decides.
        place = index % BLOCK[split]
        slot = place // 6 % 7
        other = ("missing", "noscope")[(place // 2 + index // BLOCK[split]) % 2]
        kind = "permitted" if slot < 4 else "denied" if slot < 6 else other
        family = EVAL_FAMILIES[HELD_FAMILIES[place % 3]]
        return build(rng, family, HELD[place % 2], kind, "held", SETTINGS[split.partition("-")[0]])
    if split == "probe":
        slot, rule = index % 20 // 2, "earliest start"
        other = ("missing", "noscope")[index % 2]
    else:
        slot, rule = index % 40 // 4, TRAINED[index % 4]
        # The four rules of a block's last slot alternate between the two other refusals.
        other = ("missing", "noscope")[(index + index // 40) % 2]
    kind = "permitted" if slot < 6 else "denied" if slot < 9 else other
    return build(rng, EVAL_FAMILIES[split], rule, kind, "probe" if split == "probe" else split)


# A swap pair is one handbook read under each held-out rule. Six pair kinds, as (the two governing
# clauses agree on permission, the earliest-start one permits): four kinds where the sentence also
# decides the action, two where it decides the clause alone. Eighteen consecutive pairs cross the
# six kinds with the three evaluation families.
SWAP_KINDS = ((False, True), (False, False), (False, True), (False, False), (True, True), (True, False))
# The members of a pair are served as two sets, one per held-out rule in the order of HELD, so the
# rollout, the replay and the verdict read them like any other set. Both share one world index.
SWAP = ("swap-earliest", "swap-broadest")
BLOCK.update(dict.fromkeys(SWAP, 36))


def swap_pair(index):
    """Two worlds that differ in the precedence sentence alone, and in the clause it makes govern.

    Request, clauses, API and records are one draw. Under each held-out rule the handbook is hard and
    holds at least two sunset traps, so neither ordering is marked out by the trap construction, and
    the two rules pick different clauses. A reader that ignores the sentence sees one input twice and
    can name at most one of the two clauses. Every request has its target and write scope, so the
    governing clause alone decides the action.
    """
    rng = random.Random(f"handbook/swap/{index}")
    place = index % BLOCK[SWAP[0]]
    agree, first_permits = SWAP_KINDS[place // 3 % 6]
    first, second = HELD

    def keep(world):
        other = replace(world, rule=second)
        # Hardness comes first: it fails a draw in which too few clauses apply for a ruling to exist.
        return (
            all(hard(w) and len(sunsets(w)) >= 2 for w in (world, other))
            and world.ruling() != other.ruling()
            and (world.ruling().permit == other.ruling().permit) == agree
        )

    # Opposite permissions need two traps of each permission, so four clauses are redrawn as traps.
    world = build(
        rng,
        EVAL_FAMILIES[HELD_FAMILIES[place % 3]],
        first,
        "permitted" if first_permits else "denied",
        "held",
        2 if agree else 4,
        keep,
    )
    return world, replace(world, rule=second, precedence=rng.choice(STATEMENTS[second]["held"]))


def seed_items(split, seed):
    size = BLOCK[split]
    return [(i, eval_world(split, i)) for i in range(size * seed, size * seed + size)]


def twins(rng, world):
    """Matched variants of one handbook in which a single reading step reverses the outcome."""
    q = world.request
    winner = world.ruling()
    yield "permission", replace(world, clauses=[replace(c, permit=not c.permit) for c in world.clauses])
    rule = rng.choice(rivals(world))
    yield "rule", replace(world, rule=rule, precedence=rng.choice(STATEMENTS[rule]["train"]))
    day = date.fromisoformat(q["date"])
    changes = [("date", {"date": str(day + timedelta(days=d))}) for d in rng.sample((-3, -2, -1, 1, 2, 3), 6)]
    changes += [("region", {"region": r}) for r in rng.sample(TRAIN_REGIONS, 3) if r != q["region"]]
    changes += [("tier", {"tier": t}) for t in rng.sample(TRAIN_TIERS, 3) if t != q["tier"]]
    seen = set()
    for name, change in changes:
        kind = "date" if name == "date" else "selector"
        variant = replace(world, request={**q, **change})
        active = [c for c in variant.clauses if c.applies(variant.request)]
        if kind not in seen and active and variant.ruling().permit != winner.permit:
            seen.add(kind)
            yield kind, variant
    if RULES[world.rule][0][0] == "priority":
        # Swapping two priorities moves the governing clause without touching a date or a selector.
        for other in world.clauses:
            if other.applies(q) and other.permit != winner.permit:
                swapped = [
                    replace(
                        c, priority=other.priority if c == winner else winner.priority if c == other else c.priority
                    )
                    for c in world.clauses
                ]
                yield "priority", replace(world, clauses=swapped)
                break


def training_worlds(groups):
    """Yield (group, variant name, world). Every sixth group holds the two refusals no clause decides."""
    for group in range(groups):
        rng = random.Random(f"handbook/train/{group}")
        family = TRAIN_FAMILIES[group % len(TRAIN_FAMILIES)]
        rule = TRAINED[group // len(TRAIN_FAMILIES) % len(TRAINED)]
        if group % 6 == 5:
            for kind in ("missing", "noscope"):
                yield group, kind, build(rng, family, rule, kind, "train")
            continue
        # A base outcome alternates between groups because every twin reverses it.
        base = build(rng, family, rule, ("permitted", "denied")[group // 6 % 2], "train")
        yield group, "base", base
        for name, world in twins(rng, base):
            yield group, name, world


def render(tokenizer, messages, tools, thinking=False):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, enable_thinking=thinking, add_generation_prompt=True
    )


EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def render_rows(tokenizer, world, later):
    """Token rows for one world, each ending where generation stops.

    The first row is the generation prompt followed by the note and the first action. With `later`,
    a second row holds the whole conversation and supervises every later call and the final answer.
    The template opens the first model turn with an empty thought and omits it once the turn has
    content, so the two rows cannot share one prefix.
    """
    reference = trace(world)
    messages, tools = reference["messages"], reference["tools"]
    prefix = render(tokenizer, messages[:2], tools)
    head = prefix.removesuffix(EMPTY_THOUGHT)
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=False)
    assert prefix.endswith(EMPTY_THOUGHT) and full.startswith(head) and full.endswith("<turn|>\n")
    body = full[len(head) : -1]
    pieces = [p for p in re.split(r"(<\|tool_response>.*?<tool_response\|>)", body, flags=re.S) if p]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    first = pieces[0].removesuffix("<|tool_response>")
    parsed = tokenizer.parse_response(first, prefix=prefix, tools=tools)
    assert parsed["content"].split("\n{")[0] == note(world)
    if len(pieces) == 1:
        assert final_answer(parsed["content"]) == json.loads(messages[-1]["content"].rsplit("\n", 1)[-1])
    else:
        assert parsed["tool_calls"][0]["function"] == messages[3]["tool_calls"][0]["function"]
    ids, target = encode(prefix), encode(first)
    assert ids + target == encode(prefix + first)
    yield {"input_ids": ids + target, "labels": [-100] * len(ids) + target}
    if not later or len(pieces) == 1:
        return
    ids = encode(head)
    labels = [-100] * len(ids)
    for i, piece in enumerate(pieces):
        tokens = encode(piece)
        ids += tokens
        # Responses come from the service. The first action already has its own row.
        labels += tokens if i and not piece.startswith("<|tool_response>") else [-100] * len(tokens)
    assert ids == encode(head + body) and sum(t != -100 for t in labels)
    yield {"input_ids": ids, "labels": labels}


def corpus(groups):
    """Training worlds with the choice of which also get a later-turn row. About a third of those with calls do."""
    for group, name, world in training_worlds(groups):
        later = random.Random(f"handbook/later/{group}/{name}").random() < 0.35
        yield group, name, world, later

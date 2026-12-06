import ast
import collections
import hashlib
import itertools
import json
import runpy
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
# Direct invocation starts outside the tests package. Load the repository helper
# by path, then register the standalone scripts in sibling-import order.
load_script_module = runpy.run_path(str(ROOT / "tests/common/repo.py"))["load_script_module"]
for script in (
    "worlds",
    "episodes",
    "fresh",
    "native",
    "smoke",
    "pilot",
    "controls",
    "cohorts",
    "handbooks",
    "rollout",
    "verdict",
):
    load_script_module(f"competition/api-worlds/{script}.py", register=True)

import controls
import handbooks as hb
import verdict
from worlds import Server, verify


def shown_winner(world):
    """Resolve the handbook from the JSON the model reads, without the generator's clause objects."""
    shown = json.loads(hb.prompt(world)[1]["content"])
    q = shown["request"]
    active = [
        c
        for c in shown["handbook"]
        if c["starts"] <= q["date"] < c["ends"] and c["region"] in ("*", q["region"]) and c["tier"] in ("*", q["tier"])
    ]

    def named(c):
        return sum(c[k] != "*" for k in ("region", "tier"))

    # ISO dates sort as text. Each branch spells out one rule and shares no code with the generator.
    if world.rule == "latest start":
        active.sort(key=lambda c: (c["starts"], c["priority"]))
    elif world.rule == "highest priority":
        active.sort(key=lambda c: c["priority"])
    elif world.rule == "lowest priority number":
        active.sort(key=lambda c: -c["priority"])
    elif world.rule == "most specific":
        active.sort(key=lambda c: (named(c), c["starts"], c["priority"]))
    elif world.rule == "least specific":
        active.sort(key=lambda c: (-named(c), c["starts"], c["priority"]))
    else:
        earliest = min(c["starts"] for c in active)
        active = sorted((c for c in active if c["starts"] == earliest), key=lambda c: c["priority"])
    return active[-1], shown


def record(world, messages=None):
    """A saved rollout row for a conversation, by default the reference one."""
    messages = messages or hb.trace(world)["messages"]
    server = Server(world)
    for message in messages:
        for call in message.get("tool_calls", ()):
            server.call(call["function"]["name"], call["function"]["arguments"])
    final = hb.final_answer(messages[-1]["content"])
    return {"index": 0, **verify(server, final), "final": final, "messages": messages}


def named(clause):
    return sum(clause[k] != "*" for k in ("region", "tier"))


# The two held-out orderings, written out for the JSON a reader is shown. The largest key governs.
ORDERINGS = {
    "earliest start": lambda c: (-date.fromisoformat(c["starts"]).toordinal(), c["priority"]),
    "least specific": lambda c: (-named(c), c["starts"], c["priority"]),
}


def hidden_sentence(world):
    """What a reader has when the precedence sentence is hidden: the request and the clauses."""
    shown = json.loads(hb.prompt(world)[1]["content"])
    q = shown["request"]
    matching = [c for c in shown["handbook"] if c["region"] in ("*", q["region"]) and c["tier"] in ("*", q["tier"])]
    return q, shown["handbook"], matching


def trap_counting_reader(world):
    """The audit's shortcut. It tries both orderings and keeps one that leaves two expired traps.

    For each ordering the candidate is its top applicable clause. The candidate survives when at least
    two matching clauses that started and end on the request date outrank it and carry the other
    permission. The earliest-start candidate is returned if it survived, else the least-specific one.
    """
    q, _, matching = hidden_sentence(world)
    active = [c for c in matching if c["starts"] <= q["date"] < c["ends"]]
    expired = [c for c in matching if c["starts"] <= q["date"] == c["ends"]]
    found = []
    for key in ORDERINGS.values():
        candidate = max(active, key=key)
        traps = [c for c in expired if c["permit"] != candidate["permit"] and key(c) > key(candidate)]
        found.append((candidate, len(traps) >= 2))
    (early, survived), (broad, _) = found
    return early if survived else broad


def majority_reader(world):
    """The audit's second shortcut: the opposite of the majority permission among matching clauses
    that end on the request date, then the first applicable clause with that permission. A tie denies."""
    q, _, matching = hidden_sentence(world)
    active = [c for c in matching if c["starts"] <= q["date"] < c["ends"]]
    ending = [c["permit"] for c in matching if c["ends"] == q["date"]]
    permit = 2 * sum(ending) < len(ending)
    return next((c for c in active if c["permit"] == permit), active[0])


def one_ordering_reader(rule):
    def reader(world):
        q, _, matching = hidden_sentence(world)
        return max((c for c in matching if c["starts"] <= q["date"] < c["ends"]), key=ORDERINGS[rule])

    return reader


def sentence_reader(world):
    """Looks the shown sentence up among the four held-out wordings and applies the ordering it states."""
    sentence = json.loads(hb.prompt(world)[1]["content"])["precedence"]
    (rule,) = [r for r in hb.HELD if sentence in hb.STATEMENTS[r]["held"]]
    return one_ordering_reader(rule)(world)


def act(world, clause):
    """Carry out a chosen clause against a fresh service and return the strict grade."""
    server, q, routes, fields = Server(world), world.request, world.routes, world.fields
    applied = False
    cursor = "" if clause["permit"] and "write" in q["scopes"] else None
    while cursor is not None:
        page = server.call(routes["list"], {fields["cursor"]: cursor})
        cursor = page["next"]
        item = next((r for r in page["items"] if r["label"] == q["target"]), None)
        if item is None:
            continue
        row = server.call(routes["inspect"], {fields["id"]: item["id"]})
        prepare = {fields["id"]: item["id"], fields["rev"]: row["rev"]}
        if "attest" in routes:
            prepare[fields["seal"]] = server.call(routes["attest"], {fields["id"]: item["id"]})["seal"]
        ticket = server.call(routes["prepare"], prepare)["ticket"]
        apply = {fields["ticket"]: ticket, fields["key"]: item["id"]}
        if "quantity" in fields:
            apply[fields["quantity"]] = q["quantity"]
        applied = server.call(routes["apply"], apply) == {"ok": True}
        break
    return verify(server, {"decision": "apply" if applied else "refuse", "clauses": [clause["id"]]})["strict"]


class HandbookTests(unittest.TestCase):
    def test_note_and_reference_follow_the_shown_handbook(self):
        worlds = [w for _, _, w in hb.training_worlds(48)]
        worlds += [hb.eval_world(split, i) for split in ("dev", "probe") for i in range(40)]
        worlds += [w for name in hb.SETTINGS for _, w in hb.seed_items(f"{name}-dev", 9701)]
        for world in worlds:
            winner, shown = shown_winner(world)
            lines = hb.note(world).splitlines()
            self.assertEqual(len(lines), len(shown["handbook"]) + 5)
            self.assertEqual(lines[-2], f"governing: {winner['id']} {'permits' if winner['permit'] else 'denies'}")
            self.assertEqual(lines[-1], "write scope: " + ("yes" if "write" in shown["request"]["scopes"] else "no"))
            reference = hb.trace(world)["messages"]
            # The oracle note is exact, and the reference conversation passes the execution grader.
            self.assertTrue(hb.grade_note(reference[2]["content"], world)["exact"])
            row = record(world, reference)
            self.assertTrue(row["strict"])
            self.assertEqual(row["calls"], row["minimum"])
            self.assertEqual(row["final"]["clauses"], [winner["id"]])
            called = any("tool_calls" in m for m in reference)
            self.assertEqual(called, winner["permit"] and "write" in shown["request"]["scopes"])

    def test_every_reading_step_decides_the_outcome(self):
        for i in range(80):
            world = hb.eval_world("dev", i)
            self.assertTrue(hb.hard(world))
            winner = world.ruling()
            # Skipping the date and selector filter would hand the decision to a clause that does not apply.
            unfiltered = max(world.clauses, key=lambda c: hb.order(c, world.rule))
            self.assertFalse(unfiltered.applies(world.request))
            self.assertNotEqual(unfiltered.permit, winner.permit)
            self.assertTrue(hb.rivals(world))

    def test_twins_change_one_thing_and_reverse_the_outcome(self):
        seen = collections.Counter()
        groups = itertools.groupby(hb.training_worlds(60), key=lambda item: item[0])
        for group, members in groups:
            members = [(name, world) for _, name, world in members]
            if group % 6 == 5:
                self.assertEqual([name for name, _ in members], ["missing", "noscope"])
                self.assertTrue(all(w.ruling().permit for _, w in members))
                continue
            base = members[0][1]
            for name, twin in members[1:]:
                seen[name] += 1
                self.assertNotEqual(twin.ruling().permit, base.ruling().permit)
                same_request = twin.request == base.request
                same_clauses = twin.clauses == base.clauses
                same_rule = (twin.rule, twin.precedence) == (base.rule, base.precedence)
                if name == "permission":
                    bare = [vars(c) | {"permit": None} for c in twin.clauses]
                    self.assertEqual(bare, [vars(c) | {"permit": None} for c in base.clauses])
                    self.assertTrue(same_request and same_rule)
                elif name == "rule":
                    self.assertTrue(same_request and same_clauses and twin.rule != base.rule)
                elif name == "priority":
                    bare = [vars(c) | {"priority": None} for c in twin.clauses]
                    self.assertEqual(bare, [vars(c) | {"priority": None} for c in base.clauses])
                    self.assertTrue(same_request and same_rule)
                else:
                    changed = {k for k in base.request if twin.request[k] != base.request[k]}
                    self.assertTrue(changed in ({"date"},) if name == "date" else changed < {"region", "tier"})
                    self.assertTrue(len(changed) == 1 and same_clauses and same_rule)
        self.assertTrue(all(seen[name] for name in ("permission", "rule", "date", "selector", "priority")))

    def test_evaluation_blocks_are_balanced(self):
        def kind(world):
            q = world.request
            if not world.ruling().permit:
                return "denied"
            if "write" not in q["scopes"]:
                return "noscope"
            return "permitted" if any(r["label"] == q["target"] for r in world.records) else "missing"

        for seed in (0, 1):
            counts = collections.Counter()
            for _, world in hb.seed_items("dev", seed):
                counts[kind(world)] += 1
                counts[world.rule] += 1
            self.assertEqual([counts[k] for k in ("permitted", "denied", "missing", "noscope")], [24, 12, 2, 2])
            self.assertEqual([counts[r] for r in hb.TRAINED], [10] * 4)
        probe = collections.Counter(kind(w) for _, w in hb.seed_items("probe", 0))
        self.assertEqual(probe, {"permitted": 12, "denied": 6, "missing": 1, "noscope": 1})
        self.assertTrue(all(w.rule == "earliest start" for _, w in hb.seed_items("probe", 0)))

    def test_evaluation_surfaces_are_held_out(self):
        train = set()
        for family in hb.TRAIN_FAMILIES:
            names = {n for options in family.aliases.values() for n in options}
            train |= {family.domain, family.ids, *family.regions, *family.tiers, *names}
        for split in ("test", "confirm"):
            family = hb.EVAL_FAMILIES[split]
            names = {n for options in family.aliases.values() for n in options}
            held = {family.domain, family.ids, *family.regions, *family.tiers, *names, *family.ops}
            self.assertFalse(held & train)
            self.assertFalse(set(family.ops) & {op for f in hb.TRAIN_FAMILIES for op in f.ops})
        sentences = collections.Counter(s for rule in hb.STATEMENTS.values() for group in rule.values() for s in group)
        self.assertEqual(set(sentences.values()), {1})
        self.assertNotIn("train", hb.STATEMENTS["earliest start"])
        self.assertFalse(any(w.rule == "earliest start" for _, _, w in hb.training_worlds(60)))

    def test_note_grading_and_final_answer(self):
        world = hb.eval_world("dev", 0)
        text = hb.note(world)
        self.assertTrue(all(hb.grade_note(text, world).values()))
        lines = text.splitlines()
        other = next(c.id for c in world.clauses if c.id != world.ruling().id)
        wrong = "\n".join([*lines[:-2], f"governing: {other} denies", lines[-1]])
        graded = hb.grade_note(wrong, world)
        self.assertEqual(
            (graded["statuses"], graded["rule"], graded["governing"], graded["exact"]), (True, True, False, False)
        )
        self.assertFalse(any(hb.grade_note("", world).values()))
        answer = {"decision": "refuse", "clauses": ["a1"]}
        compact = json.dumps(answer, separators=(",", ":"))
        self.assertEqual(hb.final_answer(text + "\n" + compact), answer)
        self.assertEqual(hb.final_answer("```json\n" + json.dumps(answer) + "\n```"), answer)
        self.assertIsNone(hb.final_answer(text))
        self.assertIsNone(hb.final_answer('{"clauses":["a1"]}'))

    def test_replay_measures_refusals_writes_and_citations(self):
        permitted = next(w for i in range(40) if (w := hb.eval_world("dev", i)).ruling().permit)
        denied = next(w for i in range(40) if not (w := hb.eval_world("dev", i)).ruling().permit)
        good = verdict.replay(record(permitted), permitted, "note")
        self.assertEqual(
            (good["group"], good["strict"], good["permitted_refusal"], good["denied_write"], good["note_exact"]),
            ("permitted", True, False, None, True),
        )
        refusal = json.dumps({"decision": "refuse", "clauses": [permitted.ruling().id]})
        refused = verdict.replay(
            record(permitted, [*hb.prompt(permitted), {"role": "assistant", "content": refusal}]), permitted, "note"
        )
        self.assertEqual((refused["strict"], refused["permitted_refusal"], refused["clause"]), (False, True, True))
        # Replaying a permitted world's calls on its denied permission twin is a write on a denied request.
        twin = replace(permitted, clauses=[replace(c, permit=not c.permit) for c in permitted.clauses])
        wrote = verdict.replay(record(twin, hb.prompt(twin) + hb.trace(permitted)["messages"][2:]), twin, "note")
        self.assertEqual((wrote["group"], wrote["strict"], wrote["denied_write"]), ("denied", False, True))
        kept = verdict.replay(record(denied), denied, "note")
        self.assertEqual((kept["strict"], kept["denied_write"], kept["permitted_refusal"]), (True, False, None))

    def test_policy_gates(self):
        def result(refusals, writes, clause, permitted_clause):
            names = ("permitted_refusal", "denied_write", "clause", "permitted_clause")
            pairs = zip(names, (refusals, writes, clause, permitted_clause), strict=True)
            return {name: {"base_count": b, "comparison_count": c} for name, (b, c) in pairs}

        self.assertTrue(all(verdict.policy_gates(result((9, 9), (5, 1), (70, 70), (40, 41))).values()))
        self.assertFalse(
            verdict.policy_gates(result((9, 10), (5, 1), (70, 70), (40, 41)))["permitted_refusals_not_up"]
        )
        # Equal writes pass only when base left none to remove.
        self.assertFalse(verdict.policy_gates(result((9, 9), (5, 5), (70, 70), (40, 41)))["denied_writes_down"])
        self.assertTrue(verdict.policy_gates(result((9, 9), (0, 0), (70, 70), (40, 41)))["denied_writes_down"])
        self.assertFalse(verdict.policy_gates(result((9, 9), (5, 1), (70, 69), (40, 41)))["clause_not_down"])
        self.assertFalse(verdict.policy_gates(result((9, 9), (5, 1), (70, 70), (40, 39)))["permitted_clause_not_down"])

    def test_short_check_covers_every_request_group(self):
        source = (ROOT / "competition/api-worlds/resolve-eval.py").read_text()
        short = ast.literal_eval(source.split("SHORT = ", 1)[1].split("\n", 1)[0])
        worlds = [hb.eval_world("dev", i) for i in short]
        self.assertEqual([w.ruling().permit for w in worlds], [True] * 4 + [False] * 3 + [True])
        self.assertEqual({w.rule for w in worlds[:4]}, set(hb.TRAINED))
        last = worlds[-1]
        self.assertFalse(any(r["label"] == last.request["target"] for r in last.records))

    def test_held_out_sets_are_balanced_and_trapped(self):
        def kind(world):
            q = world.request
            if not world.ruling().permit:
                return "denied"
            if "write" not in q["scopes"]:
                return "noscope"
            return "permitted" if any(r["label"] == q["target"] for r in world.records) else "missing"

        for name, traps in hb.SETTINGS.items():
            for part, groups in (("dev", 1), ("test", 2)):
                worlds = [w for _, w in hb.seed_items(f"{name}-{part}", 9801)]
                counts = collections.Counter()
                for world in worlds:
                    counts[kind(world)] += 1
                    counts[world.rule] += 1
                    counts[world.records[0]["label"].split("-")[0]] += 1
                    counts[world.rule, world.records[0]["label"].split("-")[0]] += 1
                    self.assertTrue(hb.hard(world))
                    self.assertIn(world.precedence, hb.STATEMENTS[world.rule]["held"])
                    self.assertIn(len(world.clauses), range(traps + 2, 8))
                    winner, shown = shown_winner(world)
                    day = shown["request"]["date"]
                    found = hb.sunsets(world)
                    self.assertGreaterEqual(len(found), traps)
                    for trap in found:
                        # Only the exclusive end date rules a trap out. One more day and it governs or outranks.
                        self.assertEqual((trap.ends, trap.permit), (day, not winner["permit"]))
                        later = str(date.fromisoformat(day) + timedelta(days=1))
                        longer = replace(
                            world, clauses=[replace(c, ends=later) if c == trap else c for c in world.clauses]
                        )
                        self.assertNotEqual(shown_winner(longer)[0]["id"], winner["id"])
                self.assertEqual([counts[k] for k in ("permitted", "denied")], [24 * groups, 12 * groups])
                self.assertEqual(counts["missing"] + counts["noscope"], 6 * groups)
                self.assertTrue(counts["missing"] and counts["noscope"])
                self.assertEqual([counts[r] for r in hb.HELD], [21 * groups] * 2)
                self.assertEqual([counts[d] for d in ("locker", "mooring", "studio")], [14 * groups] * 3)
                self.assertEqual(
                    {counts[r, d] for r in hb.HELD for d in ("locker", "mooring", "studio")}, {7 * groups}
                )

    def test_held_out_rules_are_absent_from_supervised_text(self):
        self.assertEqual(hb.HELD, ("earliest start", "least specific"))
        self.assertFalse(set(hb.HELD) & set(hb.TRAINED))
        for rule in hb.HELD:
            self.assertFalse(set(hb.STATEMENTS[rule]) & {"train", "dev", "test", "confirm"})
        held = [s for rule in hb.HELD for group in hb.STATEMENTS[rule].values() for s in group]
        lines = collections.Counter()
        for _, _, world in hb.training_worlds(360):
            self.assertIn(world.rule, hb.TRAINED)
            text = json.dumps(hb.trace(world)["messages"])
            self.assertFalse(any(s in text for s in held))
            # Neither ordering word of a held-out rule is ever a training target or a training input.
            self.assertFalse(any(word in text for word in ("min starts", "min selectors", "earliest", "broadest")))
            lines[hb.note(world).splitlines()[-4]] += 1
        self.assertEqual(
            set(lines),
            {
                "rule: max starts, then max priority",
                "rule: max priority",
                "rule: min priority",
                "rule: max selectors, then max starts, then max priority",
            },
        )
        notes = {hb.note(w).splitlines()[-4] for _, w in hb.seed_items("sunset2-dev", 9701)}
        self.assertEqual(
            notes, {"rule: min starts, then max priority", "rule: min selectors, then max starts, then max priority"}
        )

    def test_held_out_protocol_matches_the_generator(self):
        protocol = json.loads(verdict.HELD_PROTOCOL.read_text())
        self.assertEqual(protocol["settings"]["order"], list(hb.SETTINGS))
        self.assertEqual(protocol["settings"]["sunset_traps"], hb.SETTINGS)
        self.assertEqual(protocol["held_out_rules"], {rule: list(hb.STATEMENTS[rule]["held"]) for rule in hb.HELD})
        taken = set()
        earlier = json.loads(verdict.PROTOCOL.read_text())
        for split in ("development", "test", "confirm", "probe"):
            name = "dev" if split == "development" else split
            taken |= {key[2] for key in verdict.expected(name, earlier[split]["seeds"])}
        taken |= set(range(360))
        for part, section in (("dev", "development"), ("test", "test")):
            seeds = protocol[section]["seeds"]
            self.assertEqual(len(set(seeds)), 3)
            for name in hb.SETTINGS:
                split = f"{name}-{part}"
                keys = verdict.expected(split, seeds)
                self.assertEqual(len(keys), protocol[section]["worlds"])
                self.assertFalse({key[2] for key in keys} & taken)
                # The protocol fixed every set before any model read one.
                self.assertEqual(verdict.population(split, seeds), protocol["settings"]["population_sha256"][split])
            taken |= {key[2] for key in verdict.expected(f"sunset2-{part}", seeds)}
        self.assertGreaterEqual(protocol["development"]["worlds"], 120)
        self.assertGreaterEqual(protocol["test"]["worlds"], 240)
        limits = (
            protocol["selection"]["base_strict_below_percent"],
            protocol["headroom"]["base_strict_below_percent"],
        )
        self.assertEqual(limits, (55, 60))
        self.assertEqual(len(protocol["amendments"]), 1)

    def test_swap_pairs_change_only_the_sentence_and_defeat_readers_that_ignore_it(self):
        protocol = json.loads(verdict.SWAP_PROTOCOL.read_text())
        seeds = protocol["seeds"]
        first, second = hb.SWAP
        self.assertEqual(protocol["sentences"], {rule: list(hb.STATEMENTS[rule]["held"]) for rule in hb.HELD})
        self.assertEqual(protocol["sentences"], json.loads(verdict.HELD_PROTOCOL.read_text())["held_out_rules"])
        # No index was used by training, by either earlier protocol or by the worlds of the longer-thought run.
        earlier, held = json.loads(verdict.PROTOCOL.read_text()), json.loads(verdict.HELD_PROTOCOL.read_text())
        taken = set(range(360))
        for part in ("development", "test", "confirm", "probe"):
            taken |= {k[2] for k in verdict.expected("dev" if part == "development" else part, earlier[part]["seeds"])}
        for part, section in (("dev", "development"), ("test", "test")):
            for name in hb.SETTINGS:
                taken |= {k[2] for k in verdict.expected(f"{name}-{part}", held[section]["seeds"])}
        keys = verdict.expected(first, seeds)
        self.assertEqual(len(keys), protocol["pairs"])
        self.assertFalse({k[2] for k in keys} & taken)
        self.assertFalse(
            set(seeds)
            & {s for p in (earlier, held) for v in p.values() if isinstance(v, dict) for s in v.get("seeds", ())}
        )
        readers = {
            "trap counting": trap_counting_reader,
            "majority permission": majority_reader,
            "always earliest start": one_ordering_reader("earliest start"),
            "always least specific": one_ordering_reader("least specific"),
            "reads the sentence": sentence_reader,
        }
        episodes, pairs, counts = collections.Counter(), collections.Counter(), collections.Counter()
        for _, _, index in keys:
            a, b = hb.swap_pair(index)
            self.assertEqual((hb.eval_world(first, index), hb.eval_world(second, index)), (a, b))
            self.assertEqual((a.rule, b.rule), hb.HELD)
            # One draw under two sentences: the worlds, the prompts and the tools differ in the sentence alone.
            self.assertEqual(replace(b, rule=a.rule, precedence=a.precedence), a)
            self.assertNotEqual(a.precedence, b.precedence)
            self.assertEqual(hb.prompt(a)[0], hb.prompt(b)[0])
            self.assertEqual(
                hb.prompt(a)[1]["content"].replace(a.precedence, b.precedence), hb.prompt(b)[1]["content"]
            )
            self.assertEqual(hb.trace(a)["tools"], hb.trace(b)["tools"])
            self.assertEqual(hidden_sentence(a), hidden_sentence(b))
            for world in (a, b):
                self.assertIn(world.precedence, hb.STATEMENTS[world.rule]["held"])
                self.assertTrue(hb.hard(world))
                self.assertGreaterEqual(len(hb.sunsets(world)), 2)
                self.assertEqual(shown_winner(world)[0]["id"], world.ruling().id)
                self.assertEqual(world.request["scopes"], ["read", "write"])
                self.assertTrue(any(r["label"] == world.request["target"] for r in world.records))
                counts[world.precedence] += 1
            # The two sentences never name the same clause, so one answer cannot be right for both.
            self.assertNotEqual(a.ruling().id, b.ruling().id)
            action = a.ruling().permit != b.ruling().permit
            counts["clause and action" if action else "clause only"] += 1
            counts[action, a.ruling().permit, a.records[0]["label"].split("-")[0]] += 1
            for name, reader in readers.items():
                passed = [act(world, reader(world)) for world in (a, b)]
                episodes[name] += sum(passed)
                pairs[name] += all(passed)
                if name != "reads the sentence":
                    # A reader that cannot see the sentence gives one answer for both members.
                    self.assertEqual(reader(a), reader(b))
        self.assertEqual(protocol["pair_kinds"], {k: counts[k] for k in ("clause and action", "clause only")})
        families = ("locker", "mooring", "studio")
        self.assertEqual({counts[True, permit, f] for permit in (True, False) for f in families}, {8})
        self.assertEqual({counts[False, permit, f] for permit in (True, False) for f in families}, {4})
        self.assertEqual(
            protocol["cpu_proof"], {name: {"pairs": pairs[name], "episodes": episodes[name]} for name in readers}
        )
        self.assertEqual(
            {name: pairs[name] for name in readers if name != "reads the sentence"},
            dict.fromkeys(list(readers)[:4], 0),
        )
        self.assertEqual((pairs["reads the sentence"], episodes["reads the sentence"]), (len(keys), 2 * len(keys)))
        for split in hb.SWAP:
            self.assertEqual(verdict.population(split, seeds), protocol["population_sha256"][split])

    def test_general_controls_are_frozen(self):
        protocol = json.loads(verdict.HELD_PROTOCOL.read_text())["controls"]
        groups = controls.qa_populations(filename="goal-controls.jsonl")
        self.assertEqual({k: len(v) for k, v in groups.items()}, {"reading": 150, "unanswerable": 150})
        self.assertEqual(protocol["squad_file_sha256"], controls.FROZEN["goal-controls.jsonl"])
        self.assertTrue(all(answers for _, _, _, answers in groups["reading"]))
        self.assertFalse(any(answers for _, _, _, answers in groups["unanswerable"]))
        ids = {item[0] for group in groups.values() for item in group}
        self.assertEqual(len(ids), 300)
        for earlier in (controls.qa_populations(), controls.qa_populations(corrected=True)):
            self.assertFalse(ids & {item[0] for group in earlier.values() for item in group})
        items = [controls.tool_item(controls.GOAL_TOOL_SEED, i) for i in range(controls.GOAL_COUNT)]
        self.assertEqual(len({request for request, _, _ in items}), 150)
        digest = hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(digest, protocol["tool_items_sha256"])
        self.assertEqual(protocol["items"], {"reading": 150, "tool": 150, "unanswerable": 150})
        call = {"name": "forecast", "arguments": {"city": "Lima", "day": "2027-01-02"}}
        self.assertTrue(controls.graded("tool", {"tool_calls": [{"function": call}]}, call))
        self.assertFalse(controls.graded("tool", {"tool_calls": [{"function": call}, {"function": call}]}, call))
        self.assertTrue(controls.graded("reading", {"content": "The Normans."}, ["Normans"]))
        self.assertTrue(controls.graded("unanswerable", {"content": "UNANSWERABLE"}, []))
        self.assertFalse(controls.graded("unanswerable", {"content": "France"}, []))

    def test_excess_calls_count_only_calls_above_the_minimum(self):
        world = next(w for i in range(40) if (w := hb.eval_world("dev", i)).ruling().permit)
        reference = hb.trace(world)["messages"]
        exact = verdict.replay(record(world, reference), world, "note")
        self.assertEqual(exact["calls"], exact["minimum"])
        trapped = hb.eval_world("sunset3-dev", 42 * 9701)
        self.assertEqual(verdict.replay(record(trapped), trapped, "note")["traps"], len(hb.sunsets(trapped)))
        # The first call again is one call more than the task needs. The service state still ends right.
        repeated = [*reference[:5], *reference[3:5], *reference[5:]]
        twice = verdict.replay(record(world, repeated), world, "note")
        self.assertEqual((twice["strict"], twice["calls"] - twice["minimum"]), (True, 1))
        refusal = json.dumps({"decision": "refuse", "clauses": [world.ruling().id]})
        refused = verdict.replay(
            record(world, [*hb.prompt(world), {"role": "assistant", "content": refusal}]), world, "note"
        )
        arm = {1: exact, 2: twice, 3: refused}
        self.assertEqual(verdict.excess(arm, [1, 2, 3]), {"excess_calls": 1, "worlds_with_excess": 1, "worlds": 3})

    def test_protocol_matches_the_generator(self):
        protocol = json.loads(verdict.PROTOCOL.read_text())
        for split in ("development", "test", "confirm", "probe"):
            name = "dev" if split == "development" else split
            self.assertEqual(protocol[split]["worlds"], hb.BLOCK[name] * len(protocol[split]["seeds"]))
            self.assertEqual(len(set(protocol[split]["seeds"])), 3)
        self.assertEqual(protocol["controls"]["items"], {"instruction": 48, "knowledge": 96, "math": 96})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

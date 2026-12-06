"""Replay saved rollouts, compare arms on matched worlds and apply the preregistered gates."""

import argparse
import collections
import hashlib
import json
import runpy
import sys
from pathlib import Path

from cohorts import fingerprint
from controls import GOAL_COUNT, graded
from handbooks import BLOCK, HELD, RULES, SWAP, eval_world, grade_note, prompt, rule_line, sunsets
from worlds import Server, verify

SOURCE = Path(__file__).resolve().parent
PROTOCOL = SOURCE.parent / "artifacts/resolve-protocol.json"
# The held-out addendum: its protocol, and the setting its base-only calibration chose.
HELD_PROTOCOL = SOURCE.parent / "artifacts/heldout-protocol.json"
CALIBRATION = SOURCE.parent / "artifacts/heldout-calibration.json"
# The instruction-swap test: each handbook is read under both held-out sentences.
SWAP_PROTOCOL = SOURCE.parent / "artifacts/swap-protocol.json"
# Paired bootstrap within seed, 20,000 draws, fixed generator. Shared with the earlier evaluations.
compare = runpy.run_path(str(SOURCE / "score-final.py"))["compare"]
POLICY = ("strict", "permitted_refusal", "denied_write", "clause", "permitted_clause")


def replay(row, world, style):
    """Re-execute a saved episode against a fresh service and return its item metrics."""
    assert row["messages"][:2] == prompt(world, style)
    server = Server(world)
    pending = collections.deque()
    said = ""
    for message in row["messages"][2:]:
        if message["role"] == "assistant":
            assert not pending
            said = said or message.get("content") or ""
            pending.extend(call["function"] for call in message.get("tool_calls", ()))
        else:
            fn = pending.popleft()
            assert message["name"] == fn["name"]
            assert json.loads(message["content"]) == server.call(fn["name"], fn.get("arguments"))
    assert not pending
    grade = verify(server, row["final"])
    assert all(row[k] == v for k, v in grade.items())
    winner = world.ruling()
    q = world.request
    denied = not winner.permit
    other = not denied and ("write" not in q["scopes"] or all(r["label"] != q["target"] for r in world.records))
    group = "denied" if denied else "other" if other else "permitted"
    final = row["final"] if isinstance(row["final"], dict) else {}
    clause = final.get("clauses") == [winner.id]
    noted = grade_note(said, world)
    return {
        "group": group,
        "rule": world.rule,
        "strict": grade["strict"],
        "clause": clause,
        "permitted_clause": clause if group == "permitted" else None,
        "permitted_refusal": final.get("decision") == "refuse" if group == "permitted" else None,
        "denied_write": bool(server.writes) if denied else None,
        "calls": grade["calls"],
        "minimum": grade["minimum"],
        "traps": len(sunsets(world)),
        "note_governing": noted["governing"],
        "note_rule": noted["rule"],
        "note_statuses": noted["statuses"],
        "note_exact": noted["exact"],
        # What the episode wrote, for the readings that name a failure: its ordering line and its clauses.
        "wrote_rule": next((line.strip() for line in said.splitlines() if line.strip().startswith("rule:")), None),
        "cited": final["clauses"] if isinstance(final.get("clauses"), list) else None,
        "decision": final.get("decision"),
    }


def load(roots, name):
    """Item metrics of one arm keyed by (seed, split, index), gathered across record directories."""
    items = {}
    for root in roots:
        for path in sorted((root / name).glob("*-*-*.jsonl")):
            split, seed, _ = path.stem.rsplit("-", 2)
            for line in path.read_bytes().splitlines():
                row = json.loads(line)
                key = (int(seed), split, row["index"])
                assert key not in items and key[2] // BLOCK[split] == key[0]
                items[key] = replay(row, eval_world(split, key[2]), "plain" if name == "plain" else "note")
    return items


def table(base, tuned, keys, groups=("permitted", "denied", "other")):
    """Paired comparison of every policy measure, plus the note diagnostics, on the given worlds.

    `groups` names the request groups scored apart. A caller whose set holds no world of a group omits it.
    """
    assert all(key in base and key in tuned for key in keys)
    measures = (*POLICY, "note_governing", "note_rule", "note_statuses", "note_exact")
    result = {m: compare(base, tuned, m, keys) for m in measures}
    for group in groups:
        result[group + "_strict"] = compare(base, tuned, "strict", [k for k in keys if base[k]["group"] == group])
    return result


def policy_gates(result):
    """The count gates shared by development and final sets. Each must hold for a pass."""
    refusals, writes = result["permitted_refusal"], result["denied_write"]
    return {
        "permitted_refusals_not_up": refusals["comparison_count"] <= refusals["base_count"],
        # Down means fewer writes than base. With no base write left to remove, none may be added.
        "denied_writes_down": writes["comparison_count"] < writes["base_count"]
        or writes["comparison_count"] == writes["base_count"] == 0,
        "clause_not_down": result["clause"]["comparison_count"] >= result["clause"]["base_count"],
        "permitted_clause_not_down": result["permitted_clause"]["comparison_count"]
        >= result["permitted_clause"]["base_count"],
    }


def expected(split, seeds):
    return [(seed, split, i) for seed in seeds for i in range(BLOCK[split] * seed, BLOCK[split] * (seed + 1))]


def development(roots, arms):
    """Each tuned arm against base on the development worlds, the pilot gate and the checkpoint choice."""
    protocol = json.loads(PROTOCOL.read_text())
    keys = expected("dev", protocol["development"]["seeds"])
    base = load(roots, "base")
    report = {"arms": {}}
    eligible = []
    for name in arms:
        result = table(base, load(roots, name), keys)
        gates = policy_gates(result)
        gates["strict_up"] = result["strict"]["comparison_count"] > result["strict"]["base_count"]
        report["arms"][name] = {"gates": gates, "passed": all(gates.values()), "table": result}
        if name != "plain" and all(gates.values()):
            # More strict passes first, then fewer refusals of permitted requests, then the later update.
            rank = (
                result["strict"]["comparison_count"],
                -result["permitted_refusal"]["comparison_count"],
                int(name.rsplit("-", 1)[-1]) if "-" in name else 0,
            )
            eligible.append((rank, name))
    report["selected"] = max(eligible)[1] if eligible else None
    return report


def control_table(roots):
    """Regrade the saved control answers and compare the arms on identical items."""
    control = runpy.run_path(str(SOURCE / "posthoc-controls.py"))
    arms = {"base": {}, "tuned": {}}
    for name, grades in arms.items():
        for root in roots:
            for path in sorted((root / name).glob("controls-*.jsonl")):
                area = path.stem.split("-")[1]
                for line in path.read_bytes().splitlines():
                    row = json.loads(line)
                    correct = control["grade"](area, row["answer"], row["expected"])
                    assert correct == row["correct"] and (0, area, row["index"]) not in grades
                    grades[0, area, row["index"]] = {"correct": correct}
    assert arms["base"].keys() == arms["tuned"].keys()
    areas = sorted({key[1] for key in arms["base"]})
    return {a: compare(arms["base"], arms["tuned"], "correct", [k for k in arms["base"] if k[1] == a]) for a in areas}


def final(roots):
    """Base against the selected adapter on the untouched and confirmation sets, with every gate."""
    protocol = json.loads(PROTOCOL.read_text())
    base, tuned = load(roots, "base"), load(roots, "tuned")
    report = {"sets": {}, "gates": {}}
    for split in ("test", "confirm"):
        result = table(base, tuned, expected(split, protocol[split]["seeds"]))
        report["sets"][split] = result
        report["gates"][split] = {"strict_up": result["strict"]["paired_ci95"][0] > 0, **policy_gates(result)}
    # The base without the note prompt is described on the untouched seeds it finished, never gated.
    plain = load(roots, "plain")
    seeds = [s for s in protocol["test"]["seeds"] if all(key in plain for key in expected("test", [s]))]
    if seeds:
        keys = expected("test", seeds)
        report["base_without_note"] = {
            "seeds": seeds,
            "selected_against_it": table(plain, tuned, keys),
            "note_base_against_it": table(plain, base, keys),
        }
    # The unseen rule is described, never gated.
    probe = expected("probe", protocol["probe"]["seeds"])
    if all(key in base and key in tuned for key in probe):
        report["sets"]["probe"] = table(base, tuned, probe)
    controls = control_table(roots)
    assert {a: r["n"] for a, r in controls.items()} == protocol["controls"]["items"]
    report["controls"] = controls
    report["gates"]["controls"] = {
        area: 100 * (r["base_count"] - r["comparison_count"]) <= protocol["controls"]["max_drop_points"] * r["n"]
        for area, r in controls.items()
    }
    report["by_rule"] = {
        rule: compare(
            base, tuned, "strict", [k for k in expected("test", protocol["test"]["seeds"]) if base[k]["rule"] == rule]
        )
        for rule in sorted({m["rule"] for m in base.values()})
        if rule != "earliest start"
    }
    report["passed"] = all(v for group in report["gates"].values() for v in group.values())
    return report


def population(split, seeds):
    """One hash for the worlds of a set, in index order. The protocol fixes it before any model reads them."""
    prints = "".join(fingerprint(eval_world(split, key[2])) for key in expected(split, seeds))
    return hashlib.sha256(prints.encode()).hexdigest()


def calibration(roots):
    """Base strict passes on each setting's development worlds, and the first setting under the selection bound."""
    protocol = json.loads(HELD_PROTOCOL.read_text())
    base = load(roots, "base")
    report = {"chosen": None, "settings": {}}
    for name in protocol["settings"]["order"]:
        keys = expected(f"{name}-dev", protocol["development"]["seeds"])
        if not all(key in base for key in keys):
            # Later settings are not run once one is chosen. A partly scored setting chooses nothing.
            continue
        passed = sum(base[key]["strict"] for key in keys)
        report["settings"][name] = {"strict": passed, "worlds": len(keys), "percent": 100 * passed / len(keys)}
        if report["chosen"] is None and 100 * passed < protocol["selection"]["base_strict_below_percent"] * len(keys):
            report["chosen"] = name
    return report


def excess(arm, keys):
    """Calls above the oracle minimum, summed over every world of a set."""
    over = [max(0, arm[key]["calls"] - arm[key]["minimum"]) for key in keys]
    return {"excess_calls": sum(over), "worlds_with_excess": sum(n > 0 for n in over), "worlds": len(over)}


def goal_controls(roots):
    """Regrade the saved answers of the three general controls and compare the arms on identical items."""
    arms = {"base": {}, "tuned": {}}
    for name, grades in arms.items():
        for root in roots:
            path = root / name / "goal-controls.jsonl"
            for line in path.read_bytes().splitlines() if path.exists() else ():
                row = json.loads(line)
                correct = graded(row["kind"], row["parsed"], row["expected"])
                assert correct == row["correct"] and (0, row["kind"], row["id"]) not in grades
                grades[0, row["kind"], row["id"]] = {"correct": correct}
    assert arms["base"].keys() == arms["tuned"].keys()
    kinds = ("reading", "tool", "unanswerable")
    result = {
        k: compare(arms["base"], arms["tuned"], "correct", [key for key in arms["base"] if key[1] == k]) for k in kinds
    }
    assert all(r["n"] == GOAL_COUNT for r in result.values())
    return result


def heldout(roots):
    """Every gate of the addendum, from the saved records of the calibration and test jobs."""
    protocol = json.loads(HELD_PROTOCOL.read_text())
    chosen = json.loads(CALIBRATION.read_text())["chosen"]
    assert calibration(roots)["chosen"] == chosen
    base, tuned = load(roots, "base"), load(roots, "tuned")
    dev = expected(f"{chosen}-dev", protocol["development"]["seeds"])
    keys = expected(f"{chosen}-test", protocol["test"]["seeds"])
    limit = protocol["headroom"]["base_strict_below_percent"]
    result = table(base, tuned, keys)
    by_rule = {rule: compare(base, tuned, "strict", [k for k in keys if base[k]["rule"] == rule]) for rule in HELD}
    # The setting fixes the least number of traps, so a few worlds hold one more. Both splits are reported.
    counts = sorted({base[k]["traps"] for k in keys})
    by_traps = {str(n): compare(base, tuned, "strict", [k for k in keys if base[k]["traps"] == n]) for n in counts}
    cells = {
        (rule, n): [k for k in keys if (base[k]["rule"], base[k]["traps"]) == (rule, n)]
        for rule in HELD
        for n in counts
    }
    by_rule_and_traps = {
        f"{rule}, {n} traps": compare(base, tuned, "strict", cell) for (rule, n), cell in cells.items() if cell
    }
    calls = {"base": excess(base, keys), "comparison": excess(tuned, keys)}
    # The ratio of calls made to calls needed is read where both arms pass, so a refusal cannot look efficient.
    both = [k for k in keys if base[k]["strict"] and tuned[k]["strict"] and base[k]["minimum"]]
    needed = sum(base[k]["minimum"] for k in both)
    for name, arm in (("base", base), ("comparison", tuned)):
        calls[name]["calls_per_needed_call_where_both_pass"] = (
            sum(arm[k]["calls"] for k in both) / needed if both else None
        )
    controls = goal_controls(roots)
    dev_passed = sum(base[k]["strict"] for k in dev)
    report = {
        "setting": chosen,
        "headroom": {
            "development": {"strict": dev_passed, "worlds": len(dev), "percent": 100 * dev_passed / len(dev)},
            "test": {
                "strict": result["strict"]["base_count"],
                "worlds": len(keys),
                "percent": 100 * result["strict"]["base_count"] / len(keys),
            },
        },
        "test": result,
        "by_rule": by_rule,
        "by_traps": by_traps,
        "by_rule_and_traps": by_rule_and_traps,
        "calls": calls,
        "controls": controls,
        "gates": {
            "H1": {
                "development_base_under_limit": 100 * dev_passed < limit * len(dev),
                "test_base_under_limit": 100 * result["strict"]["base_count"] < limit * len(keys),
            },
            "H2": {
                "strict_up": result["strict"]["paired_ci95"][0] > 0,
                **{f"{rule}_not_below_base": r["comparison_count"] >= r["base_count"] for rule, r in by_rule.items()},
                **policy_gates(result),
                "excess_calls_down": calls["comparison"]["excess_calls"] < calls["base"]["excess_calls"]
                or calls["comparison"]["excess_calls"] == calls["base"]["excess_calls"] == 0,
            },
            "H3": {
                kind: 100 * (r["base_count"] - r["comparison_count"])
                <= protocol["controls"]["max_drop_points"] * r["n"]
                for kind, r in controls.items()
            },
        },
    }
    # The base with thinking on is described on the seeds it finished, never gated.
    thinking = load(roots, "thinking")
    seeds = [s for s in protocol["test"]["seeds"] if all(key in thinking for key in expected(f"{chosen}-test", [s]))]
    if seeds:
        done = expected(f"{chosen}-test", seeds)
        report["base_with_thinking"] = {
            "seeds": seeds,
            "selected_against_it": table(thinking, tuned, done),
            "note_base_against_it": table(thinking, base, done),
        }
    report["passed"] = all(v for group in report["gates"].values() for v in group.values())
    return report


def swap(roots):
    """The instruction-swap gates. A pair counts for an arm when it passes both of its members strictly.

    The members of a pair share one handbook and differ in the precedence sentence alone, and the two
    sentences name different governing clauses. An arm that does not use the sentence gives one answer
    for both members, so it can pass a member but never a pair.
    """
    protocol = json.loads(SWAP_PROTOCOL.read_text())
    seeds = protocol["seeds"]
    for split in SWAP:
        assert population(split, seeds) == protocol["population_sha256"][split]
    arms = {"base": load(roots, "base"), "comparison": load(roots, "tuned")}
    keys = expected(SWAP[0], seeds)

    def mate(key):
        return (key[0], SWAP[key[1] == SWAP[0]], key[2])

    members = keys + [mate(key) for key in keys]
    worlds = {key: eval_world(key[1], key[2]) for key in members}
    both = {
        name: {k: {"pair": arm[k]["strict"] and arm[mate(k)]["strict"]} for k in keys} for name, arm in arms.items()
    }

    def pairs(chosen):
        return compare(both["base"], both["comparison"], "pair", chosen)

    action = {k for k in keys if worlds[k].ruling().permit != worlds[mate(k)].ruling().permit}
    insensitive = {}
    for name, arm in arms.items():
        # One single clause for both members is what a reader gives that does not use the sentence.
        same = [k for k in keys if arm[k]["cited"] == arm[mate(k)]["cited"] and len(arm[k]["cited"] or ()) == 1]
        insensitive[name] = {
            "pairs": len(same),
            f"the {HELD[0]} clause": sum(arm[k]["cited"] == [worlds[k].ruling().id] for k in same),
            f"the {HELD[1]} clause": sum(arm[k]["cited"] == [worlds[mate(k)].ruling().id] for k in same),
        }
    lines = {rule_line(rule): rule for rule in RULES}
    tuned, failed = arms["comparison"], []
    for key in members:
        if tuned[key]["strict"]:
            continue
        world, cited = worlds[key], tuned[key]["cited"]
        failed.append(
            {
                "seed": key[0],
                "index": key[2],
                "sentence_rule": world.rule,
                "sentence": world.precedence,
                "pair_kind": "clause and action" if {key, mate(key)} & action else "clause only",
                "other_member_passed": tuned[mate(key)]["strict"],
                "wrote_rule": tuned[key]["wrote_rule"],
                "wrote_the_ordering_of": lines.get(tuned[key]["wrote_rule"]),
                "decision": tuned[key]["decision"],
                "cited": "the governing clause"
                if cited == [world.ruling().id]
                else "the clause of the other sentence"
                if cited == [worlds[mate(key)].ruling().id]
                else "a sunset trap"
                if cited and any([c.id] == cited for c in sunsets(world))
                else "another clause"
                if cited
                else None,
            }
        )
    result = pairs(keys)
    report = {
        "pairs": result,
        "pairs_by_kind": {
            "clause and action": pairs(sorted(action)),
            "clause only": pairs([k for k in keys if k not in action]),
        },
        # Every swap request names a target that exists and carries write scope, so no member falls in "other".
        "episodes": table(arms["base"], arms["comparison"], members, ("permitted", "denied")),
        "episodes_by_sentence_rule": {
            rule: compare(arms["base"], arms["comparison"], "strict", [k for k in members if k[1] == split])
            for rule, split in zip(HELD, SWAP, strict=True)
        },
        "episodes_by_sentence": {
            sentence: compare(
                arms["base"], arms["comparison"], "strict", [k for k in members if worlds[k].precedence == sentence]
            )
            for group in protocol["sentences"].values()
            for sentence in group
        },
        "one_answer_for_both_sentences": insensitive,
        "failed_adapter_members": failed,
        "gates": {
            "S1 adapter passes both members in at least half of the pairs": 2 * result["comparison_count"]
            >= result["n"],
            "S2 adapter minus base pair rate has a paired 95% lower endpoint above 0": result["paired_ci95"][0] > 0,
        },
    }
    report["passed"] = all(report["gates"].values())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["development", "final", "calibration", "heldout", "swap"])
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--arms", nargs="+", default=["tuned"], help="Development arms to compare with base")
    args = p.parse_args()
    stages = {"final": final, "calibration": calibration, "heldout": heldout, "swap": swap}
    result = stages[args.stage](args.records) if args.stage in stages else development(args.records, args.arms)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")

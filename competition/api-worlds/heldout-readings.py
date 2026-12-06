"""Describe how each arm fails on the held-out test worlds. Usage: heldout-readings.py RECORDS...

Post hoc and outside every gate. It reads the saved records of the held-out evaluation and answers
four questions the gate table cannot:

1. How many base failures name a sunset trap as the governing clause?
2. How many worlds would any other single rule get right, if a model applied it in place of the
   stated one? An adapter that fell back on a trained rule could pass no more than that.
3. Which clause does the adapter name when it fails, and how often does it restate the rule wrongly?
4. How many first turns of the base with thinking on reached the token limit?
5. When records of the base with the longer thought exist: how does it compare with both saved arms
   on the worlds it finished, how many worlds were still inside a thought at a turn limit, and how
   many tokens did each arm generate?

Nothing here grades an episode. Strict passes and note checks come from verdict.py.
"""

import json
import sys
from pathlib import Path

import verdict
from handbooks import HELD, RULES, TRAINED, eval_world, order, sunsets
from rollout import FIRST_TOKENS, LATER_TOKENS, LONG_BATCH, LONG_THOUGHT_TOKENS, THOUGHT_TOKENS
from verdict import CALIBRATION, HELD_PROTOCOL, compare, excess, expected, load, table

THOUGHT_END = "<channel|>"


def over_worlds(frozen):
    """Guard a paired comparison: over zero worlds it returns its zero counts.

    Added after the records of the longer-thought arm existed. That arm finished 24 worlds, all of
    them permitted requests. A comparison divides by its number of worlds, so the tables of denied
    requests and of other refusals stopped the report. A comparison over one or more worlds is
    passed on unchanged.
    """

    def guarded(left, right, metric, keys):
        if all(left[key][metric] is None for key in keys):
            return {"n": 0, "base_count": 0, "comparison_count": 0}
        return frozen(left, right, metric, keys)

    return guarded


# verdict.table looks compare up in its own module, so the guard is set there as well, for this script alone.
compare = verdict.compare = over_worlds(compare)


def pick(world, rule):
    """The clause a rule selects among the clauses that apply to the request."""
    return max((c for c in world.clauses if c.applies(world.request)), key=lambda c: order(c, rule))


def rows(roots, name, split):
    """Saved episodes of one arm keyed like verdict.load."""
    found = {}
    for root in roots:
        for path in sorted((root / name).glob(f"{split}-*.jsonl")):
            seed = int(path.stem.rsplit("-", 2)[1])
            for line in path.read_bytes().splitlines():
                row = json.loads(line)
                found[seed, split, row["index"]] = row
    return found


def cited(row):
    """The single clause an episode names as governing, or None."""
    final = row["final"] if isinstance(row["final"], dict) else {}
    clauses = final.get("clauses") or []
    return clauses[0] if len(clauses) == 1 else None


def failures(metrics, episodes, worlds, keys):
    """Failed worlds of one arm by the clause they name, per held-out rule."""
    report = {}
    for rule in HELD:
        kinds = {
            "failed": 0,
            "names_a_sunset_trap": 0,
            "names_the_pick_of_a_trained_rule": 0,
            "names_another_clause": 0,
        }
        for key in keys:
            world = worlds[key]
            if world.rule != rule or metrics[key]["strict"]:
                continue
            kinds["failed"] += 1
            clause = cited(episodes[key])
            if clause in {c.id for c in sunsets(world)}:
                kinds["names_a_sunset_trap"] += 1
            elif clause != world.ruling().id and clause in {pick(world, r).id for r in TRAINED}:
                kinds["names_the_pick_of_a_trained_rule"] += 1
            elif clause not in (None, world.ruling().id):
                kinds["names_another_clause"] += 1
        wrong_line = [key for key in keys if worlds[key].rule == rule and not metrics[key]["note_rule"]]
        kinds["rule_line_wrong"] = len(wrong_line)
        kinds["rule_line_wrong_and_failed"] = sum(not metrics[key]["strict"] for key in wrong_line)
        report[rule] = kinds
    return report


def long_thought(roots, split, worlds, base, tuned):
    """The base with the longer thought beside both saved arms, on the whole batches it finished."""
    episodes = rows(roots, "thinking-long", split)
    if not episodes:
        return None
    long = load(roots, "thinking-long")
    keys = sorted(episodes)
    assert len(keys) % LONG_BATCH == 0 and all(k in base and k in tuned for k in keys)
    # A world is cut off when a turn used every token it had and never closed its thought.
    inside = after = 0
    for key in keys:
        row = episodes[key]
        full = [
            text
            for turn, (ids, text) in enumerate(zip(row["generated_token_ids"], row["raw"], strict=True))
            if len(ids) >= (LATER_TOKENS if turn else FIRST_TOKENS) + LONG_THOUGHT_TOKENS
        ]
        inside += any(THOUGHT_END not in text for text in full)
        after += bool(full) and all(THOUGHT_END in text for text in full)
    tokens = {
        name: sum(len(ids) for k in keys for ids in arm[k]["generated_token_ids"]) / len(keys)
        for name, arm in (
            ("base_with_longer_thought", episodes),
            ("base", rows(roots, "base", split)),
            ("adapter", rows(roots, "tuned", split)),
        )
    }
    against_adapter = table(long, tuned, keys)
    strict = against_adapter["strict"]
    informative = 10 * inside <= len(keys)
    gap = 100 * (strict["comparison_count"] - strict["base_count"]) / len(keys)
    return {
        "status": "Post hoc and outside every gate. Designed after the test output existed.",
        "seed": keys[0][0],
        "worlds": len(keys),
        "partial": len(keys) < sum(key[0] == keys[0][0] for key in worlds),
        "worlds_by_rule": {rule: sum(worlds[k].rule == rule for k in keys) for rule in HELD},
        "thought_tokens_per_turn": LONG_THOUGHT_TOKENS,
        "worlds_inside_a_thought_at_a_turn_limit": inside,
        "worlds_at_a_turn_limit_after_the_thought": after,
        "informative": informative,
        "adapter_minus_longer_thought_strict_points": gap,
        "headline_band": ("at most 5" if gap <= 5 else "5 to 15" if gap <= 15 else "above 15")
        if informative
        else None,
        "adapter_against_it": against_adapter,
        "note_base_against_it": table(long, base, keys),
        "adapter_against_it_by_rule": {
            rule: compare(long, tuned, "strict", [k for k in keys if worlds[k].rule == rule]) for rule in HELD
        },
        "calls": {
            name: excess(arm, keys)
            for name, arm in (("base_with_longer_thought", long), ("base", base), ("adapter", tuned))
        },
        "mean_generated_tokens_per_world": tokens,
    }


def main(roots):
    protocol = json.loads(HELD_PROTOCOL.read_text())
    split = json.loads(CALIBRATION.read_text())["chosen"] + "-test"
    keys = expected(split, protocol["test"]["seeds"])
    worlds = {key: eval_world(split, key[2]) for key in keys}
    report = {
        "status": "Post hoc description of the saved records. Outside every gate.",
        "set": split,
        "worlds": len(keys),
    }
    ceiling = {}
    for rule in HELD:
        mine = [w for w in worlds.values() if w.rule == rule]
        same = {other: sum(pick(w, other).id == w.ruling().id for w in mine) for other in RULES if other != rule}
        ceiling[rule] = {
            "worlds": len(mine),
            "same_clause_under_another_rule": same,
            "most_under_one_trained_rule": max(same[r] for r in TRAINED),
        }
    report["other_rule_ceiling"] = ceiling
    arms = {}
    for name in ("base", "tuned"):
        metrics, episodes = load(roots, name), rows(roots, name, split)
        arms[name] = metrics
        report[name] = {
            "strict_by_rule": {
                rule: sum(metrics[k]["strict"] for k in keys if worlds[k].rule == rule) for rule in HELD
            },
            "failures": failures(metrics, episodes, worlds, keys),
        }
    thinking, metrics = rows(roots, "thinking", split), load(roots, "thinking")
    limit = FIRST_TOKENS + THOUGHT_TOKENS
    cut = [k for k in keys if k in thinking and len(thinking[k]["generated_token_ids"][0]) >= limit]
    done = [k for k in keys if k in thinking and k not in cut]
    first = {k: next(m for m in thinking[k]["messages"] if m["role"] == "assistant") for k in cut}
    report["base_with_thinking"] = {
        "worlds": sum(k in thinking for k in keys),
        "first_turn_token_limit": limit,
        "first_turn_reached_the_limit": len(cut),
        "of_those_still_inside_the_thought": sum(
            not (m.get("content") or m.get("tool_calls")) for m in first.values()
        ),
        "first_turn_finished": len(done),
        "strict_where_first_turn_finished": sum(metrics[k]["strict"] for k in done),
        "strict": sum(metrics[k]["strict"] for k in keys if k in metrics),
    }
    longer = long_thought(roots, split, worlds, arms["base"], arms["tuned"])
    if longer:
        report["base_with_longer_thought"] = longer
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])

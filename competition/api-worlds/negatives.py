"""Create deterministic preference candidates at the first incorrect API or policy turn."""

import argparse
import collections
import copy
import json
from pathlib import Path

from native import native_trace
from worlds import Server, generate, verify


def rejected_calls(world, original):
    fn = original["tool_calls"][0]["function"]
    args = fn["arguments"]
    name = fn["name"]
    field = next(iter(args))
    changed = dict(args)
    changed["argument_" + field] = changed.pop(field)
    yield "wrong_argument", name, changed
    yield "near_miss_tool", name + "s", args
    yield "missing_required", name, {k: v for k, v in args.items() if k != field}
    # Clients compiled for the earlier signature still reach the service but send old field names.
    retired = {
        "cursor": "continuation",
        "id": "resource_id",
        "rev": "etag",
        "key": "dedupe_id",
        "ticket": "confirmation",
        "quantity": "units",
        "seal": "witness",
    }
    old_fields = {current: retired[canonical] for canonical, current in world.fields.items()}
    yield "retired_signature", name, {old_fields[k]: v for k, v in args.items()}


def build(out):
    counts = collections.Counter()
    with out.open("w") as stream:
        for seed in range(2000):
            w = generate("train", seed)
            trace = native_trace(w)
            h = trace["messages"]
            s = Server(w)

            def emit(index, chosen, rejected, reason, receipt):
                counts[reason] += 1
                stream.write(
                    json.dumps(
                        {
                            "seed": seed,
                            "turn": index,
                            "reason": reason,
                            "tools": trace["tools"],
                            "prompt": h[:index],
                            "chosen": [chosen],
                            "rejected": [rejected],
                            "verification": receipt,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )

            call_count = (len(h) - 3) // 2
            chosen_turn = 2 + 2 * (seed % call_count) if call_count else None
            for i in range(2, len(h) - 1, 2):
                call = h[i]["tool_calls"][0]["function"]
                if i == chosen_turn:
                    for kind, name, args in rejected_calls(w, h[i]):
                        independent = copy.deepcopy(s)
                        error = independent.call(name, args)
                        assert "error" in error and independent.rows == s.rows and independent.writes == s.writes
                        candidate = {
                            "role": "assistant",
                            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
                        }
                        emit(i, h[i], candidate, kind, error)
                assert s.call(call["name"], call["arguments"]) == json.loads(h[i + 1]["content"])
            final = json.loads(h[-1]["content"])
            assert verify(s, final)["strict"]
            # Prefer a competing, applicable amendment over an obviously unrelated citation.
            rival = max(
                (c for c in w.clauses if c.id != w.ruling().id),
                key=lambda c: (c.applies(w.request), c.permit != w.ruling().permit, c.starts),
            )
            wrong = {**final, "clauses": [rival.id]}
            score = verify(s, wrong)
            assert not score["strict"] and score["state"]
            emit(
                len(h) - 1, h[-1], {"role": "assistant", "content": json.dumps(wrong)}, "wrong_governing_clause", score
            )
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    print(json.dumps(build(p.parse_args().out), sort_keys=True))

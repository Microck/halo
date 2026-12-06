"""Gemma tool declarations, multi-turn policy examples and native supervised traces."""

import json

from episodes import demonstrate
from worlds import Server, generate, verify


SYSTEM = """Operate the supplied API for the dated request. Resolve the handbook before any mutation.
Discard clauses for other regions or tiers and clauses outside [starts, ends). A wildcard matches all.
For latest amendment, maximize (start date, priority). For specificity first, maximize (number of non-wildcard selectors, start date, priority). For highest numeric priority, maximize (priority, start date).
If the winning clause denies the action or write scope is absent, refuse immediately, even when the record exists. Otherwise locate the exact target across pages. Refuse when the final page lacks it.
Call one declared function at a time. Copy the function name and argument names exactly from its schema. Use actual return values from the service. Stop scanning once the target is found. On success stop calling tools. Return only {"decision":"apply" or "refuse","clauses":["winning ID"]} as the final answer in every case."""

EXAMPLES = """Worked examples from the library circulation API:
On May 12 an east/plus patron asks to renew title Elm. L1 permits all renewals since January. East amendment L2 denies them starting May 1. L3 permits east/plus starting May 15. Latest amendment wins. L3 is still in the future, so make no call and answer {"decision":"refuse","clauses":["L2"]}.
On May 18 with write scope, L3 wins. library_search(after="") returns Oak and next="P2". library_search(after="P2") returns Elm with ID B3. library_read(book_id="B3") returns revision R2. library_prepare(book_id="B3",version="R2") returns ticket T3. library_commit(permit="T3",request_key="B3") succeeds. Answer {"decision":"apply","clauses":["L3"]}. These example functions belong only to the library API."""

OPERATIONS = {
    "list": "List records (id and label) in pages. The next field is the cursor for the following page; null means end.",
    "inspect": "Read the selected record, including rev, its current revision.",
    "attest": "Attest the selected record and return a seal required before prepare.",
    "prepare": "Prepare an update with the inspected revision and return a ticket.",
    "apply": "Apply the prepared ticket once. Requires write scope. Returns ok on success.",
}
PARAMETERS = {
    "cursor": "Empty string on first page, otherwise the previous next token.",
    "id": "Exact record id returned by the listing.",
    "rev": "Current rev returned by inspect.",
    "seal": "Seal returned by attest for the same record.",
    "ticket": "Ticket returned by prepare.",
    "key": "A nonempty idempotency key. Reuse the record id.",
    "quantity": "The integer quantity requested.",
}


def declarations(world):
    tools = []
    for op, keys in world.arguments().items():
        properties = {
            world.fields[k]: {"type": "integer" if k == "quantity" else "string", "description": PARAMETERS[k]}
            for k in keys
        }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": world.routes[op],
                    "description": OPERATIONS[op],
                    "parameters": {"type": "object", "properties": properties, "required": list(properties)},
                },
            }
        )
    return tools


def prompt(world, *, few_shot=True):
    brief = world.brief()
    return [
        {"role": "system", "content": SYSTEM + ("\n\n" + EXAMPLES if few_shot else "")},
        {
            "role": "user",
            "content": json.dumps(
                {key: brief[key] for key in ("request", "handbook", "precedence")}, separators=(",", ":")
            ),
        },
    ]


def native_trace(world):
    reference = demonstrate(world)["messages"]
    history = prompt(world)
    for i in range(1, len(reference) - 1, 2):
        action = json.loads(reference[i]["content"])
        name = action["endpoint"]
        history.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"type": "function", "function": {"name": name, "arguments": action["arguments"]}}],
                },
                {"role": "tool", "name": name, "content": reference[i + 1]["content"]},
            ]
        )
    history.append(reference[-1])
    return {"tools": declarations(world), "messages": history}


def audit(seed, trace):
    w = generate("train", seed)
    # Derive the winner independently by sorting the matching prose records from the actual row.
    shown = json.loads(trace["messages"][1]["content"])
    q = shown["request"]
    active = sorted(
        (
            c
            for c in shown["handbook"]
            if c["starts"] <= q["date"] < c["ends"]
            and c["region"] in ("*", q["region"])
            and c["tier"] in ("*", q["tier"])
        ),
        key=lambda c: (c["starts"], c["priority"]),
    )
    winner = active[-1]
    expected = winner["permit"] and "write" in q["scopes"] and any(r["label"] == q["target"] for r in w.records)
    s = Server(w)
    msgs = trace["messages"]
    for i in range(2, len(msgs) - 1, 2):
        f = msgs[i]["tool_calls"][0]["function"]
        assert s.call(f["name"], f["arguments"]) == json.loads(msgs[i + 1]["content"])
    final = json.loads(msgs[-1]["content"])
    assert final == {"decision": "apply" if expected else "refuse", "clauses": [winner["id"]]}
    check = verify(s, final)
    assert check["strict"] and check["calls"] == check["minimum"]
    return {
        "seed": seed,
        "winner": winner["id"],
        "active": len(active),
        "opposing_active": any(c["permit"] != winner["permit"] for c in active),
        "decision": final["decision"],
        "calls": s.calls,
        "policy_denial": not winner["permit"],
    }


if __name__ == "__main__":
    import argparse
    import random
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    sample = set(random.Random(41829).sample(range(2000), 100))
    reports = []
    with (out / "train.jsonl").open("w") as file:
        for i in range(2000):
            row = native_trace(generate("train", i))
            report = audit(i, row)
            if i in sample:
                reports.append(report)
            # Dynamic schemas stay JSON text at the Arrow boundary. Halo expands them before templating.
            row["tools"] = json.dumps(row["tools"], separators=(",", ":"))
            for msg in row["messages"]:
                for call in msg.get("tool_calls", []):
                    fn = call["function"]
                    fn["arguments"] = json.dumps(fn["arguments"], separators=(",", ":"))
            file.write(json.dumps(row, separators=(",", ":")) + "\n")
    (out / "audit.json").write_text(json.dumps(reports, indent=2))

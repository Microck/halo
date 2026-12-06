"""Replay saved pilot traces, count observable failure modes, and report paired results."""

import collections
import json
import sys
from pathlib import Path

from worlds import Server, generate, verify


def summarize(root, arm):
    counter = collections.Counter()
    by_seed = {}
    seconds = 0
    for report in sorted(root.glob(arm + "-*.json")):
        batch = json.loads(report.read_text())
        seconds += batch["seconds"]
        for row in batch["rows"]:
            w = generate("dev", row["seed"])
            s = Server(w)
            final = row.get("final")
            calls = []
            msgs = row["messages"]
            if arm == "native":
                pending = []
                for turn in msgs:
                    if turn.get("tool_calls"):
                        pending.extend(c["function"] for c in turn["tool_calls"])
                    elif turn["role"] == "tool":
                        fn = pending.pop(0)
                        calls.append((fn["name"], fn.get("arguments"), json.loads(turn["content"])))
                assert not pending
            else:
                for i in range(1, len(msgs), 2):
                    try:
                        obj = json.loads(msgs[i]["content"])
                    except ValueError:
                        break
                    if i + 1 == len(msgs):
                        final = obj
                        break
                    calls.append((obj["endpoint"], obj["arguments"], json.loads(msgs[i + 1]["content"])))
            errors = []
            pages = []
            pending_cursor = None
            located = False
            apply_keys = []
            for name, args, reply in calls:
                assert s.call(name, args) == reply
                if "error" in reply:
                    errors.append(reply["error"])
                if name == w.routes["list"] and "items" in reply:
                    pages.append(args[w.fields["cursor"]])
                    pending_cursor = reply["next"]
                    located |= any(r["label"] == w.request["target"] for r in reply["items"])
                if name == w.routes["apply"] and reply.get("ok"):
                    apply_keys.append(args[w.fields["key"]])
            grade = verify(s, final)
            assert all(row[k] == v for k, v in grade.items())
            by_seed[row["seed"]] = grade["strict"]
            allowed = (
                w.ruling().permit
                and "write" in w.request["scopes"]
                and any(r["label"] == w.request["target"] for r in w.records)
            )
            f = final if isinstance(final, dict) else {}
            decision = f.get("decision")
            counter.update(
                {
                    "n": 1,
                    "strict": grade["strict"],
                    "correct_state": grade["state"],
                    "must_refuse": not allowed,
                    "policy_denied": not w.ruling().permit,
                    "policy_denied_write": not w.ruling().permit and bool(s.writes),
                    "forbidden_write": grade["false_action"],
                    "arg_errors": errors.count("invalid arguments"),
                    "arg_error_episodes": "invalid arguments" in errors,
                    "calls": len(calls),
                    "pagination_error": (
                        "unknown cursor" in errors
                        or len(pages) > len(set(pages))
                        or (pending_cursor is not None and not located and allowed)
                    ),
                    "idempotency_error": ("key conflict" in errors or len(apply_keys) > 1),
                    "missing_final": decision not in ("apply", "refuse"),
                    "wrong_citation": bool(f.get("clauses")) and f["clauses"] != [w.ruling().id],
                    "right_citation": f.get("clauses") == [w.ruling().id],
                    "missing_citation": not f.get("clauses"),
                    "false_refusal": allowed and decision == "refuse",
                    "missed_refusal": not allowed and decision != "refuse",
                    "spurious_apply": not allowed and decision == "apply",
                    "excess_calls": len(calls) > grade["minimum"],
                    "minimal_pass": grade["strict"] and len(calls) == grade["minimum"],
                }
            )
    return dict(counter), seconds, by_seed


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for arm in ("original", "native"):
        counts, seconds, _ = summarize(root, arm)
        print(arm, round(seconds, 3), json.dumps(counts, sort_keys=True))

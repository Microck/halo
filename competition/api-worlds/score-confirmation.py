"""Replay checkpoint confirmation and apply the preregistered selection rule."""

import argparse
import collections
import json
import runpy
import tarfile
from pathlib import Path

from cohorts import confirmation_worlds, evaluation_worlds
from controls import normalize, qa_populations, tool_item

scoring = runpy.run_path(str(Path(__file__).with_name("score-final.py")))


def strata(rows):
    counts = collections.defaultdict(collections.Counter)
    for r in rows:
        kind = (
            "explicitly_denied"
            if r["denied_write"] is not None
            else ("permitted" if r["false_refusal"] is not None else "other")
        )
        group = counts[kind]
        group["worlds"] += 1
        for metric in ("strict", "clause", "refused", "denied_write", "missed_refusal", "false_refusal"):
            group[metric] += bool(r[metric])
    return dict(counts)


def summarize(root):
    fresh = confirmation_worlds()
    held = {(s, split, i): w for s in (1, 2, 3) for split, i, w in evaluation_worlds(s) if split == "held"}
    worlds = {(s, "fresh", i): w for s, items in fresh.items() for i, w in items}
    arms = {}
    groups = qa_populations()
    control_counts = collections.Counter()
    for arm in ("base", "sft", "step-300"):
        grades = {}
        controls = set()
        for path in sorted(root.glob(arm + "-*.jsonl")):
            seed = int(path.name[len(arm) + 1 :].split("-")[0])
            for line in path.read_bytes().splitlines():
                row = json.loads(line)
                if "split" not in row:
                    kind, ident = row["kind"], row["id"]
                    assert arm == "step-300" and seed in (1, 2, 3) and (seed, kind, ident) not in controls
                    controls.add((seed, kind, ident))
                    if kind == "tool":
                        i = int(ident.split("-")[-1])
                        assert ident == f"ordinary-tool-{seed}-{i}" and 0 <= i < 32
                        req, tools, label = tool_item(seed, i)
                        assert row["messages"] == [{"role": "user", "content": req}] and row["tools"] == tools
                        correct = [v.get("function") for v in row["parsed"].get("tool_calls", [])] == [label]
                    else:
                        _, ctx, q, label = next(r for r in groups[kind][(seed - 1) * 32 : seed * 32] if r[0] == ident)
                        assert ctx in row["messages"][0]["content"] and q in row["messages"][0]["content"]
                        correct = normalize(row["parsed"].get("content") or "") in {
                            normalize(v) for v in label or ["UNANSWERABLE"]
                        }
                    assert correct == row["correct"] and label == row["expected"]
                    control_counts[kind] += correct
                else:
                    key = (seed, row["split"], row["seed"])
                    assert key not in grades
                    g = scoring["replay"](row, (worlds if row["split"] == "fresh" else held)[key], True)
                    f = row["final"] if isinstance(row["final"], dict) else {}
                    grades[key] = {**g, "missing": not f.get("clauses"), "refused": f.get("decision") == "refuse"}
        assert grades.keys() == (worlds.keys() | held.keys() if arm == "step-300" else worlds.keys())
        assert len(controls) == (288 if arm == "step-300" else 0)
        arms[arm] = grades
    artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    held_arms = {"step-300": {k: arms["step-300"][k] for k in held}}
    for arm in ("base", "sft"):
        rows = {}
        with tarfile.open(artifacts / f"full-{arm}-predictions.tar.gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if "-held-" in name:
                    for line in tar.extractfile(member):
                        row = json.loads(line)
                        key = (int(name.split("-")[1]), "held", row["seed"])
                        assert key not in rows
                        g = scoring["replay"](row, held[key], True)
                        final = row["final"] if isinstance(row["final"], dict) else {}
                        rows[key] = {**g, "refused": final.get("decision") == "refuse"}
        assert rows.keys() == held.keys()
        held_arms[arm] = rows
    held_gain = scoring["compare"](held_arms["base"], held_arms["step-300"], "strict", held)
    stats = {}
    for arm, grades in arms.items():
        rows = [grades[k] for k in worlds]
        counts = {m: sum(bool(r[m]) for r in rows) for m in ("strict", "clause", "missing", "cites_training_rule")}
        stats[arm] = {
            **counts,
            "training_winner_all": sum(
                r["clause"] if r["cites_training_rule"] is None else r["cites_training_rule"] for r in rows
            ),
            "wrong": 600 - counts["clause"] - counts["missing"],
            "disagreements": sum(r["cites_training_rule"] is not None for r in rows),
        }
    gates = [
        stats["step-300"]["strict"] >= stats["sft"]["strict"],
        held_gain["paired_ci95"][0] > 0,
        control_counts["unanswerable"] >= 76,
    ]
    return {
        "fresh": stats,
        "strata": {
            "fresh": {arm: strata(grades[k] for k in worlds) for arm, grades in arms.items()},
            "held": {arm: strata(grades.values()) for arm, grades in held_arms.items()},
        },
        "held": held_gain,
        "candidate_vs_final_fresh": scoring["compare"](arms["sft"], arms["step-300"], "strict", worlds),
        "controls": dict(control_counts),
        "gates": gates,
        "selected": 300 if all(gates) else 1000,
        "fresh_vs_base": {
            arm: scoring["compare"](arms["base"], arms[arm], "strict", worlds) for arm in ("sft", "step-300")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    print(json.dumps(summarize(parser.parse_args().records), indent=2))

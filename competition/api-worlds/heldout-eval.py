"""Score precedence rules that training never shows, on handbooks made harder by construction.

calibrate  The note-prompted base alone on each setting's development worlds, in protocol order.
           It stops at the first setting whose strict pass rate is under the selection bound.
           No adapter is loaded.
test       The base and the released adapter on the chosen setting's untouched worlds, seed by
           seed, then the three general controls, then the base with thinking on.
long-thought  Post hoc and outside every gate: the base with thinking on and a longer thought limit,
           on one test seed that the gated arms have already scored. No adapter is loaded.
swap       The base and the released adapter on the swap pairs: each handbook once under each
           held-out precedence sentence. Thinking off, the limits and prompt of the test stage.

Both arms see the same worlds, prompt, batches and greedy decoding in one process. Every batch is
a file, and a rerun into the same directory keeps finished files, so no arm scores a world twice.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from controls import GOAL_COUNT, GOAL_TOOL_SEED, qa_populations, run_controls
from evaluate import adapter_path
from handbooks import SWAP, eval_world, prompt, render, seed_items
from native import declarations
from rollout import LONG_BATCH, LONG_THOUGHT_TOKENS, arm, load, play_scripted, score_seed, write_records
from smoke import MODEL, REVISION
from verdict import CALIBRATION, HELD_PROTOCOL, SWAP_PROTOCOL, expected, population

CONTROL_FILE = "goal-controls.jsonl"
# The seed of the post hoc arm. Its base score without thinking, 24 of 84, is the closest of the three
# test seeds to the overall base rate. It was fixed after the gated results were known.
LONG_THOUGHT_SEED = 9802


def frozen(protocol, split, part):
    """Check a set against the hash the protocol fixed before any model read it."""
    assert population(split, protocol[part]["seeds"]) == protocol["settings"]["population_sha256"][split]


def calibrate(out, tokenizer, protocol, expired):
    model = load({})
    report = {"chosen": None, "settings": {}}
    for name in protocol["settings"]["order"]:
        split = f"{name}-dev"
        frozen(protocol, split, "development")
        passed = [
            score_seed(model, tokenizer, "base", split, seed, out, expired)
            for seed in protocol["development"]["seeds"]
        ]
        if None in passed:
            sys.stdout.write(f"Time guard during {split}\n")
            break
        worlds = len(expected(split, protocol["development"]["seeds"]))
        report["settings"][name] = {"strict": sum(passed), "worlds": worlds}
        if 100 * sum(passed) < protocol["selection"]["base_strict_below_percent"] * worlds:
            report["chosen"] = name
            break
    out.joinpath("calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")


def score_controls(model, tokenizer, name, groups, out):
    path = out / name / CONTROL_FILE
    if path.exists():
        return
    with arm(model, name):
        rows = run_controls(model, tokenizer, groups, GOAL_TOOL_SEED, GOAL_COUNT, qa_block=0)
    write_records(path, rows)
    for kind in ("reading", "unanswerable", "tool"):
        correct = sum(r["correct"] for r in rows if r["kind"] == kind)
        sys.stdout.write(json.dumps({"arm": name, "control": kind, "correct": correct, "items": GOAL_COUNT}) + "\n")
    sys.stdout.flush()


def test(out, adapter, tokenizer, protocol, groups, expired):
    split = json.loads(CALIBRATION.read_text())["chosen"] + "-test"
    frozen(protocol, split, "test")
    model = load({"tuned": adapter})
    for seed in protocol["test"]["seeds"]:
        for name in ("base", "tuned"):
            if score_seed(model, tokenizer, name, split, seed, out, expired) is None:
                raise TimeoutError(f"Time guard at seed {seed}. Rerun into the same directory to resume.")
    for name in ("base", "tuned"):
        if expired():
            raise TimeoutError("Time guard before the controls. Rerun into the same directory to resume.")
        score_controls(model, tokenizer, name, groups, out)
    # The thinking base is descriptive. It runs last, so the time guard can drop only it.
    for seed in protocol["test"]["seeds"]:
        if score_seed(model, tokenizer, "thinking", split, seed, out, expired) is None:
            sys.stdout.write("Time guard stopped the base with thinking on\n")
            break


def long_thought(out, tokenizer, protocol, deadline):
    split = json.loads(CALIBRATION.read_text())["chosen"] + "-test"
    frozen(protocol, split, "test")
    assert LONG_THOUGHT_SEED in protocol["test"]["seeds"]
    starts = []

    def no_room():
        # Asked once before each batch. A batch here can take minutes, so one that the longest batch
        # so far would carry past the deadline is not started. Its GPU time would be lost.
        starts.append(time.time())
        longest = max((b - a for a, b in zip(starts, starts[1:], strict=False)), default=0.0)
        return starts[-1] + max(150.0, 1.25 * longest) > deadline

    if score_seed(load({}), tokenizer, "thinking-long", split, LONG_THOUGHT_SEED, out, no_room) is None:
        sys.stdout.write("Time guard stopped the base with the longer thought. Finished batches are saved.\n")


def swap(out, adapter, tokenizer, expired):
    """Per seed the base reads both sentences of every pair, then the adapter does. One batch per file."""
    protocol = json.loads(SWAP_PROTOCOL.read_text())
    for split in SWAP:
        assert population(split, protocol["seeds"]) == protocol["population_sha256"][split]
    model = load({"tuned": adapter})
    for seed in protocol["seeds"]:
        for name in ("base", "tuned"):
            for split in SWAP:
                if score_seed(model, tokenizer, name, split, seed, out, expired) is None:
                    raise TimeoutError(f"Time guard at seed {seed}. Finished batches are saved.")


def swap_proof(tokenizer):
    """On CPU: the sets are the frozen ones, a pair renders alike but for its sentence, and a script
    that follows each reference conversation passes every member through the rollout loop."""
    protocol = json.loads(SWAP_PROTOCOL.read_text())
    for seed in protocol["seeds"]:
        members = [seed_items(split, seed) for split in SWAP]
        for (_, a), (_, b) in zip(*members, strict=True):
            texts = [render(tokenizer, prompt(w), declarations(w)) for w in (a, b)]
            assert texts[0].count(a.precedence) == 1 and texts[0].replace(a.precedence, b.precedence) == texts[1]
        for items in members:
            # Each batch of the job, played to the end. The script also fails a reply above its turn limit.
            assert all(row["strict"] for row in play_scripted(tokenizer, items))
    for split in SWAP:
        assert population(split, protocol["seeds"]) == protocol["population_sha256"][split]


def main():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=["calibrate", "test", "long-thought", "swap"])
    p.add_argument("adapter", nargs="?", help="Local adapter directory or model repo@40-hex-revision (test and swap)")
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    protocol = json.loads(HELD_PROTOCOL.read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, padding_side="left")
    groups = qa_populations(filename=CONTROL_FILE)
    assert all(len(groups[kind]) == GOAL_COUNT for kind in ("reading", "unanswerable"))
    if args.cpu_proof:
        # The proof renders one development world per setting. It never draws an untouched one.
        for name in protocol["settings"]["order"]:
            world = eval_world(f"{name}-dev", 42 * protocol["development"]["seeds"][0])
            assert "<|tool>declaration:" in render(tokenizer, prompt(world), declarations(world))
        if args.stage == "long-thought":
            # The post hoc layout: the 84 worlds of its seed, already scored by the gated arms, in seven
            # batches of 12, each rendered with thinking on.
            items = seed_items(json.loads(CALIBRATION.read_text())["chosen"] + "-test", LONG_THOUGHT_SEED)
            assert len(items) == 7 * LONG_BATCH
            assert all("<|tool>declaration:" in render(tokenizer, prompt(w), declarations(w), True) for _, w in items)
            # The first batch is then played to the end by a script behind a thought, with this arm's
            # limits. Rendering alone never reached a second turn, and a fault there stopped the first job.
            turns = [len(row["raw"]) for row in play_scripted(tokenizer, items[:LONG_BATCH], LONG_THOUGHT_TOKENS)]
            assert max(turns) > 1
        if args.stage == "swap":
            swap_proof(tokenizer)
        write_records(args.out / "proof.jsonl", [{"stage": args.stage, "controls": 3 * GOAL_COUNT}])
        return
    deadline = float(os.environ.get("JOB_DEADLINE", "inf"))

    def expired():
        return time.time() + 150 > deadline

    if args.stage == "calibrate":
        assert args.adapter is None
        return calibrate(args.out, tokenizer, protocol, expired)
    if args.stage == "long-thought":
        assert args.adapter is None
        return long_thought(args.out, tokenizer, protocol, deadline)
    from peft import PeftConfig

    adapter = adapter_path(args.adapter)
    assert PeftConfig.from_pretrained(adapter).peft_type == "LORA"
    if args.stage == "swap":
        return swap(args.out, adapter, tokenizer, expired)
    test(args.out, adapter, tokenizer, protocol, groups, expired)


if __name__ == "__main__":
    main()

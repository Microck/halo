"""Score the prompt-only base and the selected adapter on the untouched sets and the general controls.

Both arms see the same worlds, prompt and greedy decoding in one process. The untouched seeds run
first, then the controls, the confirmation seeds, the unseen-rule probe and the base without the
note prompt. Every batch is a file, and a rerun into the same directory keeps finished files.
With --short the script scores eight development worlds with both arms and stops.
With --seed it scores one model, the adapter or the unmodified base, on one seed of one set and stops.
"""

import argparse
import json
import os
import runpy
import sys
import time
from pathlib import Path

from evaluate import adapter_path
from handbooks import BLOCK, eval_world, prompt, render
from native import declarations
from rollout import arm, generate, load, play_safely, score_seed, write_records
from smoke import MODEL, REVISION

SOURCE = Path(__file__).resolve().parent
ARTIFACTS = SOURCE.parent / "artifacts"
# Development worlds of the short check: one permitted request per trained rule, three denied
# requests and one with a missing target.
SHORT = (0, 1, 2, 3, 24, 25, 26, 36)


def control_items(control):
    """The pinned GSM8K, MMLU Global Facts and IFEval items of the earlier control run, checked by hash."""
    from huggingface_hub import hf_hub_download

    frozen = json.loads(control["PROTOCOL"].read_text())["items"]
    items = {}
    for area, (repo, revision, file, _) in control["SOURCES"].items():
        path = hf_hub_download(repo, file, repo_type="dataset", revision=revision, token=False)
        items[area] = control["select"](area, path)
        assert control["digest"](items[area]) == frozen[area]["sha256"]
    return items


def score_controls(model, tokenizer, name, control, items, out):
    stops = [tokenizer.convert_tokens_to_ids(t) for t in ("<eos>", "<turn|>")]
    for area, rows in items.items():
        path = out / name / f"controls-{area}.jsonl"
        if path.exists():
            continue
        records = []
        for offset in range(0, len(rows), 16):
            batch = rows[offset : offset + 16]
            prefixes = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": item["prompt"]}],
                    tokenize=False,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            with arm(model, name):
                outputs = generate(model, tokenizer, prefixes, control["LIMITS"][area], stops)
            for item, prefix, ids in zip(batch, prefixes, outputs, strict=True):
                text = tokenizer.decode(ids, skip_special_tokens=False)
                try:
                    answer = tokenizer.parse_response(text, prefix=prefix).get("content") or ""
                except (TypeError, ValueError, KeyError):
                    answer = ""
                correct = control["grade"](area, answer, item["expected"])
                records.append({**item, "answer": answer, "raw": text, "generated_token_ids": ids, "correct": correct})
        write_records(path, records)
        passed = sum(r["correct"] for r in records)
        report = {"arm": name, "control": area, "correct": passed, "items": len(records)}
        sys.stdout.write(json.dumps(report) + "\n")
        sys.stdout.flush()


def short(out, adapter, tokenizer):
    """A few-minute paired check on development worlds. It reads no untouched world and no control set."""
    items = [(i, eval_world("dev", i)) for i in SHORT]
    model = load({"tuned": adapter})
    scores = {}
    for name in ("base", "tuned"):
        with arm(model, name):
            rows = play_safely(model, tokenizer, items, "note")
        write_records(out / name / "short.jsonl", rows)
        scores[name] = {"strict": sum(row["strict"] for row in rows), "worlds": len(rows)}
    out.joinpath("scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    sys.stdout.write(json.dumps(scores) + "\n")


def single(out, spec, tokenizer, split, seed):
    """One model on one seed of one set. The seed owns its own worlds, so any nonnegative seed is valid."""
    name = "base" if spec == "base" else "tuned"
    # A rerun would keep old batch files, so a used output directory is refused instead.
    assert not any((out / name).glob(f"{split}-{seed}-*.jsonl")), "This model and seed are already scored here"
    model = load({} if spec == "base" else {"tuned": lora(spec)})
    passed = score_seed(model, tokenizer, name, split, seed, out)
    score = {"model": spec, "split": split, "seed": seed, "strict": passed, "worlds": BLOCK[split]}
    score["strict_percent"] = 100 * passed / BLOCK[split]
    (out / f"{name}-{split}-{seed}.json").write_text(json.dumps(score, indent=2) + "\n")
    sys.stdout.write(json.dumps(score) + "\n")


def lora(spec):
    from peft import PeftConfig

    adapter = adapter_path(spec)
    assert PeftConfig.from_pretrained(adapter).peft_type == "LORA"
    return adapter


def main():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("adapter", help="Local adapter directory, model repo@40-hex-revision, or base (with --seed)")
    p.add_argument("--cpu-proof", action="store_true")
    p.add_argument("--short", action="store_true", help="Score eight development worlds with both arms and stop")
    p.add_argument("--seed", type=int, help="Score this one model on this seed of --split and stop")
    p.add_argument("--split", default="test", choices=sorted(BLOCK), help="Set scored with --seed")
    args = p.parse_args()
    protocol = json.loads((ARTIFACTS / "resolve-protocol.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, padding_side="left")
    if args.seed is not None:
        assert args.seed >= 0 and not (args.short or args.cpu_proof)
        return single(args.out, args.adapter, tokenizer, args.split, args.seed)
    adapter = lora(args.adapter)
    if args.short:
        return short(args.out, adapter, tokenizer)
    control = runpy.run_path(str(SOURCE / "posthoc-controls.py"))
    items = control_items(control)
    assert {area: len(rows) for area, rows in items.items()} == protocol["controls"]["items"]
    if args.cpu_proof:
        # The proof renders a development world only. It never draws an untouched one.
        world = eval_world("dev", 0)
        assert "<|tool>declaration:" in render(tokenizer, prompt(world), declarations(world))
        write_records(args.out / "proof.jsonl", [{"controls": sum(map(len, items.values())), "adapter": "LORA"}])
        return
    model = load({"tuned": adapter})
    deadline = float(os.environ.get("JOB_DEADLINE", "inf"))

    def expired():
        return time.time() + 150 > deadline

    def policy(split):
        for seed in protocol[split]["seeds"]:
            for name in ("base", "tuned"):
                if score_seed(model, tokenizer, name, split, seed, args.out, expired) is None:
                    raise TimeoutError(f"Time guard at {split} seed {seed}. Rerun into the same directory to resume.")

    policy("test")
    for name in ("base", "tuned"):
        score_controls(model, tokenizer, name, control, items, args.out)
    policy("confirm")
    policy("probe")
    # The base without the note prompt is descriptive. It runs last, so the time guard can drop only it.
    for seed in protocol["test"]["seeds"]:
        if score_seed(model, tokenizer, "plain", "test", seed, args.out, expired) is None:
            sys.stdout.write("Time guard stopped the base without the note prompt\n")
            break


if __name__ == "__main__":
    main()

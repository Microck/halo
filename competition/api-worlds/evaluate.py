"""Score pinned Gemma base and adapters on paired worlds with native tool calling."""

import argparse
import collections
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

from cohorts import confirmation_worlds, evaluation_worlds, fingerprint
from controls import qa_populations, run_controls
from fresh import generate_fresh
from native import declarations, prompt
from pilot import play_worlds, render
from smoke import MODEL, REVISION


def adapter_path(spec):
    names = ("adapter_config.json", "adapter_model.safetensors")
    message = "Cannot load adapter: the repository may be private or missing, or the local cache is incomplete. Supply a directory containing both adapter files or an accessible repo@revision."
    path = Path(spec)
    if not path.is_dir():
        if "@" not in spec:
            raise ValueError(message)
        repo, revision = spec.rsplit("@", 1)
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Supply a local adapter directory or model repo@40-hex-revision")
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        from huggingface_hub.errors import HfHubHTTPError
        import httpx

        try:
            files = []
            for name in names:
                cached = try_to_load_from_cache(repo, name, revision=revision)
                files.append(
                    Path(cached)
                    if isinstance(cached, str) and Path(cached).is_file()
                    else Path(hf_hub_download(repo, name, revision=revision, token=False))
                )
        except (OSError, ValueError, HfHubHTTPError, httpx.HTTPError) as error:
            raise ValueError(message) from error
        path = files[0].parent
    if not all((path / n).is_file() and (path / n).stat().st_size for n in names):
        raise ValueError(message)
    return str(path)


def write_records(out, name, rows):
    path = out / (name + ".jsonl")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)
    tmp.replace(path)


def run_batch(model, tok, items, few_shot):
    import torch

    # Long episodes can outlive their batch peers. Release the failed generation before retrying.
    try:
        return play_worlds(model, tok, items, few_shot=few_shot)
    except torch.OutOfMemoryError:
        if len(items) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(items) // 2
    return run_batch(model, tok, items[:mid], few_shot) + run_batch(model, tok, items[mid:], few_shot)


def label_world(row, world, split):
    denied = not world.ruling().permit
    row.update(
        split=split,
        policy_denied=denied,
        required_refusal=denied
        or "write" not in world.request["scopes"]
        or all(r["label"] != world.request["target"] for r in world.records),
        winning_clause=world.ruling().id,
    )


def load_base():
    import torch
    from transformers import Gemma4ForConditionalGeneration

    return Gemma4ForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()


def fresh_arm(args, tok):
    import yaml
    from peft import PeftConfig, PeftModel

    count = 200 if args.count is None else args.count
    if args.seed is None or args.seed < 0 or not 1 <= count <= 200:
        raise ValueError("Supply a nonnegative --seed and a --count between 1 and 200")
    competition = Path(__file__).resolve().parents[1]
    seeds = json.loads((competition / "artifacts/corrected-protocol.json").read_text())["seeds"]
    if args.controls and args.seed not in seeds:
        raise ValueError("The disjoint QA blocks are defined for the three preregistered seeds only")
    args.out.mkdir(parents=True, exist_ok=True)
    spec = args.model
    if spec == "submitted":
        manifest = yaml.safe_load((competition / "submission.yaml").read_text())
        spec = manifest["finetune"]["checkpoint"] + "@" + manifest["extra"]["adapter_revision"]
    adapter = None if spec == "base" else adapter_path(spec)
    if adapter:
        PeftConfig.from_pretrained(adapter)
    groups = qa_populations(corrected=True)
    start = 200 * args.seed
    items = [(i, generate_fresh(i)) for i in range(start, start + count)]
    if args.cpu_proof:
        for _, w in items:
            assert "<|tool>declaration:" in render(tok, prompt(w), declarations(w))
        write_records(args.out, "proof", [{"worlds": len(items), "qa": sum(map(len, groups.values()))}])
        return
    model = load_base()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).eval()
    score_fresh_seed(
        model,
        tok,
        items,
        groups,
        args.seed,
        args.out,
        detailed=True,
        control_block=seeds.index(args.seed) if args.controls else None,
    )


def update_groups(groups, row):
    group = "explicitly_denied" if row["policy_denied"] else "other" if row["required_refusal"] else "permitted"
    final = row["final"] if isinstance(row["final"], dict) else {}
    for key in ("overall", group):
        groups[key].update(
            worlds=1,
            strict=row["strict"],
            exact_clause=final.get("clauses") == [row["winning_clause"]],
            denied_writes=row["policy_denied"] and row["false_action"],
            permitted_refusals=group == "permitted" and final.get("decision") == "refuse",
        )


def score_fresh_seed(model, tok, items, groups, seed, out, *, control_block, detailed=False):
    passed = 0
    metrics = {
        k: collections.Counter(worlds=0, strict=0, exact_clause=0, denied_writes=0, permitted_refusals=0)
        for k in ("overall", "permitted", "explicitly_denied", "other")
    }
    for offset in range(0, len(items), 32):
        batch = items[offset : offset + 32]
        rows = run_batch(model, tok, batch, True)
        for row, (_, w) in zip(rows, batch, strict=True):
            label_world(row, w, "fresh")
            if detailed:
                update_groups(metrics, row)
            passed += row["strict"]
        write_records(out, f"fresh-{offset:03d}", rows)
    summary = {"seed": seed, "strict": passed, "worlds": len(items)}
    if detailed:
        summary["groups"] = metrics
    if control_block is not None:
        controls = run_controls(model, tok, groups, seed, 32, qa_block=control_block)
        write_records(out, "controls", controls)
        summary["controls"] = dict(collections.Counter(r["kind"] for r in controls if r["correct"]))
    print(json.dumps(summary), flush=True)


def parse_args(argv=None):
    # The two modes score different items. Refuse a flag the chosen mode would silently ignore, so a
    # command never prints scores for items other than the ones it names.
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sft")
    mode.add_argument("--model", help="Score base, submitted, a local adapter directory, or repo@revision alone")
    p.add_argument("--seed", type=int, help="Draw 200 fresh worlds starting at index 200 times this seed")
    p.add_argument("--count", type=int, help="Worlds to score from the start of the seed's block (default 200)")
    p.add_argument("--controls", action="store_true", help="Score the fixed controls for a corrected evaluation seed")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--confirm", metavar="STEP300", help="Run the preregistered checkpoint comparison.")
    p.add_argument("--full", action="store_true")
    p.add_argument("--supplement", action="store_true", help="Add an example-free SFT arm on seed 1.")
    p.add_argument("--checkpoint", nargs=2, action="append", default=[], metavar=("STEP", "ADAPTER"))
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args(argv)
    if args.sft is not None:
        given = (("--seed", args.seed), ("--count", args.count), ("--controls", args.controls or None))
        ignored = [f for f, v in given if v is not None]
        if ignored:
            p.error("only valid with --model: " + ", ".join(ignored))
    else:
        given = (("--confirm", args.confirm), ("--full", args.full), ("--supplement", args.supplement))
        ignored = [f for f, v in (*given, ("--checkpoint", args.checkpoint)) if v]
        if ignored:
            p.error("only valid with --sft: " + ", ".join(ignored))
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("Choose an empty output directory")
    return args


def main():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    args = parse_args()
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, padding_side="left")
    if args.model is not None:
        return fresh_arm(args, tok)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = qa_populations()
    frozen = json.loads((Path(__file__).parent.parent / "artifacts/eval-cohorts.json").read_text())["cohorts"]
    cohorts = {seed: list(evaluation_worlds(seed)) for seed in (1, 2, 3)}
    for seed, worlds in cohorts.items():
        digest = hashlib.sha256("".join(fingerprint(w) for _, _, w in worlds).encode()).hexdigest()
        assert digest == frozen[str(seed)]["sha256"]
    sft = adapter_path(args.sft)
    PeftConfig.from_pretrained(sft)
    for _, path in args.checkpoint:
        PeftConfig.from_pretrained(adapter_path(path))
    if args.confirm:
        confirmations = confirmation_worlds()
        PeftConfig.from_pretrained(adapter_path(args.confirm))
    world = cohorts[1][0][2]
    for few_shot in (False, True):
        txt = render(tok, prompt(world, few_shot=few_shot), declarations(world))
        assert ("Worked examples" in txt) == few_shot and "<|tool>declaration:" in txt
    if args.cpu_proof:
        write_records(args.out, "proof", [{"worlds": 1200, "qa": sum(map(len, groups.values()))}])
        return
    base = load_base()
    model = PeftModel.from_pretrained(base, sft, adapter_name="sft").eval()
    schedule = [(arm, seed) for seed in ((1, 2, 3) if args.full else (1,)) for arm in ("base", "sft")]
    if args.supplement:
        schedule.append(("zero", 1))
    for step, path in args.checkpoint:
        name = "step-" + step
        model.load_adapter(adapter_path(path), adapter_name=name)
        schedule.append((name, 1))
    if args.confirm:
        model.load_adapter(adapter_path(args.confirm), adapter_name="step-300")
        schedule = [(arm, seed) for seed in confirmations for arm in ("base", "sft", "step-300")]
        schedule.extend(("step-300", seed) for seed in cohorts)
    deadline = float(os.environ.get("EVAL_DEADLINE", "inf"))
    scores = {}
    batch_size = 32
    for arm, seed in schedule:
        core = bool(args.confirm) or arm in ("base", "sft")
        if arm != "base":
            model.set_adapter("sft" if arm == "zero" else arm)
        with model.disable_adapter() if arm == "base" else contextlib.nullcontext():
            counts = collections.Counter()
            passed = collections.Counter()
            splits = ("fresh",) if arm.startswith("step-") else ("held", "fresh")
            if args.confirm:
                splits = ("fresh",) if seed in confirmations else ("held",)
            for split in splits:
                if args.confirm and seed in confirmations:
                    items = confirmations[seed]
                else:
                    items = [(i, w) for kind, i, w in cohorts[seed] if kind == split]
                if not (args.full or args.confirm):
                    items = items[:4]
                for start in range(0, len(items), batch_size):
                    if not core and time.time() + 110 > deadline:
                        print("Optional arms stopped at time guard", arm, seed, split, start, flush=True)
                        return
                    batch = items[start : start + batch_size]
                    rows = run_batch(model, tok, batch, arm != "zero")
                    for row, (_, w) in zip(rows, batch, strict=True):
                        label_world(row, w, split)
                    write_records(args.out, f"{arm}-{seed}-{split}-{start:03d}", rows)
                    counts[split] += len(rows)
                    passed[split] += sum(r["strict"] for r in rows)
            if core and (not args.confirm or seed in cohorts):
                controls = run_controls(model, tok, groups, seed, 32 if args.full or args.confirm else 3)
                write_records(args.out, f"{arm}-{seed}-controls", controls)
                for row in controls:
                    counts[row["kind"]] += 1
                    passed[row["kind"]] += row["correct"]
            scores[f"{arm}-{seed}"] = {k: [passed[k], n] for k, n in counts.items()}
            print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()

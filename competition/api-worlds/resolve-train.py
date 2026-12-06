"""Train the resolution-note adapter with Halo, then score development arms in the same job.

The pilot stage trains on the first third of the groups and scores both prompt-only baselines
and its last update. The full stage trains on every group and scores its later checkpoints,
so one is chosen on development worlds under all gates jointly.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from cohorts import content_shingles, fingerprint
from handbooks import corpus, eval_world, prompt, render, render_rows, seed_items, training_worlds
from native import declarations
from rollout import load, score_seed
from sft import save
from smoke import MODEL, REVISION

SOURCE = Path(__file__).resolve().parent
ARTIFACTS = SOURCE.parent / "artifacts"
GROUPS = {"pilot": 120, "full": 360}


def write_rows(path, tokenizer, groups):
    """Write the token rows of the first `groups` groups and return their receipt."""
    rows = tokens = supervised = longest = 0
    with path.open("x") as stream:
        for _, _, world, later in corpus(groups):
            for row in render_rows(tokenizer, world, later):
                rows += 1
                tokens += len(row["input_ids"])
                longest = max(longest, len(row["input_ids"]))
                supervised += sum(label != -100 for label in row["labels"])
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "rows": rows,
        "input_tokens": tokens,
        "supervised_tokens": supervised,
        "max_length": longest,
        "sha256": digest,
    }


def overlap(groups):
    """Exact and near matches between the training worlds and every evaluation world.

    Worlds are compared by full hash and by five-grams of their content with identifiers removed.
    Nothing about an evaluation world is printed.
    """
    protocol = json.loads((ARTIFACTS / "resolve-protocol.json").read_text())
    splits = {"dev": "development", "test": "test", "confirm": "confirm", "probe": "probe"}
    held = [
        w for split, name in splits.items() for seed in protocol[name]["seeds"] for _, w in seed_items(split, seed)
    ]
    hashes = [fingerprint(w) for w in held]
    assert len(set(hashes)) == len(held)
    features = [content_shingles(w) for w in held]
    exact = worlds = 0
    closest = 0.0
    for _, _, world in training_worlds(groups):
        worlds += 1
        exact += fingerprint(world) in hashes
        shingles = content_shingles(world)
        for other in features:
            shared = len(shingles & other)
            closest = max(closest, shared / (len(shingles) + len(other) - shared))
    assert exact == 0 and closest < 0.80
    return {
        "training_worlds": worlds,
        "evaluation_worlds": len(held),
        "exact_matches": exact,
        "max_fivegram_jaccard": closest,
        "evaluation_population_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
    }


def prepare(root, snap, tokenizer, stage):
    """Bake the rows as a Halo preprocessed dataset and check that Halo accepts recipe and labels."""
    import yaml
    from datasets import Dataset, DatasetDict

    from halo.data.chat_render import resolve_final_turn_closers
    from halo.data.collators.padded import TRLDataCollatorForLanguageModeling
    from halo.data.preprocessed.metadata import (
        PreprocessedDatasetMetadata,
        PreprocessingConfig,
        verify_preprocessed_dataset,
    )
    from halo.data.preprocessed.shard_index import write_stamped_sidecar
    from halo.data.preprocessed.tokenization import resolve_label_eos_token_ids
    from halo.data.sources.loading import load_datasets_auto
    from halo.data.sources.paths import METADATA_FILE

    expected = json.loads((ARTIFACTS / "resolve-data.json").read_text())[stage]
    raw = root / "train.jsonl"
    receipt = write_rows(raw, tokenizer, GROUPS[stage])
    assert all(receipt[k] == expected[k] for k in receipt), receipt
    conf = yaml.safe_load((SOURCE / "resolve-sft.yaml").read_text())
    context = conf["max_length"]
    assert receipt["max_length"] <= context
    ds = Dataset.from_json(str(raw))
    # Four evenly spaced checkpoints. The last one is at most three updates short of the epoch.
    quarter = len(ds) // 4
    baked = root / "baked"
    conf.update(dataset=str(baked), model_name_or_path=snap, output_dir=str(root / "epoch"), save_steps=quarter)
    cfg = PreprocessingConfig(
        model_name_or_path=snap,
        max_length=context,
        conversation_field="messages",
        tools_field="tools",
        pad_token=conf["pad_token"],
        train_on_completions_only=True,
        assistant_message_template=conf["assistant_message_template"],
    )
    eos = resolve_label_eos_token_ids(cfg, tokenizer)
    metadata = PreprocessedDatasetMetadata(
        model_name=snap,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=tokenizer.chat_template,
        eos_token_ids=sorted(eos),
        final_turn_closer_ids=resolve_final_turn_closers(tokenizer, eos, template_owner=tokenizer),
        max_length=context,
        train_on_completions_only=True,
        total_train_examples=len(ds),
        config=asdict(cfg),
    )
    DatasetDict({"train": ds}).save_to_disk(str(baked))
    write_stamped_sidecar(str(baked / METADATA_FILE), metadata)
    reloaded, preprocessed = load_datasets_auto(str(baked), None, None)
    assert preprocessed and len(reloaded["train"]) == len(ds)
    verify_preprocessed_dataset(metadata, context, snap, True, cfg, False, tokenizer, eos)
    collate = TRLDataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
    for row in reloaded["train"].select(range(16)):
        assert collate([row])["labels"][0].tolist() == row["labels"]
    recipe = root / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(conf))
    # Importing the trainer proves the image resolves every Halo module the recipe needs.
    subprocess.run([sys.executable, "-c", "import runpy;runpy.run_path('scripts/training/sft.py')"], check=True)
    save(root, "render", {**receipt, "context": context, "save_steps": quarter})
    return recipe, quarter


def train(root, recipe, quarter):
    """One Halo epoch on one GPU. Returns compact adapters for the three later checkpoints."""
    import torch
    from safetensors.torch import load_file

    assert torch.cuda.device_count() == 1
    started = time.monotonic()
    subprocess.run([sys.executable, "scripts/training/sft.py", str(recipe)], check=True)
    adapters = {}
    for step in (4 * quarter, 3 * quarter, 2 * quarter):
        ckpt = root / "epoch" / f"checkpoint-{step}"
        adapter = next(ckpt.rglob("adapter_config.json")).parent
        weights = adapter / "adapter_model.safetensors"
        tensors = load_file(str(weights))
        assert all(t.isfinite().all() for t in tensors.values())
        assert any(t.count_nonzero() for k, t in tensors.items() if "lora_B" in k)
        compact = root / "adapters" / f"step-{step}"
        compact.mkdir(parents=True)
        shutil.copyfile(weights, compact / weights.name)
        config = json.loads((adapter / "adapter_config.json").read_text())
        config.update(base_model_name_or_path=MODEL, revision=REVISION)
        (compact / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
        adapters[f"step-{step}"] = str(compact)
    state = json.loads((root / "epoch" / f"checkpoint-{4 * quarter}" / "trainer_state.json").read_text())
    logs = [x for x in state["log_history"] if "loss" in x]
    assert logs and all(math.isfinite(x["loss"]) for x in logs)
    save(
        root,
        "loss",
        {"updates": state["global_step"], "history": logs, "training_seconds": time.monotonic() - started},
    )
    return adapters


def main():
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--stage", choices=list(GROUPS), required=True)
    p.add_argument("--cpu-proof", action="store_true", help="Stop after Halo accepts the baked rows and the recipe")
    p.add_argument("--rows-only", action="store_true", help="Write the token rows and print their receipt")
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    opts = {"repo_id": MODEL, "revision": REVISION, "token": False}
    snap = snapshot_download(**opts, allow_patterns=["*.json", "*.jinja"])
    tokenizer = AutoTokenizer.from_pretrained(snap, padding_side="left")
    if args.rows_only:
        receipt = write_rows(root / "train.jsonl", tokenizer, GROUPS[args.stage])
        sys.stdout.write(json.dumps({**receipt, "overlap": overlap(GROUPS[args.stage])}, indent=2) + "\n")
        return
    recipe, quarter = prepare(root, snap, tokenizer, args.stage)
    world = eval_world("dev", 0)
    for style in ("note", "plain"):
        assert "<|tool>declaration:" in render(tokenizer, prompt(world, style), declarations(world))
    if args.cpu_proof:
        return
    snapshot_download(**opts, allow_patterns=["*.safetensors"])
    adapters = train(root, recipe, quarter)
    last = f"step-{4 * quarter}"
    # Arms run in order of need, so a time guard drops only the optional ones.
    arms = ["base", last, "plain"] if args.stage == "pilot" else list(adapters)
    model = load(adapters)
    deadline = float(os.environ.get("JOB_DEADLINE", "inf"))
    seeds = json.loads((ARTIFACTS / "resolve-protocol.json").read_text())["development"]["seeds"]
    for name in arms:
        for seed in seeds:
            if (
                score_seed(model, tokenizer, name, "dev", seed, root / "dev", lambda: time.time() + 150 > deadline)
                is None
            ):
                sys.stdout.write(f"Time guard stopped the development arms at {name} seed {seed}\n")
                return


if __name__ == "__main__":
    main()

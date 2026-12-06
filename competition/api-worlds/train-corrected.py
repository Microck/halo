"""One fixed epoch on per-turn native-generation prefixes, retaining only the last compact adapter."""

import argparse
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from corrected import render_rows, training_worlds
from native import declarations, prompt
from pilot import render
from sft import save
from smoke import MODEL, REVISION
from worlds import generate

SOURCE = Path(__file__).resolve().parent
CONTEXT = 2304
STEPS = 2259


def prepare(root, snap, tok):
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

    expected = json.loads((SOURCE.parent / "artifacts/corrected-data.json").read_text())
    raw = root / "train.jsonl"
    with raw.open("x") as stream:
        for world in training_worlds():
            for row in render_rows(tok, world):
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    with raw.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]
    ds = Dataset.from_json(str(raw))
    assert len(ds) == expected["rows"] == STEPS * 2
    assert max(map(len, ds["input_ids"])) == expected["max_length"] <= CONTEXT
    conf = yaml.safe_load((SOURCE / "policy-sft.yaml").read_text())
    baked = root / "baked"
    conf.update(
        dataset=str(baked),
        model_name_or_path=snap,
        output_dir=str(root / "epoch"),
        max_length=CONTEXT,
        save_steps=STEPS,
        save_total_limit=1,
        logging_nan_inf_filter=False,
    )
    cfg = PreprocessingConfig(
        model_name_or_path=snap,
        max_length=CONTEXT,
        conversation_field="messages",
        tools_field="tools",
        pad_token=conf["pad_token"],
        train_on_completions_only=True,
        assistant_message_template=conf["assistant_message_template"],
    )
    eos = resolve_label_eos_token_ids(cfg, tok)
    metadata = PreprocessedDatasetMetadata(
        model_name=snap,
        tokenizer_vocab_size=len(tok),
        rendered_chat_template=tok.chat_template,
        eos_token_ids=sorted(eos),
        final_turn_closer_ids=resolve_final_turn_closers(tok, eos, template_owner=tok),
        max_length=CONTEXT,
        train_on_completions_only=True,
        total_train_examples=len(ds),
        config=asdict(cfg),
    )
    DatasetDict({"train": ds}).save_to_disk(str(baked))
    write_stamped_sidecar(str(baked / METADATA_FILE), metadata)
    reloaded, preprocessed = load_datasets_auto(str(baked), None, None)
    assert preprocessed and len(reloaded["train"]) == len(ds)
    verify_preprocessed_dataset(metadata, CONTEXT, snap, True, cfg, False, tok, eos)
    collate = TRLDataCollatorForLanguageModeling(pad_token_id=tok.pad_token_id)
    for row in reloaded["train"].select(range(16)):
        assert collate([row])["labels"][0].tolist() == row["labels"]
    path = root / "recipe.yaml"
    path.write_text(yaml.safe_dump(conf))
    subprocess.run([sys.executable, "-c", "import runpy;runpy.run_path('scripts/training/sft.py')"], check=True)
    save(
        root,
        "render",
        dict(sha256=expected["sha256"], rows=len(ds), max_length=expected["max_length"], context=CONTEXT),
    )
    return path


def main():
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    opts = {"repo_id": MODEL, "revision": REVISION, "token": False}
    snap = snapshot_download(**opts, allow_patterns=["*.json", "*.jinja"])
    tok = AutoTokenizer.from_pretrained(snap)
    recipe = prepare(root, snap, tok)
    if args.cpu_proof:
        return
    assert torch.cuda.device_count() == 2
    snapshot_download(**opts, allow_patterns=["*.safetensors"])
    started = time.monotonic()
    subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=2", "scripts/training/sft.py", str(recipe)], check=True
    )
    ckpt = root / "epoch" / f"checkpoint-{STEPS}"
    state = json.loads((ckpt / "trainer_state.json").read_text())
    assert state["global_step"] == STEPS and math.isclose(state["epoch"], 1.0)
    logs = [x for x in state["log_history"] if "loss" in x]
    first = statistics.mean(x["loss"] for x in logs if x["step"] <= 100)
    last = statistics.mean(x["loss"] for x in logs if x["step"] > STEPS - 100)
    assert all(math.isfinite(x["loss"]) for x in logs) and last < first
    save(
        root,
        "loss",
        dict(
            updates=STEPS,
            epoch=state["epoch"],
            first_mean=first,
            last_mean=last,
            history=logs,
            training_seconds=time.monotonic() - started,
        ),
    )
    adapter = next(ckpt.rglob("adapter_config.json")).parent
    weights = adapter / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    assert all(t.isfinite().all() for t in tensors.values()) and any(
        t.count_nonzero() for k, t in tensors.items() if "lora_B" in k
    )
    compact = root / "last"
    compact.mkdir()
    shutil.copyfile(weights, compact / weights.name)
    config = json.loads((adapter / "adapter_config.json").read_text())
    config.update(base_model_name_or_path=MODEL, revision=REVISION)
    (compact / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    model = Gemma4ForConditionalGeneration.from_pretrained(
        snap, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager"
    )
    model = PeftModel.from_pretrained(model, str(compact)).eval()
    w = generate("dev", 13)
    text = render(tok, prompt(w), declarations(w))
    tokens = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        assert model(**tokens, logits_to_keep=1).logits.isfinite().all()
    save(
        root,
        "reload",
        dict(
            sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            bytes=weights.stat().st_size,
            step=STEPS,
            finite_logits=True,
        ),
    )


if __name__ == "__main__":
    main()

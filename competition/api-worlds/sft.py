"""One epoch of Halo attention LoRA, followed by checkpoint reload and paired native dev replay."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from pilot import native_batch
from smoke import MODEL, REVISION


def save(root, name, payload):
    tmp = root / (name + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(root / (name + ".json"))


def prepare(root, snapshot, tokenizer):
    import yaml
    from datasets import load_dataset
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
    from halo.data.conversation import parse_tool_call_arguments, resolve_row_tools
    from halo.data.turn_markers import resolve_eos_token_ids
    from transformers import AutoConfig, GenerationConfig

    source = Path(__file__).parent
    subprocess.run([sys.executable, str(source / "native.py"), str(root / "data")], check=True)
    data = root / "data" / "train.jsonl"
    expected = json.loads((source.parent / "artifacts/prompt-pilot.json").read_text())["data_sha256"]["train.jsonl"]
    assert hashlib.sha256(data.read_bytes()).hexdigest() == expected
    config = yaml.safe_load((source / "policy-sft.yaml").read_text())
    config.update(model_name_or_path=snapshot, dataset=[str(data)], output_dir=str(root / "adapter"))
    path = root / "sft.yaml"
    path.write_text(yaml.safe_dump(config))
    ds = load_dataset("json", data_files=str(data), split="train")
    assert len(ds) == 2000
    collator = DataCollatorForCompletionOnlyLM(
        response_prompt_template=config["assistant_message_template"],
        tokenizer=tokenizer,
        eos_token_ids=resolve_eos_token_ids(
            tokenizer, AutoConfig.from_pretrained(snapshot), GenerationConfig.from_pretrained(snapshot)
        ),
    )
    for i in range(12):
        row = ds[i]
        msgs = parse_tool_call_arguments(row["messages"])
        ids = tokenizer.apply_chat_template(
            msgs, tools=resolve_row_tools(row, "tools"), tokenize=True, enable_thinking=False, return_dict=False
        )
        labels = collator([{"input_ids": ids}])["labels"][0]
        learned = tokenizer.decode(labels[labels != -100].tolist())
        assert msgs[-1]["content"] in learned and '"items"' not in learned
        assert learned.count("<|tool_call>") == sum(bool(m.get("tool_calls")) for m in msgs)
    subprocess.run([sys.executable, "-c", "import runpy;runpy.run_path('scripts/training/sft.py')"], check=True)
    save(
        root,
        "preflight",
        {"sha256": expected, "rows": len(ds), "native_masks_checked": 12, "context": config["max_length"]},
    )
    return path


def main():
    import torch
    from peft import PeftModel
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    opts = dict(repo_id=MODEL, revision=REVISION, token=False)
    snap = snapshot_download(**opts, allow_patterns=["*.json", "*.jinja"])
    tok = AutoTokenizer.from_pretrained(snap, padding_side="left")
    path = prepare(root, snap, tok)
    if args.cpu_proof:
        return
    assert torch.cuda.device_count() == 2
    snapshot_download(**opts, allow_patterns=["*.safetensors"])
    started = time.monotonic()
    proc = subprocess.Popen(
        ["torchrun", "--standalone", "--nproc_per_node=2", "scripts/training/sft.py", str(path)],
        start_new_session=True,
    )
    # Reserve time for a verified dev score even if the epoch runs slower than the smoke.
    timed_out = False
    try:
        deadline = os.environ.get("JOB_DEADLINE")
        proc.wait(timeout=max(1, float(deadline) - time.time() - 240) if deadline else None)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=45)
    if proc.returncode and not timed_out:
        raise RuntimeError(f"SFT exited {proc.returncode}")
    checkpoints = sorted(
        (root / "adapter").glob("checkpoint-*/trainer_state.json"), key=lambda f: int(f.parent.name.split("-")[-1])
    )
    state = json.loads(checkpoints[-1].read_text())
    losses = [v for v in state["log_history"] if "loss" in v]
    assert losses and all(math.isfinite(v["loss"]) and v["loss"] > 0 for v in losses)
    save(
        root,
        "train",
        {
            "seconds": time.monotonic() - started,
            "step": state["global_step"],
            "epoch": state["epoch"],
            "time_guard": timed_out,
            "history": losses,
        },
    )
    model = Gemma4ForConditionalGeneration.from_pretrained(
        snap, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager"
    )
    adapter = next(checkpoints[-1].parent.rglob("adapter_config.json")).parent
    model = PeftModel.from_pretrained(model, adapter).eval()
    for start in range(0, 64, 8):
        begin = time.monotonic()
        rows = native_batch(model, tok, start, 8)
        save(root, f"native-{start:02}", {"seconds": time.monotonic() - begin, "rows": rows})


if __name__ == "__main__":
    main()

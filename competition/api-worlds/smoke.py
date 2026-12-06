"""Halo SFT smoke and batched, greedy dev pilot. All outputs live under the supplied scratch path."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from episodes import demonstrate, instruction
from worlds import Server, generate, verify

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def evaluate(model, tokenizer, start, count):
    import torch

    worlds = [generate("dev", i) for i in range(start, start + count)]
    servers = [Server(w) for w in worlds]
    histories = [[dict(role="user", content=instruction(w))] for w in worlds]
    finals = [None] * count
    active = list(range(count))
    for _ in range(16):
        if not active:
            break
        prompts = [
            tokenizer.apply_chat_template(
                histories[i], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for i in active
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=160, pad_token_id=tokenizer.pad_token_id)
        answers = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        continuing = []
        for i, answer in zip(active, answers, strict=True):
            answer = answer.strip()
            try:
                obj = json.loads(answer)
            except ValueError:
                obj = None
            if isinstance(obj, dict) and set(obj) == {"endpoint", "arguments"}:
                reply = servers[i].call(obj["endpoint"], obj["arguments"])
                histories[i].extend(
                    [dict(role="assistant", content=answer), dict(role="user", content=json.dumps(reply))]
                )
                continuing.append(i)
            else:
                histories[i].append(dict(role="assistant", content=answer))
                finals[i] = obj
        active = continuing
    return [dict(seed=start + i, **verify(s, finals[i]), messages=histories[i]) for i, s in enumerate(servers)]


def main():
    import yaml
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from peft import PeftModel
    from transformers import Gemma4ForConditionalGeneration

    p = argparse.ArgumentParser()
    p.add_argument("scratch", type=Path)
    p.add_argument("--cpu-proof", action="store_true")
    args = p.parse_args()
    root = args.scratch
    root.mkdir(exist_ok=True, parents=True)

    def receipt(name, content):
        tmp = root / (name + ".tmp")
        tmp.write_text(json.dumps(content))
        tmp.replace(root / (name + ".json"))

    options = dict(repo_id=MODEL, revision=REVISION, token=False)
    snapshot = snapshot_download(**options, allow_patterns=["*.json", "*.jinja"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left")
    assert AutoConfig.from_pretrained(snapshot).model_type == "gemma4"
    train = root / "train.jsonl"
    with train.open("w") as out:
        for i in range(96):
            trace = demonstrate(generate("train", i))
            ids = tokenizer.apply_chat_template(trace["messages"], tokenize=True, return_dict=False)
            if len(ids) > 2048:
                raise ValueError(f"Trace {i} exceeds smoke length: {len(ids)}")
            out.write(json.dumps(trace) + "\n")
    config = yaml.safe_load(Path("examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml").read_text())
    config.update(
        model_name_or_path=snapshot,
        expert_parallel_size=1,
        fp32_experts=False,
        dataset=[str(train)],
        output_dir=str(root / "adapter"),
        max_steps=20,
        max_length=2048,
        gradient_accumulation_steps=1,
        per_device_train_batch_size=1,
        packing=False,
        train_on_completions_only=True,
        save_steps=20,
        eval_strategy="no",
        report_to="none",
        warmup_steps=1,
        learning_rate=1e-4,
        seed=13,
        use_peft=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    path = root / "smoke.yaml"
    path.write_text(yaml.safe_dump(config))
    subprocess.run([sys.executable, "-c", "import runpy; runpy.run_path('scripts/training/sft.py')"], check=True)
    receipt("preflight", dict(examples=96, revision=REVISION, shape="h200x2", steps=20))
    if args.cpu_proof:
        return
    import torch

    assert torch.cuda.device_count() == 2
    snapshot_download(**options, allow_patterns=["*.safetensors"])
    receipt(
        "weights", dict(revision=REVISION, bytes=sum(p.stat().st_size for p in Path(snapshot).glob("*.safetensors")))
    )
    start = time.monotonic()
    subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=2", "scripts/training/sft.py", str(path)], check=True
    )
    checkpoint = root / "adapter" / "checkpoint-20"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    losses = [v["loss"] for v in state["log_history"] if "loss" in v]
    import math

    assert state["global_step"] == 20 and losses and all(math.isfinite(x) and x > 0 for x in losses)
    receipt("train", dict(seconds=time.monotonic() - start, losses=losses, log=state["log_history"]))
    adapter_cfg = next(checkpoint.rglob("adapter_config.json"))
    model = Gemma4ForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager"
    )
    model = PeftModel.from_pretrained(model, adapter_cfg.parent).eval()
    # PEFT loads and executes the saved weights before the untouched base pilot.
    probe = evaluate(model, tokenizer, 0, 1)
    receipt("reload", dict(generated=bool(probe[0]["messages"][-1]["content"])))
    with model.disable_adapter():
        for start in range(0, 32, 8):
            begin = time.monotonic()
            rows = evaluate(model, tokenizer, start, 8)
            receipt(f"base-{start:02}", dict(rows=rows, seconds=time.monotonic() - begin))


if __name__ == "__main__":
    main()

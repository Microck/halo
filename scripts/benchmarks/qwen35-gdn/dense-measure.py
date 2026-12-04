"""One-GPU Qwen3.5 completion-only SFT. Run from the Halo checkout being measured."""

import argparse
import hashlib
import itertools
import json
import statistics
import tempfile
import time
from pathlib import Path

import halo  # Install Halo dispatch before importing model classes.

# isort: split

import numpy as np
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText

from halo.kernels.fla_launch import apply_fla_launch_options
from halo.model_loading.liger.dispatch import apply_liger_kernel
from scripts.benchmarks.reference import data

DATA_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
SEED = 4263


def build_corpus(model, revision):
    row = {"id": "dense-ultrachat", "model": {"id": model, "revision": revision}}
    render = {
        "conversation_field": "messages",
        "assistant_message_template": "<|im_start|>assistant\n",
        "train_on_completions_only": True,
        "pad_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
    }
    tokenizer, path = data.load_row_tokenizer(row, render, 32768)
    config = data.build_preprocessing_config(render, path, 32768)
    source = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", revision=DATA_REVISION, streaming=True)
    source = Dataset.from_list(list(itertools.islice(source, 512)))
    with tempfile.TemporaryDirectory() as scratch:
        conversations = list(data.TokenizedConversations(source, tokenizer, config, Path(scratch) / "bake"))
    return np.stack([np.concatenate(column) for column in zip(*conversations, strict=True)]).astype("<i4")


def measure(model, revision, corpus, seq, batch, steps):
    assert Path(halo.__file__).resolve().parent == (Path.cwd() / "halo").resolve()
    torch.manual_seed(SEED)
    config = AutoConfig.from_pretrained(model, revision=revision)
    apply_liger_kernel(config)
    apply_fla_launch_options()
    network = AutoModelForImageTextToText.from_pretrained(
        model,
        revision=revision,
        config=config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    targets = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"
    network = get_peft_model(
        network,
        LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0, bias="none", target_modules=targets),
    )
    network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    network.enable_input_require_grads()
    network.train()
    params = [p for p in network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0, fused=True)
    digest = hashlib.sha256()
    samples = []
    indices = np.arange(batch * seq)
    for step in range(steps):
        # Contiguous complete conversations form one causal stream. Wrap at the fixed corpus boundary.
        offsets = (step * len(indices) + indices) % corpus.shape[1]
        rows = np.ascontiguousarray(corpus[:, offsets]).reshape(2, batch, seq)
        digest.update(rows.tobytes())
        ids, labels = torch.from_numpy(rows).to(device="cuda", dtype=torch.long).unbind()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = network(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert torch.isfinite(loss) and torch.isfinite(norm) and norm > 0
        samples.append(
            {
                "seconds": elapsed,
                "loss": loss.item(),
                "grad_norm": norm.item(),
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        )
    # Median of updates 3 onward, so one slow update (cold caches, host noise) cannot move the score.
    seconds = statistics.median(s["seconds"] for s in samples[2:]) if steps > 2 else samples[-1]["seconds"]
    return {
        "model": model,
        "revision": revision,
        "seed": SEED,
        "seq": seq,
        "batch": batch,
        "hardware": torch.cuda.get_device_name(),
        "trainable": sum(p.numel() for p in params),
        "batch_sha256": digest.hexdigest(),
        "samples": samples,
        "seconds": seconds,
        "tokens_per_second": seq * batch / seconds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("seq", type=int)
    parser.add_argument("batch", type=int)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--corpus", type=Path, help="Prebuilt output of build_corpus for this checkpoint")
    args = parser.parse_args()
    corpus = np.load(args.corpus) if args.corpus else build_corpus(args.model, args.revision)
    try:
        record = measure(args.model, args.revision, corpus, args.seq, args.batch, args.steps)
    except torch.OutOfMemoryError as exc:
        print("CUDA_OOM", str(exc), flush=True)
        raise SystemExit(75) from None
    print("SFT_RESULT", json.dumps(record, allow_nan=False), flush=True)

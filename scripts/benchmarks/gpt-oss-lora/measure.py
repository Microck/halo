"""Run one arm of the single-GPU GPT-OSS attention LoRA sweep from the checkout being measured."""

import gc
import itertools
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import halo

# isort: split

import numpy as np
import torch
import yaml
from datasets import Dataset, load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssDecoderLayer

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import grouped_mm
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.models.gradient_checkpointing import install_recompute_scopes, scoped_checkpoint_func
from scripts.benchmarks.reference import canonical, data, recording, rows
from scripts.benchmarks.reference.launching import search_max_batch

CONFIG = json.loads(Path(__file__).with_name("workload.json").read_text())
GIB = 2**30


def prepare(out, row):
    """Render the pinned conversations once and use the kit's row joiner at each length."""
    path = snapshot_download(
        CONFIG["model"],
        revision=CONFIG["revision"],
        allow_patterns=[*canonical.TOKENIZER_FILES, "*.safetensors"],
        max_workers=min(4, int(os.environ["HALO_DATASET_NUM_PROC"])),
    )
    render = yaml.safe_load(Path(row["config"]).read_text())
    config = canonical.build_preprocessing_config(render, path, max(CONFIG["lengths"]))
    tokenizer = canonical.load_tokenizer(config)
    stream = load_dataset(
        CONFIG["dataset"], split=CONFIG["split"], revision=CONFIG["dataset_revision"], streaming=True
    )
    source = Dataset.from_list(list(itertools.islice(stream, CONFIG["source_rows"])))
    assert len(source) == CONFIG["source_rows"]
    with tempfile.TemporaryDirectory() as scratch:
        conversations = list(data.TokenizedConversations(source, tokenizer, config, Path(scratch) / "bake"))
    if not conversations:
        raise ValueError("The pinned source yielded no trainable conversations")
    for seq in CONFIG["lengths"]:
        count = CONFIG["steps"] * rows.resolve_largest_batch(row, seq)
        # Cycle only at a conversation boundary if a large batch exhausts the fixed source.
        packed = data.join_conversations(itertools.cycle(conversations), seq, count)
        np.save(out / f"{seq}.npy", np.stack([[r["input_ids"], r["labels"]] for r in packed]))
    (out / "snapshot.txt").write_text(path)


def network(path, config):
    torch.manual_seed(CONFIG["seed"])
    applied = apply_liger_kernel(config, {"fused_linear_cross_entropy": True}, needs_ep_layers=True)
    assert applied and applied["fused_linear_cross_entropy"]
    attention = CONFIG["attention"]
    model = AutoModelForCausalLM.from_pretrained(
        path, config=config, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=attention
    )
    apply_sinks_policy(model, config, policy=SinksPolicy.NEUTRALIZED, attn_implementation=attention)
    ep = EPConfig(1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=False)
    model = apply_ep_layers(model, ep)
    model = get_peft_model(model, LoraConfig(**CONFIG["lora"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    install_recompute_scopes(model)
    model.train()
    layers = [m for m in model.modules() if isinstance(m, GptOssDecoderLayer)]
    assert len(layers) == config.num_hidden_layers
    assert all(
        layer.gradient_checkpointing and isinstance(layer.mlp, EPGptOssMoELayer) and layer.mlp._use_grouped_mm
        for layer in layers
    )
    return model, [(layer, layer._gradient_checkpointing_func) for layer in layers]


def measure(model, initial, layers, corpus, batch, steps, side):
    torch.manual_seed(CONFIG["seed"])
    params = []
    with torch.no_grad():
        for param, value in initial:
            param.copy_(value)
            param.grad = None
            params.append(param)
    for layer, stock in layers:
        layer._gradient_checkpointing_func = stock
    opt = torch.optim.AdamW(params, lr=CONFIG["learning_rate"], weight_decay=0, fused=True)
    torch.cuda.empty_cache()
    samples = []
    policy = None
    budget = 0
    for i in range(steps):
        ids, labels = torch.from_numpy(corpus[i * batch : (i + 1) * batch]).long().unbind(dim=1)
        batch_hash = recording.batch_digest({"input_ids": ids, "labels": labels})
        ids, labels = ids.cuda(), labels.cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        cached = budget - policy.available_bytes if policy else 0
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        assert torch.isfinite(loss) and torch.isfinite(norm) and norm > 0
        assert policy is None or policy.available_bytes == budget
        samples.append(
            {
                "seconds": elapsed,
                "loss": loss.item(),
                "grad_norm": norm.item(),
                "digest": batch_hash,
                "peak_bytes": peak,
                "cached_bytes": cached,
            }
        )
        if i == 0 and side == "head":
            # Adapt to this shape's uncached peak. Leave 4 GiB plus 20% of the remaining slack for workspace.
            free, _ = torch.cuda.mem_get_info()
            budget = max(0, int(0.8 * (free + torch.cuda.memory_reserved() - peak - 4 * GIB)))
            policy = grouped_mm.FrozenExpertCheckpoint(budget)
            for layer, _ in layers:
                layer._gradient_checkpointing_func = scoped_checkpoint_func(policy)
    timed = samples[CONFIG["warmup"] :]
    rate = len(timed) * batch * corpus.shape[2] / sum(x["seconds"] for x in timed) if timed else None
    return {"samples": samples, "tokens_per_second": rate, "budget": budget}


def run(out, index):
    assert Path(halo.__file__).resolve().parent == (Path.cwd() / "halo").resolve()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    row = rows.load_rows()[CONFIG["recipe"]]
    assert (row["model"]["id"], row["model"]["revision"]) == (CONFIG["model"], CONFIG["revision"])
    assert (row["dataset"]["id"], row["dataset"]["split"], row["dataset"]["revision"]) == (
        CONFIG["dataset"],
        CONFIG["split"],
        CONFIG["dataset_revision"],
    )
    if index == 0:
        prepare(out, row)
    path = (out / "snapshot.txt").read_text()
    config = AutoConfig.from_pretrained(path, output_router_logits=False, use_cache=False)
    model, layers = network(path, config)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 8 * model.config.num_hidden_layers and all("lora_" in n for n, _ in trainable)
    initial = [(p, p.detach().clone()) for _, p in trainable]
    side = CONFIG["sides"][index]
    record = {
        "side": side,
        "gpu": torch.cuda.get_device_name(),
        "initial": recording.digest(trainable),
        "probes": [],
        "points": [],
    }
    target = out / f"arm-{index}.json"
    plan = json.loads((out / "arm-0.json").read_text())["points"] if index else None
    for seq in CONFIG["lengths"]:
        corpus = np.load(out / f"{seq}.npy")

        def fits(batch, seq=seq, corpus=corpus):
            try:
                trial = measure(model, initial, layers, corpus, batch, 2, "base")
            except torch.cuda.OutOfMemoryError:
                trial = None
            if trial is None:
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            record["probes"].append({"seq": seq, "batch": batch, "trial": trial})
            target.write_text(json.dumps(record, allow_nan=False))
            return trial is not None

        for kind in ("batch1", "max"):
            if kind == "batch1":
                batch = 1
            elif plan is None:
                batch = search_max_batch(fits, row["max_batch_probe"])
                if not batch:
                    raise RuntimeError(f"Base cannot train {seq}x1")
            else:
                batch = plan[len(record["points"])]["batch"]
            trial = measure(model, initial, layers, corpus, batch, CONFIG["steps"], side)
            point = dict(seq=seq, batch=batch, kind=kind, **trial, updated=recording.digest(trainable))
            assert point["updated"] != record["initial"]
            record["points"].append(point)
            target.write_text(json.dumps(record, allow_nan=False))
            print(f"{side} {seq}x{batch} {kind} {point['tokens_per_second']:.1f} tok/s", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))

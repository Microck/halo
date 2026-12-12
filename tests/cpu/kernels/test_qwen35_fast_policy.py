"""CPU tests for Qwen3.5 Hopper fast-path eligibility, VRAM budgeting, and idempotent installation."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from halo.models.families import qwen3_5_fast


class _DummyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm_head = nn.Linear(16, 32, bias=False)


def test_memory_policy_scales_with_vram_and_token_count(monkeypatch):
    # Simulate a 139.8 GiB H200 device.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: types.SimpleNamespace(total_memory=int(139.81 * 2**30)),
    )
    dev = torch.device("cuda:0")

    # Small/medium sequence: all 18 GDN cached, 0 MLP recomputed, 0 GDN checkpointed.
    assert qwen3_5_fast._decide_memory_policy(dev, 32768, 24, 18) == (18, 0, 0)
    # 65k tokens: all 24 MLPs kept, all 18 GDN cached.
    n_cache, n_recomp, n_ckpt = qwen3_5_fast._decide_memory_policy(dev, 65536, 24, 18)
    assert n_recomp == 0 and n_ckpt == 0 and n_cache == 18
    # 94k tokens: fits with zero GDN checkpointing and only minimal MLP recompute.
    n_cache, n_recomp, n_ckpt = qwen3_5_fast._decide_memory_policy(dev, 94208, 24, 18)
    assert n_ckpt == 0 and 0 <= n_recomp <= 4 and n_cache == 0
    # Extreme 256k tokens: enables selective GDN checkpointing.
    n_cache, n_recomp, n_ckpt = qwen3_5_fast._decide_memory_policy(dev, 262144, 24, 18)
    assert n_cache == 0 and n_recomp == 24 and n_ckpt > 0


def test_fast_path_eligibility_rejects_cpu_eval_vision_and_padding(monkeypatch):
    model = _DummyLM()
    model.train()
    ids = torch.ones((2, 8), dtype=torch.long)
    labels = torch.ones((2, 8), dtype=torch.long)

    # CPU tensor is rejected by SM90+ check.
    assert not qwen3_5_fast._is_fast_path_eligible(model, ids, None, None, None, None, labels, None, None, 0, {})

    # Pretend SM90+ to test all other gates on CPU tensors.
    monkeypatch.setattr(qwen3_5_fast, "_is_hopper_or_newer_cuda", lambda _dev: True)
    assert qwen3_5_fast._is_fast_path_eligible(model, ids, None, None, None, None, labels, None, None, 0, {})

    # All-1 attention mask and sequential position_ids pass; padded mask or packed resets reject.
    all_ones = torch.ones_like(ids)
    seq_pos = torch.arange(8).unsqueeze(0).expand_as(ids)
    assert qwen3_5_fast._is_fast_path_eligible(model, ids, all_ones, seq_pos, None, None, labels, None, None, 0, {})

    padded = all_ones.clone()
    padded[0, -1] = 0
    assert not qwen3_5_fast._is_fast_path_eligible(model, ids, padded, None, None, None, labels, None, None, 0, {})

    packed_pos = seq_pos.clone()
    packed_pos[0, 4:] = torch.arange(4)
    assert not qwen3_5_fast._is_fast_path_eligible(model, ids, None, packed_pos, None, None, labels, None, None, 0, {})

    # Eval mode, cache, vision inputs, and env disable all fall back.
    assert not qwen3_5_fast._is_fast_path_eligible(model, ids, None, None, object(), None, labels, None, None, 0, {})
    assert not qwen3_5_fast._is_fast_path_eligible(
        model, ids, None, None, None, None, labels, torch.zeros(1), None, 0, {}
    )
    model.eval()
    assert not qwen3_5_fast._is_fast_path_eligible(model, ids, None, None, None, None, labels, None, None, 0, {})
    model.train()
    monkeypatch.setenv("HALO_QWEN35_FAST_PATH", "0")
    assert not qwen3_5_fast._is_fast_path_eligible(model, ids, None, None, None, None, labels, None, None, 0, {})


def test_extract_frozen_linear_handles_frozen_and_trainable():
    frozen = nn.Linear(8, 16, bias=False)
    frozen.weight.requires_grad_(False)
    extracted = qwen3_5_fast._extract_frozen_linear_or_lora(frozen)
    assert extracted is not None and extracted[0] is frozen.weight and extracted[1] is None

    trainable = nn.Linear(8, 16, bias=False)
    assert qwen3_5_fast._extract_frozen_linear_or_lora(trainable) is None

    biased = nn.Linear(8, 16, bias=True)
    biased.weight.requires_grad_(False)
    assert qwen3_5_fast._extract_frozen_linear_or_lora(biased) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Fast Hopper training path for Qwen3.5 hybrid Gated DeltaNet + Full Attention models.

Installed automatically via :func:`install_qwen35_fast_path` (invoked from ``apply_fla_launch_options``) and gated by
``HALO_QWEN35_FAST_PATH`` (default on for CUDA SM90+). Falls back seamlessly to the stock transformers forward for
CPU, inference/caching, multimodal vision inputs, non-trivial padding masks, or unsupported parameter layouts.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp_utils

from halo.env import env_flag
from halo.kernels.cuda_graph_step import CudaGraphStepRunner
from halo.kernels.fused_glu import GluCombine, _glu_backward, _glu_forward
from halo.kernels.fused_linear_ce import fused_linear_cross_entropy_chunked
from halo.kernels.qwen35_ops import (
    fast_chunk_gated_delta_rule,
    frozen_base_lora_linear,
    fused_add_rms_norm_gemma,
    fused_conv1d_silu_qkv,
    fused_qk_norm_partial_rope,
    fused_rms_norm_gemma,
    fused_rms_norm_silu_gate,
    fused_sigmoid_mul,
    packed_frozen_linear,
    packed_frozen_with_lora_split,
)

logger = logging.getLogger(__name__)
_SILU_GLU = GluCombine.silu()

_PATCHED_FLAG = "_halo_qwen35_fast_installed"
_PLAN_ATTR = "_halo_qwen35_fast_plan"
_ROPE_CACHE_ATTR = "_halo_qwen35_rope_cache"
_GRAPH_RUNNER_ATTR = "_halo_qwen35_graph_runner"

# Optional FA3 (Hopper WGMMA) direct kernel; falls back to FA2 when unavailable.
try:
    import flash_attn_interface as _fa3_mod

    _FA3_FUNC = getattr(_fa3_mod, "flash_attn_func", None)
except Exception:
    _FA3_FUNC = None

try:
    from flash_attn import flash_attn_func as _FA2_FUNC
except Exception:
    _FA2_FUNC = None


def _is_hopper_or_newer_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


def _extract_frozen_linear_or_lora(
    module: nn.Module,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, float] | None] | None:
    """Return ``(base_weight, (lora_A, lora_B, scaling) | None)`` when ``module`` is a frozen bias-free Linear or
    vanilla single-adapter dropout-free PEFT LoRA Linear; otherwise ``None``."""
    if isinstance(module, nn.Linear):
        if module.bias is not None or module.weight.requires_grad:
            return None
        return module.weight, None

    base = getattr(module, "base_layer", None)
    if not isinstance(base, nn.Linear) or base.bias is not None or base.weight.requires_grad:
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    active = getattr(module, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in getattr(module, "lora_A", {}) or adapter not in getattr(module, "lora_B", {}):
        return None
    if adapter in getattr(module, "lora_variant", {}):
        return None
    dropout = module.lora_dropout[adapter]
    if not isinstance(dropout, nn.Identity) and getattr(dropout, "p", 0.0) != 0.0:
        return None
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if getattr(lora_a, "bias", None) is not None or getattr(lora_b, "bias", None) is not None:
        return None
    scaling = float(module.scaling[adapter])
    return base.weight, (lora_a.weight, lora_b.weight, scaling)


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", 1e-6)
    return float(eps)


@dataclass
class _GDNLayerPlan:
    w_in_packed: torch.Tensor  # [key*2 + val + val + hv + hv, hidden]
    split_sizes: tuple[int, int, int, int]
    lora_seg_indices: tuple[int, ...]
    lora_scales: tuple[float, ...]
    lora_ab: tuple[torch.Tensor, ...]
    conv_weight: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    norm_w: torch.Tensor
    norm_eps: float
    out_w: torch.Tensor
    out_lora: tuple[torch.Tensor, torch.Tensor, float] | None
    key_dim: int
    value_dim: int
    head_k_dim: int
    head_v_dim: int
    num_v_heads: int
    scale: float


@dataclass
class _AttnLayerPlan:
    w_qkv_packed: torch.Tensor  # [hq*2*d + hkv*d + hkv*d, hidden]
    split_sizes: tuple[int, int, int]
    lora_seg_indices: tuple[int, ...]
    lora_scales: tuple[float, ...]
    lora_ab: tuple[torch.Tensor, ...]
    q_dim: int
    kv_dim: int
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    qk_eps: float
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    out_w: torch.Tensor
    out_lora: tuple[torch.Tensor, torch.Tensor, float] | None


@dataclass
class _MLPPlan:
    w_gu_packed: torch.Tensor  # [2 * intermediate, hidden]
    w_down: torch.Tensor  # [hidden, intermediate]


@dataclass
class _DecoderLayerPlan:
    block_type: str
    in_norm_w: torch.Tensor
    in_norm_eps: float
    post_norm_w: torch.Tensor
    post_norm_eps: float
    mixer: _GDNLayerPlan | _AttnLayerPlan
    mlp: _MLPPlan


@dataclass
class _ModelPlan:
    fingerprint: tuple[int, ...]
    layers: list[_DecoderLayerPlan]
    final_norm_w: torch.Tensor
    final_norm_eps: float


def _build_model_plan(text_model: nn.Module) -> _ModelPlan | None:
    """Inspect ``text_model`` and pack frozen sibling weights once. Returns ``None`` if any layer is ineligible."""
    layers_plans: list[_DecoderLayerPlan] = []
    fp: list[int] = []
    for layer in text_model.layers:
        in_norm = layer.input_layernorm
        post_norm = layer.post_attention_layernorm
        if getattr(in_norm, "weight", None) is None or getattr(post_norm, "weight", None) is None:
            return None

        # MLP: require frozen bias-free gate_proj, up_proj, down_proj.
        mlp = layer.mlp
        gate_ex = _extract_frozen_linear_or_lora(mlp.gate_proj)
        up_ex = _extract_frozen_linear_or_lora(mlp.up_proj)
        down_ex = _extract_frozen_linear_or_lora(mlp.down_proj)
        if gate_ex is None or up_ex is None or down_ex is None:
            return None
        if gate_ex[1] is not None or up_ex[1] is not None or down_ex[1] is not None:
            return None
        w_gu = torch.cat([gate_ex[0].detach(), up_ex[0].detach()], dim=0).contiguous()
        mlp_plan = _MLPPlan(w_gu_packed=w_gu, w_down=down_ex[0].detach().contiguous())
        fp.extend([gate_ex[0].data_ptr(), up_ex[0].data_ptr(), down_ex[0].data_ptr()])

        if layer.block_type == "linear_attention":
            gdn = layer.linear_attn
            if gdn.conv_kernel_size != 4 or gdn.activation != "silu" or gdn.conv1d.bias is not None:
                return None
            if gdn.key_dim % 128 != 0 or gdn.value_dim % 128 != 0:
                return None
            qkv_ex = _extract_frozen_linear_or_lora(gdn.in_proj_qkv)
            z_ex = _extract_frozen_linear_or_lora(gdn.in_proj_z)
            b_ex = _extract_frozen_linear_or_lora(gdn.in_proj_b)
            a_ex = _extract_frozen_linear_or_lora(gdn.in_proj_a)
            out_ex = _extract_frozen_linear_or_lora(gdn.out_proj)
            if any(x is None for x in (qkv_ex, z_ex, b_ex, a_ex, out_ex)):
                return None
            if b_ex[1] is not None or a_ex[1] is not None:
                return None
            if getattr(gdn.norm, "activation", "silu") != "silu":
                return None
            if gdn.head_v_dim & (gdn.head_v_dim - 1) != 0:
                return None
            w_in = torch.cat(
                [qkv_ex[0].detach(), z_ex[0].detach(), b_ex[0].detach(), a_ex[0].detach()], dim=0
            ).contiguous()
            fp.extend([qkv_ex[0].data_ptr(), z_ex[0].data_ptr(), out_ex[0].data_ptr()])

            lora_segs = []
            scales = []
            ab = []
            for seg_idx, ex in ((0, qkv_ex), (1, z_ex)):
                if ex[1] is not None:
                    la, lb, sc = ex[1]
                    lora_segs.append(seg_idx)
                    scales.append(sc)
                    ab.extend([la, lb])
                    fp.extend([la.data_ptr(), lb.data_ptr()])

            mixer_plan: _GDNLayerPlan | _AttnLayerPlan = _GDNLayerPlan(
                w_in_packed=w_in,
                split_sizes=(gdn.conv_dim, gdn.value_dim, gdn.num_v_heads, gdn.num_v_heads),
                lora_seg_indices=tuple(lora_segs),
                lora_scales=tuple(scales),
                lora_ab=tuple(ab),
                conv_weight=gdn.conv1d.weight,
                a_log=gdn.A_log,
                dt_bias=gdn.dt_bias,
                norm_w=gdn.norm.weight,
                norm_eps=_norm_eps(gdn.norm),
                out_w=out_ex[0].detach().contiguous(),
                out_lora=out_ex[1],
                key_dim=gdn.key_dim,
                value_dim=gdn.value_dim,
                head_k_dim=gdn.head_k_dim,
                head_v_dim=gdn.head_v_dim,
                num_v_heads=gdn.num_v_heads,
                scale=gdn.head_k_dim**-0.5,
            )
        else:
            attn = layer.self_attn
            if attn.attention_dropout != 0.0 or not attn.is_causal:
                return None
            if attn.q_norm.weight.requires_grad or attn.k_norm.weight.requires_grad:
                return None
            q_ex = _extract_frozen_linear_or_lora(attn.q_proj)
            k_ex = _extract_frozen_linear_or_lora(attn.k_proj)
            v_ex = _extract_frozen_linear_or_lora(attn.v_proj)
            o_ex = _extract_frozen_linear_or_lora(attn.o_proj)
            if any(x is None for x in (q_ex, k_ex, v_ex, o_ex)):
                return None
            w_qkv = torch.cat([q_ex[0].detach(), k_ex[0].detach(), v_ex[0].detach()], dim=0).contiguous()
            fp.extend([q_ex[0].data_ptr(), k_ex[0].data_ptr(), v_ex[0].data_ptr(), o_ex[0].data_ptr()])

            q_dim = q_ex[0].shape[0]
            kv_dim = k_ex[0].shape[0]
            if v_ex[0].shape[0] != kv_dim:
                return None
            num_q = q_dim // (2 * attn.head_dim)
            num_kv = kv_dim // attn.head_dim

            lora_segs = []
            scales = []
            ab = []
            for seg_idx, ex in ((0, q_ex), (1, k_ex), (2, v_ex)):
                if ex[1] is not None:
                    la, lb, sc = ex[1]
                    lora_segs.append(seg_idx)
                    scales.append(sc)
                    ab.extend([la, lb])
                    fp.extend([la.data_ptr(), lb.data_ptr()])

            mixer_plan = _AttnLayerPlan(
                w_qkv_packed=w_qkv,
                split_sizes=(q_dim, kv_dim, kv_dim),
                lora_seg_indices=tuple(lora_segs),
                lora_scales=tuple(scales),
                lora_ab=tuple(ab),
                q_dim=q_dim,
                kv_dim=kv_dim,
                q_norm_w=attn.q_norm.weight,
                k_norm_w=attn.k_norm.weight,
                qk_eps=_norm_eps(attn.q_norm),
                num_q_heads=num_q,
                num_kv_heads=num_kv,
                head_dim=attn.head_dim,
                scaling=attn.scaling,
                out_w=o_ex[0].detach().contiguous(),
                out_lora=o_ex[1],
            )

        layers_plans.append(
            _DecoderLayerPlan(
                block_type=layer.block_type,
                in_norm_w=in_norm.weight,
                in_norm_eps=_norm_eps(in_norm),
                post_norm_w=post_norm.weight,
                post_norm_eps=_norm_eps(post_norm),
                mixer=mixer_plan,
                mlp=mlp_plan,
            )
        )

    return _ModelPlan(
        fingerprint=tuple(fp),
        layers=layers_plans,
        final_norm_w=text_model.norm.weight,
        final_norm_eps=_norm_eps(text_model.norm),
    )


def _get_or_build_plan(text_model: nn.Module) -> _ModelPlan | None:
    plan: _ModelPlan | None = getattr(text_model, _PLAN_ATTR, None)
    if plan is not None:
        return plan
    plan = _build_model_plan(text_model)
    if plan is not None:
        setattr(text_model, _PLAN_ATTR, plan)
    return plan


def _get_cached_rope(text_model: nn.Module, batch: int, seq_len: int, device: torch.device, dtype: torch.dtype):
    """Cache contiguous ``[B, S, rotary_dim]`` cos/sin tensors for standard text position_ids ``0..S-1``."""
    cache = getattr(text_model, _ROPE_CACHE_ATTR, None)
    key = (batch, seq_len, device, dtype)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    pos = torch.arange(seq_len, device=device).view(1, 1, -1).expand(3, batch, -1)
    dummy = torch.empty((1,), device=device, dtype=dtype)
    cos, sin = text_model.rotary_emb(dummy, pos)
    cos = cos.contiguous()
    sin = sin.contiguous()
    setattr(text_model, _ROPE_CACHE_ATTR, (key, cos, sin))
    return cos, sin


def _run_gdn_mixer(normed: torch.Tensor, plan: _GDNLayerPlan, cache_gdn_states: bool) -> torch.Tensor:
    mixed_qkv, z, b_raw, a_raw = packed_frozen_with_lora_split(
        normed, plan.w_in_packed, plan.split_sizes, plan.lora_seg_indices, plan.lora_scales, plan.lora_ab
    )
    q, k, v = fused_conv1d_silu_qkv(
        mixed_qkv, plan.conv_weight, plan.key_dim, plan.value_dim, plan.head_k_dim, plan.head_v_dim
    )
    core = fast_chunk_gated_delta_rule(
        q, k, v, a_raw, b_raw, plan.a_log, plan.dt_bias, plan.scale, cache_states=cache_gdn_states
    )
    normed_core = fused_rms_norm_silu_gate(core, z, plan.norm_w, plan.norm_eps)

    if plan.out_lora is not None:
        la, lb, sc = plan.out_lora
        return frozen_base_lora_linear(normed_core, plan.out_w, la, lb, sc)
    return packed_frozen_linear(normed_core, plan.out_w)


def _run_attn_mixer(normed: torch.Tensor, plan: _AttnLayerPlan, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    B, S, _ = normed.shape
    q_and_gate, k_raw, v_raw = packed_frozen_with_lora_split(
        normed, plan.w_qkv_packed, plan.split_sizes, plan.lora_seg_indices, plan.lora_scales, plan.lora_ab
    )
    v_fa3 = v_raw.reshape(B, S, plan.num_kv_heads, plan.head_dim).contiguous()

    q_fa3, k_fa3, gate = fused_qk_norm_partial_rope(
        q_and_gate,
        k_raw,
        plan.q_norm_w,
        plan.k_norm_w,
        cos,
        sin,
        plan.qk_eps,
        plan.num_q_heads,
        plan.num_kv_heads,
        plan.head_dim,
    )

    if _FA3_FUNC is not None:
        attn_out = _FA3_FUNC(q_fa3, k_fa3, v_fa3, softmax_scale=plan.scaling, causal=True)
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
    elif _FA2_FUNC is not None:
        attn_out = _FA2_FUNC(q_fa3, k_fa3, v_fa3, softmax_scale=plan.scaling, causal=True)
    else:
        raise RuntimeError("Neither FlashAttention-3 nor FlashAttention-2 is available for Qwen3.5 fast path")

    gated = fused_sigmoid_mul(attn_out.reshape(B, S, -1), gate)
    if plan.out_lora is not None:
        la, lb, sc = plan.out_lora
        return frozen_base_lora_linear(gated, plan.out_w, la, lb, sc)
    return packed_frozen_linear(gated, plan.out_w)


class _RecomputePackedSwiGLUMLP(torch.autograd.Function):
    """Frozen packed SwiGLU MLP that saves only its ``[B*S, H]`` input and recomputes ``gate_up`` in backward.

    Saves ~14 MiB per 1k tokens per layer (~30 GiB across 24 layers at 94k tokens) for ~1.5 ms/layer of GEMM,
    allowing all 18 GDN and 6 Full-Attention layers to run with zero gradient checkpointing at max batch.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        gu = torch.mm(x_2d, w_gu.t())
        width = gu.shape[-1] // 2
        act = _glu_forward(gu[:, :width], gu[:, width:], _SILU_GLU)
        out = torch.mm(act, w_down.t())
        ctx.save_for_backward(x_2d, w_gu, w_down)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w_gu, w_down = ctx.saved_tensors
        dy_2d = dy.reshape(-1, x_2d.shape[-1])
        d_act = torch.mm(dy_2d, w_down)
        gu = torch.mm(x_2d, w_gu.t())
        width = gu.shape[-1] // 2
        d_gu = torch.empty_like(gu)
        _glu_backward(gu[:, :width], gu[:, width:], d_act, d_gu[:, :width], d_gu[:, width:], _SILU_GLU)
        dx = torch.mm(d_gu, w_gu)
        return dx.view(ctx.orig_shape), None, None


def _run_mlp(normed: torch.Tensor, plan: _MLPPlan, recompute_mlp: bool) -> torch.Tensor:
    if recompute_mlp:
        return _RecomputePackedSwiGLUMLP.apply(normed, plan.w_gu_packed, plan.w_down)
    gu = packed_frozen_linear(normed, plan.w_gu_packed)
    act = _SILU_GLU.packed(gu)
    return packed_frozen_linear(act, plan.w_down)


def _run_layer_block(
    residual: torch.Tensor,
    normed: torch.Tensor,
    layer_plan: _DecoderLayerPlan,
    next_norm_w: torch.Tensor,
    next_norm_eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache_gdn_states: bool,
    recompute_mlp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if layer_plan.block_type == "linear_attention":
        mixer_out = _run_gdn_mixer(normed, layer_plan.mixer, cache_gdn_states)
    else:
        mixer_out = _run_attn_mixer(normed, layer_plan.mixer, cos, sin)
    residual, mlp_in = fused_add_rms_norm_gemma(residual, mixer_out, layer_plan.post_norm_w, layer_plan.post_norm_eps)
    mlp_out = _run_mlp(mlp_in, layer_plan.mlp, recompute_mlp)
    return fused_add_rms_norm_gemma(residual, mlp_out, next_norm_w, next_norm_eps)


def _decide_memory_policy(
    device: torch.device, total_tokens: int, num_layers: int, num_gdn_layers: int
) -> tuple[int, int, int]:
    """Return ``(n_cache_gdn, n_recompute_mlp, n_ckpt_gdn)`` using ROI-ordered H200 VRAM budgeting.

    Measured H200 activation slopes (after zero-copy strided gating and multi-output packed LoRA):
      - Static overhead (weights, LoRA, optimizer, CE buffer): ~3.5 GiB
      - Base (all MLPs recomputed, 0 GDN cached): ~1.04 GiB / 1k tokens
      - Keeping 1 MLP non-recomputed: ~0.0112 GiB / 1k tokens (highest ms/GiB ROI)
      - Caching 1 GDN layer's (h, w, v_new): ~0.0155 GiB / 1k tokens
    """
    total_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    budget_gib = max(0.0, total_gib - 14.0)
    k_tok = total_tokens / 1000.0
    base_gib = 3.5 + 1.04 * k_tok

    if base_gib <= budget_gib:
        headroom = budget_gib - base_gib
        mlp_cost = max(1e-6, 0.0112 * k_tok)
        n_keep_mlp = min(num_layers, int(headroom / mlp_cost))
        n_recompute_mlp = num_layers - n_keep_mlp
        headroom = max(0.0, headroom - n_keep_mlp * mlp_cost)

        gdn_cost = max(1e-6, 0.0155 * k_tok)
        n_cache_gdn = min(num_gdn_layers, int(headroom / gdn_cost))
        return n_cache_gdn, n_recompute_mlp, 0

    excess_gib = base_gib - budget_gib
    per_layer_gib = max(1e-6, k_tok * 0.045)
    n_ckpt = min(num_gdn_layers, int(excess_gib / per_layer_gib) + 2)
    return 0, num_layers, n_ckpt


def run_qwen35_fast_forward(
    model: nn.Module,
    text_model: nn.Module,
    plan: _ModelPlan,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    denom_override: torch.Tensor | int | float | None,
    *,
    compact_valid: bool,
    n_cache_gdn: int,
    n_recompute_mlp: int,
    n_ckpt_gdn: int,
) -> torch.Tensor:
    """Run the fused Qwen3.5 text backbone + sync-free chunked linear cross-entropy, returning scalar ``loss``."""
    B, S = input_ids.shape
    with torch.no_grad():
        embed_out = text_model.embed_tokens(input_ids)
    # Cast to bf16 matching model weights and ensure gradient flow starts cleanly at the first trainable layer.
    hidden = embed_out.to(torch.bfloat16) if embed_out.dtype != torch.bfloat16 else embed_out
    cos, sin = _get_cached_rope(text_model, B, S, hidden.device, hidden.dtype)

    n_layers = len(plan.layers)
    residual = hidden
    normed = fused_rms_norm_gemma(residual, plan.layers[0].in_norm_w, plan.layers[0].in_norm_eps)

    gdn_ckpt_left = n_ckpt_gdn
    gdn_cache_left = n_cache_gdn
    mlp_recompute_left = n_recompute_mlp
    for i, layer_plan in enumerate(plan.layers):
        if i + 1 < n_layers:
            next_w = plan.layers[i + 1].in_norm_w
            next_eps = plan.layers[i + 1].in_norm_eps
        else:
            next_w = plan.final_norm_w
            next_eps = plan.final_norm_eps

        if gdn_ckpt_left > 0 and layer_plan.block_type == "linear_attention":
            gdn_ckpt_left -= 1
            if mlp_recompute_left > 0:
                mlp_recompute_left -= 1
            residual, normed = cp_utils.checkpoint(
                _run_layer_block,
                residual,
                normed,
                layer_plan,
                next_w,
                next_eps,
                cos,
                sin,
                False,
                True,
                use_reentrant=False,
            )
        else:
            cache_this_gdn = False
            if layer_plan.block_type == "linear_attention" and gdn_cache_left > 0:
                cache_this_gdn = True
                gdn_cache_left -= 1
            recompute_this_mlp = False
            if mlp_recompute_left > 0:
                recompute_this_mlp = True
                mlp_recompute_left -= 1
            residual, normed = _run_layer_block(
                residual, normed, layer_plan, next_w, next_eps, cos, sin, cache_this_gdn, recompute_this_mlp
            )

    return fused_linear_cross_entropy_chunked(
        normed,
        model.lm_head.weight,
        labels,
        num_items_in_batch=denom_override,
        compact_valid=compact_valid,
    )


def _is_fast_path_eligible(
    model: nn.Module,
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cache: Any,
    inputs_embeds: torch.Tensor | None,
    labels: torch.Tensor | None,
    pixel_values: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict[str, Any],
) -> bool:
    if not env_flag("HALO_QWEN35_FAST_PATH", True):
        return False
    if not (model.training and torch.is_grad_enabled()):
        return False
    if input_ids is None or labels is None or inputs_embeds is not None:
        return False
    if not _is_hopper_or_newer_cuda(input_ids.device):
        return False
    if cache is not None or pixel_values is not None or pixel_values_videos is not None:
        return False
    if position_ids is not None:
        if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2:
            return False
        if position_ids.shape != input_ids.shape:
            return False
        expected = torch.arange(input_ids.shape[1], device=position_ids.device, dtype=position_ids.dtype)
        if not bool((position_ids == expected).all()):
            return False
    if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
        return False
    if kwargs.get("output_hidden_states") or kwargs.get("output_attentions"):
        return False
    if kwargs.get("skip_logits") is False:
        return False
    if getattr(model.lm_head, "bias", None) is not None:
        return False
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        return False
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
            return False
        if attention_mask.shape != input_ids.shape:
            return False
        if not bool((attention_mask == 1).all()):
            return False
    return True


def install_qwen35_fast_path() -> None:
    """Idempotently install the fast Hopper Qwen3.5 training forward on ``Qwen3_5ForConditionalGeneration``."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5  # noqa: PLC0415
    except Exception:
        return

    cls = getattr(modeling_qwen3_5, "Qwen3_5ForConditionalGeneration", None)
    if cls is None or getattr(cls, _PATCHED_FLAG, False):
        return

    orig_forward = cls.forward
    output_cls = (
        modeling_qwen3_5.Qwen3_5CausalLMOutputWithPast
        if hasattr(modeling_qwen3_5, "Qwen3_5CausalLMOutputWithPast")
        else None
    )
    if output_cls is None:
        from transformers.modeling_outputs import MultimodalCausalLMOutputWithPast  # noqa: PLC0415

        output_cls = MultimodalCausalLMOutputWithPast

    @functools.wraps(orig_forward)
    def fast_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not _is_fast_path_eligible(
            self,
            input_ids,
            attention_mask,
            position_ids,
            cache,
            inputs_embeds,
            labels,
            pixel_values,
            pixel_values_videos,
            logits_to_keep,
            kwargs,
        ):
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        text_model = self.model.language_model
        plan = _get_or_build_plan(text_model)
        if plan is None:
            return orig_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        total_tokens = int(input_ids.numel())
        num_gdn = sum(1 for lp in plan.layers if lp.block_type == "linear_attention")
        n_cache_gdn, n_recompute_mlp, n_ckpt_gdn = _decide_memory_policy(
            input_ids.device, total_tokens, len(plan.layers), num_gdn
        )
        num_items = kwargs.get("num_items_in_batch")
        denom_tensor: torch.Tensor | None = None
        if num_items is not None:
            denom_tensor = (
                num_items.detach().to(device=input_ids.device, dtype=torch.float32).reshape(())
                if isinstance(num_items, torch.Tensor)
                else torch.tensor(float(num_items), device=input_ids.device, dtype=torch.float32)
            )

        # Use full-step CUDA Graph capture for <=32k tokens (crushes launch floor); compact valid (-100) rows on >32k.
        use_cuda_graph = env_flag("HALO_QWEN35_CUDA_GRAPH", True) and total_tokens <= 32768 and n_ckpt_gdn == 0
        compact_valid = not use_cuda_graph and total_tokens > 32768

        def _body(ids_in: torch.Tensor, labels_in: torch.Tensor, denom_in: torch.Tensor | None) -> torch.Tensor:
            return run_qwen35_fast_forward(
                self,
                text_model,
                plan,
                ids_in,
                labels_in,
                denom_in,
                compact_valid=compact_valid,
                n_cache_gdn=n_cache_gdn,
                n_recompute_mlp=n_recompute_mlp,
                n_ckpt_gdn=n_ckpt_gdn,
            )

        if use_cuda_graph:
            runner: CudaGraphStepRunner | None = getattr(self, _GRAPH_RUNNER_ATTR, None)
            if runner is None:
                runner = CudaGraphStepRunner()
                setattr(self, _GRAPH_RUNNER_ATTR, runner)
            # Pre-warm RoPE cache before entering CUDA graph capture so capture sees zero new buffer allocations.
            _get_cached_rope(text_model, input_ids.shape[0], input_ids.shape[1], input_ids.device, torch.bfloat16)
            trainable = tuple(p for p in self.parameters() if p.requires_grad)
            loss = runner.run(_body, trainable, input_ids, labels, denom_tensor)
        else:
            loss = _body(input_ids, labels, denom_tensor)

        return output_cls(loss=loss, logits=None)

    cls.forward = fast_forward
    setattr(cls, _PATCHED_FLAG, True)

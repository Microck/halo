"""Toolkit optimizations for Mistral 4 (Mistral-Small-4-119B) under ``Mistral3ForConditionalGeneration``.

1. Fused MLA Q/KV preparation (``_FusedMLAQPrep``, ``_FusedMLAKVPrep``) + cached Llama-4 query scale + direct
   FlashAttention-3 dispatch in ``[B, S, H, 128]`` layout, eliminating transposes and ~12 strided interleaved-RoPE /
   concat / expand kernels per layer while falling back cleanly to stock ``Mistral4Attention.forward`` for packed
   multi-document rows, padded masks, KV cache, CPU, or non-FA3 backends.
2. Valid-token-filtered chunked fused LM-head cross-entropy on ``Mistral3ForConditionalGeneration.forward`` when
   wrapping a ``mistral4`` text tower during training with labels, eliminating the ``[B, S, 131072]`` logits plane
   and skipping ignored ``-100`` tokens before ``lm_head`` with exact loss and gradient parity.
"""

from __future__ import annotations

import functools
import importlib
import logging

import torch
import torch.nn as nn
import transformers.models.mistral3.modeling_mistral3 as mistral3_modeling
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
import triton
import triton.language as tl
from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FUSED_MLA_ENABLED = env_flag("HALO_MISTRAL4_FUSED_MLA", True)
_FUSED_HEAD_ENABLED = env_flag("HALO_MISTRAL4_FUSED_HEAD", True)
# Large enough that lm_head reads its 1.07 GiB weight matrix only ceil(valid_tokens / 2048) times
# while bounding transient logits to ~0.5 GiB even at seq=32768.
_HEAD_CHUNK_ROWS = 2048


# ---------------------------------------------------------------------------
# Fused MLA Q/KV prep Triton kernels (NOPE=64, ROPE=64, V=128, interleaved)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T"])
def _mla_q_rope_scale_fwd_kernel(
    q_ptr,
    cos_ptr,
    sin_ptr,
    scale_ptr,
    out_ptr,
    stride_qt,
    stride_qh,
    stride_ot,
    stride_oh,
    stride_cs,
    T,
    H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if t >= T:
        return
    q_scale = tl.load(scale_ptr + t).to(tl.float32)
    d64 = tl.arange(0, 64)
    q_nope = tl.load(q_ptr + t * stride_qt + h * stride_qh + d64).to(tl.float32)
    tl.store(out_ptr + t * stride_ot + h * stride_oh + d64, (q_nope * q_scale).to(tl.bfloat16))
    d32 = tl.arange(0, 32)
    c = tl.load(cos_ptr + t * stride_cs + d32).to(tl.float32)
    s = tl.load(sin_ptr + t * stride_cs + d32).to(tl.float32)
    base_r = q_ptr + t * stride_qt + h * stride_qh + 64
    q1 = tl.load(base_r + 2 * d32).to(tl.float32)
    q2 = tl.load(base_r + 2 * d32 + 1).to(tl.float32)
    r_first = (q1 * c - q2 * s) * q_scale
    r_second = (q2 * c + q1 * s) * q_scale
    out_r = out_ptr + t * stride_ot + h * stride_oh + 64
    tl.store(out_r + d32, r_first.to(tl.bfloat16))
    tl.store(out_r + 32 + d32, r_second.to(tl.bfloat16))


@triton.jit(do_not_specialize=["T"])
def _mla_q_rope_scale_bwd_kernel(
    dout_ptr,
    cos_ptr,
    sin_ptr,
    scale_ptr,
    dq_ptr,
    stride_dot,
    stride_doh,
    stride_dqt,
    stride_dqh,
    stride_cs,
    T,
    H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if t >= T:
        return
    q_scale = tl.load(scale_ptr + t).to(tl.float32)
    d64 = tl.arange(0, 64)
    do_nope = tl.load(dout_ptr + t * stride_dot + h * stride_doh + d64).to(tl.float32)
    tl.store(dq_ptr + t * stride_dqt + h * stride_dqh + d64, (do_nope * q_scale).to(tl.bfloat16))
    d32 = tl.arange(0, 32)
    c = tl.load(cos_ptr + t * stride_cs + d32).to(tl.float32)
    s = tl.load(sin_ptr + t * stride_cs + d32).to(tl.float32)
    do_r = dout_ptr + t * stride_dot + h * stride_doh + 64
    dr1 = tl.load(do_r + d32).to(tl.float32) * q_scale
    dr2 = tl.load(do_r + 32 + d32).to(tl.float32) * q_scale
    dq1 = dr1 * c + dr2 * s
    dq2 = -dr1 * s + dr2 * c
    dq_r = dq_ptr + t * stride_dqt + h * stride_dqh + 64
    tl.store(dq_r + 2 * d32, dq1.to(tl.bfloat16))
    tl.store(dq_r + 2 * d32 + 1, dq2.to(tl.bfloat16))


class _FusedMLAQPrep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q_scale: torch.Tensor):
        batch, seq_len, heads, dim = q_states.shape
        total_t = batch * seq_len
        q_flat = q_states.contiguous().view(total_t, heads, dim)
        cos_flat = cos.contiguous().view(total_t, -1)
        sin_flat = sin.contiguous().view(total_t, -1)
        scale_flat = q_scale.contiguous().view(total_t)
        out = torch.empty_like(q_flat)
        _mla_q_rope_scale_fwd_kernel[(total_t, heads)](
            q_flat,
            cos_flat,
            sin_flat,
            scale_flat,
            out,
            q_flat.stride(0),
            q_flat.stride(1),
            out.stride(0),
            out.stride(1),
            cos_flat.stride(0),
            total_t,
            H=heads,
            num_warps=2,
        )
        ctx.save_for_backward(cos_flat, sin_flat, scale_flat)
        ctx.shape = (batch, seq_len, heads, dim)
        return out.view(batch, seq_len, heads, dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos_flat, sin_flat, scale_flat = ctx.saved_tensors
        batch, seq_len, heads, dim = ctx.shape
        total_t = batch * seq_len
        do_flat = grad_out.contiguous().view(total_t, heads, dim)
        dq = torch.empty_like(do_flat)
        _mla_q_rope_scale_bwd_kernel[(total_t, heads)](
            do_flat,
            cos_flat,
            sin_flat,
            scale_flat,
            dq,
            do_flat.stride(0),
            do_flat.stride(1),
            dq.stride(0),
            dq.stride(1),
            cos_flat.stride(0),
            total_t,
            H=heads,
            num_warps=2,
        )
        return dq.view(batch, seq_len, heads, dim), None, None, None


@triton.jit(do_not_specialize=["T"])
def _mla_kv_prep_fwd_kernel(
    kvb_ptr,
    krot_ptr,
    cos_ptr,
    sin_ptr,
    k_ptr,
    v_ptr,
    stride_kvbt,
    stride_kvbh,
    stride_krt,
    stride_cs,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    T,
    H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    d32 = tl.arange(0, 32)
    c = tl.load(cos_ptr + t * stride_cs + d32).to(tl.float32)
    s = tl.load(sin_ptr + t * stride_cs + d32).to(tl.float32)
    k1 = tl.load(krot_ptr + t * stride_krt + 2 * d32).to(tl.float32)
    k2 = tl.load(krot_ptr + t * stride_krt + 2 * d32 + 1).to(tl.float32)
    kr1 = (k1 * c - k2 * s).to(tl.bfloat16)
    kr2 = (k2 * c + k1 * s).to(tl.bfloat16)

    d64 = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    for h in range(H):
        kvb_base = kvb_ptr + t * stride_kvbt + h * stride_kvbh
        k_base = k_ptr + t * stride_kt + h * stride_kh
        v_base = v_ptr + t * stride_vt + h * stride_vh
        tl.store(k_base + d64, tl.load(kvb_base + d64))
        tl.store(k_base + 64 + d32, kr1)
        tl.store(k_base + 96 + d32, kr2)
        tl.store(v_base + d128, tl.load(kvb_base + 64 + d128))


@triton.jit(do_not_specialize=["T"])
def _mla_kv_prep_bwd_kernel(
    dk_ptr,
    dv_ptr,
    cos_ptr,
    sin_ptr,
    dkvb_ptr,
    dkrot_ptr,
    stride_dkt,
    stride_dkh,
    stride_dvt,
    stride_dvh,
    stride_cs,
    stride_dkvbt,
    stride_dkvbh,
    stride_dkrt,
    T,
    H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    acc_dr1 = tl.zeros((32,), dtype=tl.float32)
    acc_dr2 = tl.zeros((32,), dtype=tl.float32)
    for h in range(H):
        dk_base = dk_ptr + t * stride_dkt + h * stride_dkh
        dv_base = dv_ptr + t * stride_dvt + h * stride_dvh
        dkvb_base = dkvb_ptr + t * stride_dkvbt + h * stride_dkvbh
        tl.store(dkvb_base + d64, tl.load(dk_base + d64))
        tl.store(dkvb_base + 64 + d128, tl.load(dv_base + d128))
        acc_dr1 += tl.load(dk_base + 64 + d32).to(tl.float32)
        acc_dr2 += tl.load(dk_base + 96 + d32).to(tl.float32)
    c = tl.load(cos_ptr + t * stride_cs + d32).to(tl.float32)
    s = tl.load(sin_ptr + t * stride_cs + d32).to(tl.float32)
    dk1 = acc_dr1 * c + acc_dr2 * s
    dk2 = -acc_dr1 * s + acc_dr2 * c
    tl.store(dkrot_ptr + t * stride_dkrt + 2 * d32, dk1.to(tl.bfloat16))
    tl.store(dkrot_ptr + t * stride_dkrt + 2 * d32 + 1, dk2.to(tl.bfloat16))


class _FusedMLAKVPrep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv_b_out: torch.Tensor, k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        batch, seq_len, heads, _ = kv_b_out.shape
        total_t = batch * seq_len
        kvb_flat = kv_b_out.contiguous().view(total_t, heads, 192)
        krot_flat = k_rot.contiguous().view(total_t, 64)
        cos_flat = cos.contiguous().view(total_t, -1)
        sin_flat = sin.contiguous().view(total_t, -1)
        k_out = torch.empty((total_t, heads, 128), device=kv_b_out.device, dtype=kv_b_out.dtype)
        v_out = torch.empty((total_t, heads, 128), device=kv_b_out.device, dtype=kv_b_out.dtype)
        _mla_kv_prep_fwd_kernel[(total_t,)](
            kvb_flat,
            krot_flat,
            cos_flat,
            sin_flat,
            k_out,
            v_out,
            kvb_flat.stride(0),
            kvb_flat.stride(1),
            krot_flat.stride(0),
            cos_flat.stride(0),
            k_out.stride(0),
            k_out.stride(1),
            v_out.stride(0),
            v_out.stride(1),
            total_t,
            H=heads,
            num_warps=4,
        )
        ctx.save_for_backward(cos_flat, sin_flat)
        ctx.shape = (batch, seq_len, heads)
        return k_out.view(batch, seq_len, heads, 128), v_out.view(batch, seq_len, heads, 128)

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor, grad_v: torch.Tensor):
        cos_flat, sin_flat = ctx.saved_tensors
        batch, seq_len, heads = ctx.shape
        total_t = batch * seq_len
        dk_flat = grad_k.contiguous().view(total_t, heads, 128)
        dv_flat = grad_v.contiguous().view(total_t, heads, 128)
        dkvb = torch.empty((total_t, heads, 192), device=grad_k.device, dtype=grad_k.dtype)
        dkrot = torch.empty((total_t, 64), device=grad_k.device, dtype=grad_k.dtype)
        _mla_kv_prep_bwd_kernel[(total_t,)](
            dk_flat,
            dv_flat,
            cos_flat,
            sin_flat,
            dkvb,
            dkrot,
            dk_flat.stride(0),
            dk_flat.stride(1),
            dv_flat.stride(0),
            dv_flat.stride(1),
            cos_flat.stride(0),
            dkvb.stride(0),
            dkvb.stride(1),
            dkrot.stride(0),
            total_t,
            H=heads,
            num_warps=4,
        )
        return dkvb.view(batch, seq_len, heads, 192), dkrot.view(batch, seq_len, 64), None, None


# Derived once per step across all 36 layers: whether position_ids has zero packed-document resets and
# whether attention_mask has zero masked/padded entries.
def _is_contiguous_positions(position_ids: torch.Tensor) -> bool:
    if position_ids.ndim != 2 or position_ids.shape[1] <= 1:
        return True
    return bool((position_ids[:, 1:] == position_ids[:, :-1] + 1).all().item())


def _is_all_valid_mask(attention_mask: torch.Tensor) -> bool:
    if attention_mask.ndim != 2:
        return False
    return bool((attention_mask != 0).all().item())


_positions_contiguous_memo = TensorMemo(_is_contiguous_positions)
_mask_all_valid_memo = TensorMemo(_is_all_valid_mask)
_llama4_scale_memos: dict[tuple[float, float], TensorMemo] = {}


def _get_llama4_scale(position_ids: torch.Tensor, beta: float, orig_max: float) -> torch.Tensor:
    key = (beta, orig_max)
    memo = _llama4_scale_memos.get(key)
    if memo is None:
        memo = TensorMemo(
            lambda pos_ids, _b=beta, _m=orig_max: (1.0 + _b * torch.log(1.0 + torch.floor(pos_ids.float() / _m))).to(
                torch.bfloat16
            )
        )
        _llama4_scale_memos[key] = memo
    return memo(position_ids)


@functools.lru_cache(maxsize=1)
def _resolve_fa3_func():
    try:
        return importlib.import_module("flash_attn_interface").flash_attn_func
    except Exception:
        return None


def patch_mistral4_attention() -> None:
    """Install fused MLA Q/KV prep + direct FA3 dispatch on ``Mistral4Attention.forward``. Idempotent."""
    if not _FUSED_MLA_ENABLED:
        return
    attn_cls = mistral4_modeling.Mistral4Attention
    if getattr(attn_cls.forward, "_halo_mistral4_fused_mla", False):
        return
    original_forward = attn_cls.forward

    @functools.wraps(original_forward)
    def fused_mla_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache=None,
        **kwargs,
    ):
        fa3_func = _resolve_fa3_func()
        if (
            fa3_func is not None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and cache is None
            and kwargs.get("past_key_values") is None
            and not kwargs.get("output_attentions", False)
            and self.config._attn_implementation == "flash_attention_3"
            and self.q_lora_rank is not None
            and self.qk_nope_head_dim == 64
            and self.qk_rope_head_dim == 64
            and self.v_head_dim == 128
            and getattr(self.config, "rope_interleave", True)
            and (self.attention_dropout == 0.0 or not self.training)
            and position_ids is not None
            and (attention_mask is None or _mask_all_valid_memo(attention_mask))
            and _positions_contiguous_memo(position_ids)
        ):
            batch_size, seq_length = hidden_states.shape[:-1]
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))).view(
                batch_size, seq_length, self.num_heads, self.qk_head_dim
            )
            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            kv_b_out = self.kv_b_proj(self.kv_a_layernorm(kv_pass)).view(
                batch_size, seq_length, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            cos, sin = position_embeddings
            rope_params = self.config.rope_parameters or {}
            beta = float(rope_params.get("llama_4_scaling_beta", 0.0))
            orig_max = float(rope_params.get("original_max_position_embeddings", 8192))
            q_scale = _get_llama4_scale(position_ids, beta, orig_max)
            q = _FusedMLAQPrep.apply(q_states, cos, sin, q_scale)
            k, v = _FusedMLAKVPrep.apply(kv_b_out, k_rot, cos, sin)
            attn_output = fa3_func(q, k, v, softmax_scale=self.scaling, causal=True)
            if isinstance(attn_output, tuple):
                attn_output = attn_output[0]
            return self.o_proj(attn_output.reshape(batch_size, seq_length, -1)), None

        return original_forward(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    fused_mla_forward._halo_mistral4_fused_mla = True
    patch_layer_forward(attn_cls, fused_mla_forward)
    if is_global_main_process():
        logger.info("Mistral4: enabled fused MLA Q/KV prep + direct FlashAttention-3 path")


# ---------------------------------------------------------------------------
# Valid-token-filtered chunked fused LM-head Cross-Entropy for Mistral3+Mistral4
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _sum_liger_ce() -> LigerCrossEntropyLoss:
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="sum")


class _ValidChunkedFusedCE(torch.autograd.Function):
    """Chunked LM-head + Liger CE over supervised (``label != -100``) positions only.

    Filtering ignored prompt tokens before ``lm_head`` cuts GEMM FLOPs and transient logits memory proportionally
    with exact zero numerical drift, while ``chunk_size=2048`` keeps transient logits <= 0.5 GiB at V=131072
    without paying Liger FLCE's 32x weight re-read overhead.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        num_items_in_batch,
    ):
        batch, seq_len, hidden_dim = hidden_states.shape
        if shift_labels is not None:
            shift_hidden = hidden_states.reshape(-1, hidden_dim)
            target_flat = shift_labels.reshape(-1)
            dropped_last = False
        else:
            shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_dim)
            target_flat = labels[:, 1:].reshape(-1)
            dropped_last = True

        valid_mask = target_flat != LABEL_IGNORE_INDEX
        valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        n_valid = valid_idx.numel()

        needs_w_grad = ctx.needs_input_grad[1]
        grad_hidden_full = torch.zeros_like(hidden_states)
        grad_weight = torch.zeros_like(lm_head_weight) if needs_w_grad else None

        if n_valid == 0:
            zero_loss = hidden_states.new_zeros((), dtype=torch.float32)
            zero_acc = hidden_states.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward(grad_hidden_full, grad_weight)
            return zero_loss, zero_acc

        valid_hidden = shift_hidden.index_select(0, valid_idx)
        valid_targets = target_flat.index_select(0, valid_idx)

        ce_sum = _sum_liger_ce()
        total_loss = hidden_states.new_zeros((), dtype=torch.float32)
        correct = hidden_states.new_zeros((), dtype=torch.int64)
        grad_valid = torch.empty_like(valid_hidden)

        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(device=hidden_states.device, dtype=torch.float32)
                if torch.is_tensor(num_items_in_batch)
                else hidden_states.new_tensor(float(num_items_in_batch), dtype=torch.float32)
            )
        else:
            denom = hidden_states.new_tensor(float(n_valid), dtype=torch.float32)
        inv_denom = 1.0 / denom.clamp(min=1.0)
        inv_denom_cast = inv_denom.to(valid_hidden.dtype)

        weight_t = lm_head_weight.t()
        for start in range(0, n_valid, _HEAD_CHUNK_ROWS):
            end = min(start + _HEAD_CHUNK_ROWS, n_valid)
            h_chunk = valid_hidden[start:end]
            t_chunk = valid_targets[start:end]
            logits = torch.matmul(h_chunk, weight_t)
            # Compute argmax before LigerCrossEntropyLoss, which may mutate logits in place.
            correct = correct + (logits.argmax(dim=-1) == t_chunk).sum()
            with torch.enable_grad():
                logits_req = logits.detach().requires_grad_(True)
                chunk_loss = ce_sum(logits_req, t_chunk)
                (d_logits,) = torch.autograd.grad(chunk_loss, logits_req)
            total_loss = total_loss + chunk_loss.detach()
            d_logits = d_logits * inv_denom_cast
            grad_valid[start:end] = torch.matmul(d_logits, lm_head_weight)
            if needs_w_grad:
                grad_weight.addmm_(d_logits.t(), h_chunk)

        if dropped_last:
            grad_shift = grad_hidden_full[:, :-1, :].reshape(-1, hidden_dim)
        else:
            grad_shift = grad_hidden_full.reshape(-1, hidden_dim)
        grad_shift.index_copy_(0, valid_idx, grad_valid)

        loss = total_loss * inv_denom
        token_accuracy = correct.float() / float(n_valid)
        ctx.save_for_backward(grad_hidden_full, grad_weight)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_acc: torch.Tensor | None):
        grad_hidden_full, grad_weight = ctx.saved_tensors
        scale = grad_loss.to(grad_hidden_full.dtype)
        grad_h = grad_hidden_full * scale if ctx.needs_input_grad[0] else None
        grad_w = grad_weight * scale if (grad_weight is not None and ctx.needs_input_grad[1]) else None
        return grad_h, grad_w, None, None, None


def _can_use_fused_mistral3_head(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    skip_logits: bool | None,
    kwargs: dict,
) -> bool:
    text_cfg = model.config.get_text_config()
    if getattr(text_cfg, "model_type", None) != "mistral4":
        return False
    if not hidden_states.is_cuda or not model.training:
        return False
    if labels is None and shift_labels is None:
        return False
    if skip_logits is False:
        return False
    if kwargs.get("output_router_logits"):
        return False
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward or head.bias is not None:
        return False
    # Skip if TP-sharded (weight rows != full vocab_size).
    return head.weight.shape[0] == text_cfg.vocab_size


def patch_mistral3_fused_head() -> None:
    """Install valid-token chunked fused CE on ``Mistral3ForConditionalGeneration.forward`` for Mistral4 text towers."""
    if not _FUSED_HEAD_ENABLED:
        return
    cls = mistral3_modeling.Mistral3ForConditionalGeneration
    if getattr(cls.forward, "_halo_mistral4_fused_head", False):
        return
    original_forward = cls.forward

    @functools.wraps(original_forward)
    def fused_head_forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        image_sizes=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        text_cfg = self.config.get_text_config()
        shift_labels = kwargs.get("shift_labels")
        skip_logits = kwargs.get("skip_logits")
        if (
            getattr(text_cfg, "model_type", None) != "mistral4"
            or not self.training
            or (labels is None and shift_labels is None)
            or skip_logits is False
        ):
            return original_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                image_sizes=image_sizes,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        # Pop loss-only kwargs before calling backbone.
        forward_kwargs = dict(kwargs)
        num_items_in_batch = forward_kwargs.pop("num_items_in_batch", None)
        forward_kwargs.pop("shift_labels", None)
        forward_kwargs.pop("skip_logits", None)
        forward_kwargs.pop("return_token_accuracy", None)
        forward_kwargs.pop("use_token_scaling", None)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **forward_kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs[0], logits_to_keep)
        if _can_use_fused_mistral3_head(self, hidden_states, labels, shift_labels, skip_logits, kwargs):
            loss, token_accuracy = _ValidChunkedFusedCE.apply(
                hidden_states, self.lm_head.weight, labels, shift_labels, num_items_in_batch
            )
            return LigerMoeCausalLMOutputWithPast(
                loss=loss,
                aux_loss=None,
                token_accuracy=token_accuracy,
                logits=None,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                router_logits=getattr(outputs, "router_logits", None),
            )

        logits = self.lm_head(hidden_states)
        loss = self.loss_function(
            logits=logits,
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=text_cfg.vocab_size,
            num_items_in_batch=num_items_in_batch,
            **forward_kwargs,
        )
        return mistral3_modeling.Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
        )

    fused_head_forward._halo_mistral4_fused_head = True
    patch_layer_forward(cls, fused_head_forward)
    if is_global_main_process():
        logger.info("Mistral4: enabled valid-token chunked fused LM-head CE on Mistral3ForConditionalGeneration")


def apply_mistral4_patches() -> None:
    """Apply all Mistral 4 family optimizations. Idempotent."""
    patch_mistral4_attention()
    patch_mistral3_fused_head()

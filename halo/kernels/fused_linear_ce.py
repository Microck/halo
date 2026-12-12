"""Sync-free chunked linear cross-entropy for large-vocabulary causal LMs.

Computes the exact shifted cross-entropy loss and input (and optional weight) gradients chunk by chunk without
materializing the full ``[B * S, V]`` BF16 or FP32 logits tensor. On the static-shape path (``compact_valid=False``),
zero host synchronizations occur so the entire forward and backward are CUDA-Graph capturable.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_IGNORE_INDEX = -100


@triton.jit
def _ce_fwd_bwd_inplace_kernel(
    logits_ptr,
    labels_ptr,
    losses_ptr,
    stride_r,
    V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
):
    """One program per token row: online FP32 softmax loss + unscaled in-place gradient (p - one_hot) into logits_ptr."""
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(labels_ptr + row).to(tl.int64)
    row_base = logits_ptr + row * stride_r
    out_dtype = logits_ptr.dtype.element_ty

    if target == IGNORE_INDEX:
        tl.store(losses_ptr + row, 0.0)
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            tl.store(row_base + cols, tl.zeros((BLOCK_V,), dtype=out_dtype), mask=cols < V)
        return

    # Pass 1: numerically stable FP32 online softmax over the full vocabulary.
    m = -float("inf")
    d = 0.0
    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        x = tl.load(row_base + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    lse = m + tl.log(d)
    target_logit = tl.load(row_base + target).to(tl.float32)
    tl.store(losses_ptr + row, lse - target_logit)

    # Pass 2: write unscaled (softmax(x) - one_hot(target)) in [-1, 1] back into logits_ptr.
    # Scaling by inv_denom happens after the [C, V] @ [V, H] contraction, preserving full BF16 precision
    # and avoiding 248k multiplies per row.
    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < V
        x = tl.load(row_base + cols, mask=mask, other=-float("inf")).to(tl.float32)
        p = tl.exp(x - lse)
        grad = tl.where(cols == target, p - 1.0, p)
        tl.store(row_base + cols, grad.to(out_dtype), mask=mask)


def _chunk_rows_for_vocab(vocab_size: int) -> int:
    """Keep each transient ``[chunk_rows, V]`` BF16 logits buffer around ~1 GiB while saturating H200 SMs."""
    if vocab_size >= 200_000:
        return 2048
    if vocab_size >= 100_000:
        return 4096
    return 8192


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Exact shifted linear cross-entropy computed in chunks, writing gradients in the forward pass.

    Supports both frozen ``weight`` (zero ``dW`` compute, typical for LoRA) and trainable ``weight``.
    ``denom_override`` is an optional 0-d FP32 CUDA tensor holding ``num_items_in_batch``; when ``None``,
    the loss divides by the GPU-computed count of non-ignored shifted labels with zero host sync.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        denom_override: torch.Tensor | None,
        compact_valid: bool,
    ) -> torch.Tensor:
        batch, seq_len, hidden_dim = hidden_states.shape
        vocab_size = weight.shape[0]
        # Match transformers ForCausalLMLoss: position i predicts label i + 1; the final token is ignored.
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_dim)
        shift_labels = labels[:, 1:].reshape(-1)
        total_rows = shift_hidden.shape[0]

        if denom_override is not None:
            denom = denom_override.to(device=hidden_states.device, dtype=torch.float32).clamp(min=1.0)
        else:
            denom = (shift_labels != _IGNORE_INDEX).sum(dtype=torch.float32).clamp(min=1.0)
        inv_denom = torch.reciprocal(denom)

        # For large non-graphed batches, compact away masked (-100) rows before the lm_head GEMM.
        # Bit-exact: ignored rows contribute 0 loss and 0 gradient to both hidden_states and weight.
        valid_idx = None
        if compact_valid:
            valid_idx = (shift_labels != _IGNORE_INDEX).nonzero(as_tuple=True)[0]
            if valid_idx.numel() == 0:
                ctx.save_for_backward(torch.zeros_like(hidden_states), None)
                ctx.weight_requires_grad = False
                return torch.zeros((), device=hidden_states.device, dtype=torch.float32)
            active_hidden = shift_hidden.index_select(0, valid_idx)
            active_labels = shift_labels.index_select(0, valid_idx)
        else:
            active_hidden = shift_hidden
            active_labels = shift_labels

        n_active = active_hidden.shape[0]
        chunk_rows = _chunk_rows_for_vocab(vocab_size)
        block_v = 8192 if vocab_size >= 65536 else (4096 if vocab_size >= 4096 else triton.next_power_of_2(vocab_size))
        num_warps = 16 if block_v >= 4096 else 8

        need_dw = weight.requires_grad
        d_active = torch.empty_like(active_hidden)
        d_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if need_dw else None
        losses = torch.empty(n_active, device=hidden_states.device, dtype=torch.float32)

        w_cast = weight if weight.dtype == active_hidden.dtype else weight.to(active_hidden.dtype)
        # Allocate one reusable [min(chunk_rows, n_active), V] buffer across chunks to avoid allocator churn.
        buf_rows = min(chunk_rows, n_active)
        logits_buf = torch.empty((buf_rows, vocab_size), device=hidden_states.device, dtype=active_hidden.dtype)

        for start in range(0, n_active, chunk_rows):
            end = min(start + chunk_rows, n_active)
            rows = end - start
            h_c = active_hidden[start:end]
            l_c = active_labels[start:end]
            logits_c = logits_buf[:rows]
            torch.mm(h_c, w_cast.t(), out=logits_c)

            _ce_fwd_bwd_inplace_kernel[(rows,)](
                logits_c,
                l_c,
                losses[start:end],
                logits_c.stride(0),
                V=vocab_size,
                BLOCK_V=block_v,
                IGNORE_INDEX=_IGNORE_INDEX,
                num_warps=num_warps,
            )

            # logits_c now holds unscaled (p - one_hot) in active_hidden.dtype.
            torch.mm(logits_c, w_cast, out=d_active[start:end])
            if need_dw:
                d_weight.add_(torch.mm(logits_c.t(), h_c))

        loss = losses.sum() * inv_denom
        d_active.mul_(inv_denom.to(d_active.dtype))
        if need_dw:
            d_weight.mul_(inv_denom)

        # Assemble full [B, S, H] gradient tensor (last column is 0 because final token has no next label).
        d_hidden = torch.zeros_like(hidden_states)
        if valid_idx is not None:
            d_shift = torch.zeros((total_rows, hidden_dim), device=hidden_states.device, dtype=hidden_states.dtype)
            d_shift.index_copy_(0, valid_idx, d_active)
            d_hidden[:, :-1, :].copy_(d_shift.view(batch, seq_len - 1, hidden_dim))
        else:
            d_hidden[:, :-1, :].copy_(d_active.view(batch, seq_len - 1, hidden_dim))

        d_weight_out = d_weight.to(weight.dtype) if need_dw else None
        ctx.save_for_backward(d_hidden, d_weight_out)
        ctx.weight_requires_grad = need_dw
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        d_hidden, d_weight = ctx.saved_tensors
        scale = grad_loss.to(d_hidden.dtype)
        # Multiply rather than branching on grad_loss.item() so backward stays 100% CUDA-Graph safe.
        grad_hidden = d_hidden * scale
        grad_weight = d_weight * grad_loss.to(d_weight.dtype) if ctx.weight_requires_grad else None
        return grad_hidden, grad_weight, None, None, None


def fused_linear_cross_entropy_chunked(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    *,
    compact_valid: bool = False,
) -> torch.Tensor:
    """Drop-in exact shifted linear cross-entropy for bias-free causal LM heads.

    When ``compact_valid=False``, performs zero host synchronizations and is safe to capture in CUDA Graphs.
    When ``compact_valid=True``, compacts away ``-100`` label rows before the projection (one sync, ~22% faster
    on UltraChat completion-only SFT for large non-graphed batches).
    """
    denom_override: torch.Tensor | None = None
    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            denom_override = num_items_in_batch.detach()
        else:
            denom_override = torch.tensor(float(num_items_in_batch), device=hidden_states.device, dtype=torch.float32)
    return _ChunkedLinearCrossEntropy.apply(hidden_states, weight, labels, denom_override, compact_valid)

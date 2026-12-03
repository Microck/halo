"""Triton kernels for Inkling 2's fp32 residual paths, each an autograd function:

- the block (and Inkling-2-Mini's message) attention residual, where every token's learned queries attend over its
  RMS-normed block states, and
- Inkling-2-Mini's message gate, ``(1 - tanh(forget)) * hidden + tanh(gain) * message``, as its two elementwise halves
  around the gate projections: the normed ``[hidden | message]`` input and the tanh mix.

The eager forms materialize the stacked states in fp32, their norm and every product as tensors of their own, and keep
them for the backward. Here one program reads a token's inputs and writes its output, every intermediate in fp32
registers, and the backward recomputes the norms and softmax weights from the inputs the graph already holds. Every
token is one program's work with no atomic, so a run is repeatable; the hidden size is a runtime argument, so one
compile serves every width and row count."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# Columns per chunk of a token's hidden vector, a power of two as ``tl.arange`` takes.
_BLOCK = 512


def _flat_rows(t: torch.Tensor, trailing: int) -> torch.Tensor:
    """``t`` with its leading dims merged into one, a view where the strides allow it; the last dim unit-strided."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.flatten(0, -trailing - 1)


# --------------------------------------------------------------------------------------------------------------------
# Block attention residual
# --------------------------------------------------------------------------------------------------------------------


@triton.jit
def _load_state(blocks_ptr, partial_ptr, row, b, cols, in_col, stride_bt, stride_bb, stride_pt, NB: tl.constexpr):
    """Token ``row``'s state ``b`` of the stack ``[blocks..., partial]`` at ``cols``, in fp32."""
    if b == NB - 1:
        x = tl.load(partial_ptr + row * stride_pt + cols, mask=in_col, other=0.0).to(tl.float32)
    else:
        x = tl.load(blocks_ptr + row * stride_bt + b * stride_bb + cols, mask=in_col, other=0.0).to(tl.float32)
    return x


@triton.jit
def _residual_sums(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    row,
    hidden,
    stride_bt,
    stride_bb,
    stride_pt,
    NB: tl.constexpr,
    Q: tl.constexpr,
    NB_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    WITH_GRAD: tl.constexpr,
):
    """Per state ``b``: ``sum(x_b^2)``, and per query ``q``: ``<x_b, query_q>`` and (``WITH_GRAD``) ``<x_b, dout_q>``,
    over one pass through the token's states."""
    lane_b = tl.arange(0, NB_PAD)
    lane_q = tl.arange(0, Q_PAD)
    squares = tl.zeros((NB_PAD,), dtype=tl.float32)
    query_dots = tl.zeros((NB_PAD, Q_PAD), dtype=tl.float32)
    grad_dots = tl.zeros((NB_PAD, Q_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        in_tile = (lane_q[:, None] < Q) & in_col[None, :]
        query = tl.load(query_ptr + lane_q[:, None] * hidden + cols[None, :], mask=in_tile, other=0.0)
        if WITH_GRAD:
            grad = tl.load(grad_ptr + (row * Q + lane_q[:, None]) * hidden + cols[None, :], mask=in_tile, other=0.0)
        for b in tl.static_range(NB):
            x = _load_state(blocks_ptr, partial_ptr, row, b, cols, in_col, stride_bt, stride_bb, stride_pt, NB)
            at_b = lane_b == b
            squares += tl.where(at_b, tl.sum(x * x, axis=0), 0.0)
            query_dots += tl.where(at_b[:, None], tl.sum(query * x[None, :], axis=1)[None, :], 0.0)
            if WITH_GRAD:
                grad_dots += tl.where(at_b[:, None], tl.sum(grad * x[None, :], axis=1)[None, :], 0.0)
    return squares, query_dots, grad_dots


@triton.jit
def _residual_weights(squares, query_dots, hidden, eps, scale, NB: tl.constexpr, NB_PAD: tl.constexpr):
    """Each state's rstd ``[NB_PAD]`` and the ``[NB_PAD, Q_PAD]`` softmax weights over the states, per query."""
    rstd = tl.rsqrt(squares / hidden + eps)
    logits = query_dots * rstd[:, None] * scale
    logits = tl.where((tl.arange(0, NB_PAD) < NB)[:, None], logits, float("-inf"))
    exps = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    return rstd, exps / tl.sum(exps, axis=0)[None, :]


@triton.jit
def _row_of(tile, b, NB_PAD: tl.constexpr):
    """Row ``b`` of a ``[NB_PAD, Q_PAD]`` tile, ``[Q_PAD]``."""
    return tl.sum(tl.where((tl.arange(0, NB_PAD) == b)[:, None], tile, 0.0), axis=0)


@triton.jit
def _entry_of(vector, b, NB_PAD: tl.constexpr):
    return tl.sum(tl.where(tl.arange(0, NB_PAD) == b, vector, 0.0), axis=0)


@triton.jit
def _residual_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    hidden,
    stride_bt,
    stride_bb,
    stride_pt,
    eps,
    scale,
    NB: tl.constexpr,
    Q: tl.constexpr,
    NB_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    squares, query_dots, _ = _residual_sums(
        blocks_ptr, partial_ptr, query_ptr, query_ptr, row, hidden, stride_bt, stride_bb, stride_pt,
        NB, Q, NB_PAD, Q_PAD, BLOCK, False,
    )  # fmt: skip
    rstd, weights = _residual_weights(squares, query_dots, hidden, eps, scale, NB, NB_PAD)
    lane_q = tl.arange(0, Q_PAD)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        acc = tl.zeros((Q_PAD, BLOCK), dtype=tl.float32)
        for b in tl.static_range(NB):
            x = _load_state(blocks_ptr, partial_ptr, row, b, cols, in_col, stride_bt, stride_bb, stride_pt, NB)
            # sum_b weight_b * (rstd_b * x_b), the normed state scaled by its weight
            acc += (_row_of(weights, b, NB_PAD) * _entry_of(rstd, b, NB_PAD))[:, None] * x[None, :]
        in_tile = (lane_q[:, None] < Q) & in_col[None, :]
        tl.store(out_ptr + (row * Q + lane_q[:, None]) * hidden + cols[None, :], acc, mask=in_tile)


@triton.jit
def _residual_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    dblocks_ptr,
    dpartial_ptr,
    coef_ptr,
    hidden,
    stride_bt,
    stride_bb,
    stride_pt,
    eps,
    scale,
    NB: tl.constexpr,
    Q: tl.constexpr,
    NB_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    WITH_QUERY_GRAD: tl.constexpr,
):
    # With y_b = rstd_b * x_b, logits l_bq = scale * <y_b, query_q>, w = softmax_b(l) and out_q = sum_b w_bq * y_b:
    #   dw_bq = <dout_q, y_b>,  dl_bq = w_bq * (dw_bq - sum_c w_cq * dw_cq),
    #   dy_b = sum_q w_bq * dout_q + scale * dl_bq * query_q,
    #   dx_b = rstd_b * dy_b - rstd_b^3 * x_b * mean(dy_b * x_b), and
    # where mean(dy_b * x_b) = sum_q (w_bq * <dout_q, x_b> + scale * dl_bq * <query_q, x_b>) / hidden comes off the
    # first pass's dot products, so the second pass writes dx in one sweep.
    row = tl.program_id(0).to(tl.int64)
    squares, query_dots, grad_dots = _residual_sums(
        blocks_ptr, partial_ptr, query_ptr, grad_ptr, row, hidden, stride_bt, stride_bb, stride_pt,
        NB, Q, NB_PAD, Q_PAD, BLOCK, True,
    )  # fmt: skip
    rstd, weights = _residual_weights(squares, query_dots, hidden, eps, scale, NB, NB_PAD)
    dweights = grad_dots * rstd[:, None]
    dlogits = weights * (dweights - tl.sum(weights * dweights, axis=0)[None, :])
    projection = tl.sum(weights * grad_dots + scale * dlogits * query_dots, axis=1) / hidden
    lane_b = tl.arange(0, NB_PAD)
    lane_q = tl.arange(0, Q_PAD)
    if WITH_QUERY_GRAD:
        # dquery_q = sum_b scale * dl_bq * rstd_b * x_b, reduced over tokens by the caller.
        coef = scale * dlogits * rstd[:, None]
        in_coef = (lane_b[:, None] < NB) & (lane_q[None, :] < Q)
        tl.store(coef_ptr + (row * NB + lane_b[:, None]) * Q + lane_q[None, :], coef, mask=in_coef)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        in_tile = (lane_q[:, None] < Q) & in_col[None, :]
        query = tl.load(query_ptr + lane_q[:, None] * hidden + cols[None, :], mask=in_tile, other=0.0)
        grad = tl.load(grad_ptr + (row * Q + lane_q[:, None]) * hidden + cols[None, :], mask=in_tile, other=0.0)
        for b in tl.static_range(NB):
            x = _load_state(blocks_ptr, partial_ptr, row, b, cols, in_col, stride_bt, stride_bb, stride_pt, NB)
            w_b = _row_of(weights, b, NB_PAD)
            dl_b = _row_of(dlogits, b, NB_PAD)
            dy = tl.sum(w_b[:, None] * grad + (scale * dl_b)[:, None] * query, axis=0)
            r = _entry_of(rstd, b, NB_PAD)
            dx = r * dy - (r * r * r * _entry_of(projection, b, NB_PAD)) * x
            if b == NB - 1:
                tl.store(dpartial_ptr + row * hidden + cols, dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)
            else:
                dst = dblocks_ptr + (row * (NB - 1) + b) * hidden + cols
                tl.store(dst, dx.to(dblocks_ptr.dtype.element_ty), mask=in_col)


def _residual_meta(num_states: int, num_queries: int) -> dict:
    return {
        "NB": num_states,
        "Q": num_queries,
        "NB_PAD": triton.next_power_of_2(num_states),
        "Q_PAD": triton.next_power_of_2(num_queries),
        "BLOCK": _BLOCK,
        "num_warps": 4,
    }


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, query, eps: float, scale: float):
        lead, (num_blocks, hidden) = partial.shape[:-1], block_states.shape[-2:]
        blocks = _flat_rows(block_states, 2)
        part = _flat_rows(partial, 1)
        query = query.contiguous()
        rows, num_queries = part.shape[0], query.shape[0]
        out = torch.empty(rows, num_queries, hidden, device=part.device, dtype=torch.float32)
        if rows:
            _residual_fwd_kernel[(rows,)](
                blocks if num_blocks else part, part, query, out, hidden,
                blocks.stride(0), blocks.stride(1), part.stride(0), eps, scale,
                **_residual_meta(num_blocks + 1, num_queries),
            )  # fmt: skip
        ctx.save_for_backward(blocks, part, query)
        ctx.shapes = (block_states.shape, block_states.dtype, partial.shape, partial.dtype)
        ctx.eps, ctx.scale = eps, scale
        return out.view(*lead, num_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        blocks, part, query = ctx.saved_tensors
        blocks_shape, blocks_dtype, partial_shape, partial_dtype = ctx.shapes
        rows, num_queries, hidden = part.shape[0], query.shape[0], part.shape[-1]
        num_blocks = blocks_shape[-2]
        grad = grad_out.reshape(rows, num_queries, hidden).float().contiguous()
        dblocks = torch.empty(rows, num_blocks, hidden, device=part.device, dtype=blocks_dtype)
        dpartial = torch.empty(rows, hidden, device=part.device, dtype=partial_dtype)
        with_query_grad = ctx.needs_input_grad[2]
        coef = torch.empty(rows, num_blocks + 1, num_queries, device=part.device) if with_query_grad else grad
        if rows:
            _residual_bwd_kernel[(rows,)](
                blocks if num_blocks else part, part, query, grad,
                dblocks if num_blocks else dpartial, dpartial, coef, hidden,
                blocks.stride(0), blocks.stride(1), part.stride(0), ctx.eps, ctx.scale,
                WITH_QUERY_GRAD=with_query_grad, **_residual_meta(num_blocks + 1, num_queries),
            )  # fmt: skip
        dquery = None
        if with_query_grad:
            # Query training is off the hot path (the release's queries take no adapter): a GEMM per state.
            states = [*blocks.unbind(1), part]
            dquery = sum(coef[:, b].T @ state.float() for b, state in enumerate(states)).to(query.dtype)
        return dblocks.view(blocks_shape), dpartial.view(partial_shape), dquery, None, None


def block_attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float, scale: float
) -> torch.Tensor:
    """``softmax_b(scale * <norm(s_b), query_q>)``-weighted sum of ``norm(s_b)`` over the stack ``s = [*block_states,
    partial]``, ``norm`` the unweighted RMS norm at ``eps``, for ``[..., blocks, hidden]`` ``block_states``, ``[...,
    hidden]`` ``partial`` and ``[queries, hidden]`` ``query``: ``[..., queries, hidden]`` in fp32, as transformers'
    ``Inkling2BlockAttentionResidual`` computes it over ``cat([block_states, partial]).float()``. Each input's gradient
    comes back in its own dtype."""
    return _BlockAttentionResidual.apply(block_states, partial, query, eps, scale)


# --------------------------------------------------------------------------------------------------------------------
# Message gate
# --------------------------------------------------------------------------------------------------------------------


@triton.jit
def _rstd(x_ptr, hidden, eps, BLOCK: tl.constexpr):
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    return tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)


@triton.jit
def _gate_input_fwd_kernel(hidden_ptr, message_ptr, out_ptr, hidden, stride_h, stride_m, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    for half in tl.static_range(2):
        x_ptr = hidden_ptr + row * stride_h if half == 0 else message_ptr + row * stride_m
        rstd = _rstd(x_ptr, hidden, eps, BLOCK)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dst = out_ptr + row * 2 * hidden + half * hidden + cols
            tl.store(dst, (x * rstd).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _gate_input_bwd_kernel(
    hidden_ptr, message_ptr, grad_ptr, dhidden_ptr, dmessage_ptr, hidden, stride_h, stride_m, eps, BLOCK: tl.constexpr
):
    # dx = rstd * dy - x * rstd^3 * mean(dy * x), per half.
    row = tl.program_id(0).to(tl.int64)
    for half in tl.static_range(2):
        x_ptr = hidden_ptr + row * stride_h if half == 0 else message_ptr + row * stride_m
        dx_ptr = dhidden_ptr if half == 0 else dmessage_ptr
        g_ptr = grad_ptr + row * 2 * hidden + half * hidden
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        dots = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            squares += x * x
            dots += g * x
        rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
        coefficient = rstd * rstd * rstd * tl.sum(dots, axis=0) / hidden
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dx_ptr + row * hidden + cols, rstd * g - coefficient * x, mask=in_col)


class _MessageGateInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, eps: float, dtype: torch.dtype):
        lead, hidden = hidden_states.shape[:-1], hidden_states.shape[-1]
        h, m = _flat_rows(hidden_states, 1), _flat_rows(message, 1)
        out = torch.empty(h.shape[0], 2 * hidden, device=h.device, dtype=dtype)
        if h.shape[0]:
            _gate_input_fwd_kernel[(h.shape[0],)](h, m, out, hidden, h.stride(0), m.stride(0), eps, BLOCK=_BLOCK)
        ctx.save_for_backward(h, m)
        ctx.eps, ctx.shapes = eps, (hidden_states.shape, message.shape)
        return out.view(*lead, 2 * hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        h, m = ctx.saved_tensors
        rows, hidden = h.shape
        grad = grad_out.reshape(rows, 2 * hidden).contiguous()
        dh = torch.empty(rows, hidden, device=h.device, dtype=torch.float32)
        dm = torch.empty(rows, hidden, device=h.device, dtype=torch.float32)
        if rows:
            _gate_input_bwd_kernel[(rows,)](
                h, m, grad, dh, dm, hidden, h.stride(0), m.stride(0), ctx.eps, BLOCK=_BLOCK
            )  # fmt: skip
        return dh.view(ctx.shapes[0]), dm.view(ctx.shapes[1]), None, None


@triton.jit
def _gate_mix_fwd_kernel(
    hidden_ptr, message_ptr, forget_ptr, gain_ptr, out_ptr, hidden, stride_h, stride_m, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    h = tl.load(hidden_ptr + row * stride_h + cols, mask=in_col, other=0.0)
    m = tl.load(message_ptr + row * stride_m + cols, mask=in_col, other=0.0)
    forget = tanh(tl.load(forget_ptr + row * hidden + cols, mask=in_col, other=0.0))
    gain = tanh(tl.load(gain_ptr + row * hidden + cols, mask=in_col, other=0.0))
    tl.store(out_ptr + row * hidden + cols, (1.0 - forget) * h + gain * m, mask=in_col)


@triton.jit
def _gate_mix_bwd_kernel(
    hidden_ptr,
    message_ptr,
    forget_ptr,
    gain_ptr,
    grad_ptr,
    dhidden_ptr,
    dmessage_ptr,
    dforget_ptr,
    dgain_ptr,
    hidden,
    stride_h,
    stride_m,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    at = row * hidden + cols
    h = tl.load(hidden_ptr + row * stride_h + cols, mask=in_col, other=0.0)
    m = tl.load(message_ptr + row * stride_m + cols, mask=in_col, other=0.0)
    forget = tanh(tl.load(forget_ptr + at, mask=in_col, other=0.0))
    gain = tanh(tl.load(gain_ptr + at, mask=in_col, other=0.0))
    g = tl.load(grad_ptr + at, mask=in_col, other=0.0)
    tl.store(dhidden_ptr + at, g * (1.0 - forget), mask=in_col)
    tl.store(dmessage_ptr + at, g * gain, mask=in_col)
    # torch's tanh backward, grad * (1 - tanh^2), on the products' gradients.
    tl.store(dforget_ptr + at, -(g * h) * (1.0 - forget * forget), mask=in_col)
    tl.store(dgain_ptr + at, (g * m) * (1.0 - gain * gain), mask=in_col)


class _MessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, forget, gain):
        shape, hidden = hidden_states.shape, hidden_states.shape[-1]
        h, m = _flat_rows(hidden_states, 1), _flat_rows(message, 1)
        f, g = _flat_rows(forget, 1).contiguous(), _flat_rows(gain, 1).contiguous()
        rows = h.shape[0]
        out = torch.empty(rows, hidden, device=h.device, dtype=torch.float32)
        grid = (rows, triton.cdiv(hidden, _BLOCK))
        if rows:
            _gate_mix_fwd_kernel[grid](h, m, f, g, out, hidden, h.stride(0), m.stride(0), BLOCK=_BLOCK)
        ctx.save_for_backward(h, m, f, g)
        ctx.shapes = (shape, message.shape, forget.shape, gain.shape)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        h, m, f, g = ctx.saved_tensors
        rows, hidden = f.shape
        grad = grad_out.reshape(rows, hidden).float().contiguous()
        dh, dm, df, dg = (torch.empty(rows, hidden, device=f.device, dtype=torch.float32) for _ in range(4))
        if rows:
            _gate_mix_bwd_kernel[(rows, triton.cdiv(hidden, _BLOCK))](
                h, m, f, g, grad, dh, dm, df, dg, hidden, h.stride(0), m.stride(0), BLOCK=_BLOCK
            )  # fmt: skip
        return tuple(d.view(shape) for d, shape in zip((dh, dm, df, dg), ctx.shapes, strict=True))


def message_gate_input(hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype):
    """``cat([norm(hidden_states), norm(message)], -1).to(dtype)`` for fp32 ``[..., hidden]`` inputs, ``norm`` the
    unweighted RMS norm at ``eps``, as ``Inkling2LoopMessageGate`` feeds its ``down_proj``."""
    return _MessageGateInput.apply(hidden_states, message, eps, dtype)


def message_gate_mix(hidden_states: torch.Tensor, message: torch.Tensor, forget: torch.Tensor, gain: torch.Tensor):
    """``(1 - tanh(forget)) * hidden_states + tanh(gain) * message`` over fp32 ``[..., hidden]`` tensors, as
    ``Inkling2LoopMessageGate`` mixes its gate projections' outputs in."""
    return _MessageGateMix.apply(hidden_states, message, forget, gain)

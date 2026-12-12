"""Original Triton kernels and fused training primitives for Qwen3.5 hybrid GDN + Attention layers.

Every kernel operates in native channels-last / FlashAttention-3 layout (``[B, S, ...]``) to eliminate transposes,
copies, and redundant FP32 casts, while maintaining zero host synchronizations for CUDA-Graph capture.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.gate import gdn_gate_bwd, gdn_gate_chunk_cumsum
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2

# ---------------------------------------------------------------------------
# 1. Single-pass Zero-Centered Gemma RMSNorm & Fused Residual-Add + RMSNorm
# ---------------------------------------------------------------------------


@triton.jit
def _rms_norm_gemma_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    eps,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * D + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_gemma_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dy = tl.load(dy_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    m = dy * w1
    coeff = (rstd * rstd * rstd / D) * tl.sum(m * x, axis=0)
    dx = m * rstd - x * coeff
    tl.store(dx_ptr + row * D + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _add_rms_norm_gemma_fwd_kernel(
    res_ptr,
    hidden_ptr,
    w_ptr,
    new_res_ptr,
    y_ptr,
    rstd_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    eps,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dtype = new_res_ptr.dtype.element_ty
    res = tl.load(res_ptr + row * D + cols, mask=mask, other=0.0)
    hid = tl.load(hidden_ptr + row * D + cols, mask=mask, other=0.0)
    # Match eager residual = residual + hidden_states rounding in model dtype before FP32 norm.
    sum_bf = (res.to(tl.float32) + hid.to(tl.float32)).to(dtype)
    tl.store(new_res_ptr + row * D + cols, sum_bf, mask=mask)
    x = sum_bf.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * D + cols, y.to(dtype), mask=mask)


@triton.jit
def _add_rms_norm_gemma_bwd_dx_kernel(
    dres_ptr,
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dres = tl.load(dres_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    m = dy * w1
    coeff = (rstd * rstd * rstd / D) * tl.sum(m * x, axis=0)
    dx = dres + (m * rstd - x * coeff)
    tl.store(dx_ptr + row * D + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _rms_norm_dweight(
    dy_2d: torch.Tensor, x_2d: torch.Tensor, rstd: torch.Tensor, weight_dtype: torch.dtype
) -> torch.Tensor:
    """Chunked FP32 weight gradient for RMSNorm (only invoked when norm weight is trainable)."""
    dweight = torch.zeros(x_2d.shape[-1], device=x_2d.device, dtype=torch.float32)
    for start in range(0, x_2d.shape[0], 4096):
        stop = start + 4096
        dweight += (dy_2d[start:stop].float() * x_2d[start:stop].float() * rstd[start:stop, None]).sum(0)
    return dweight.to(weight_dtype)


class _FusedRMSNormGemma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        rows = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(D)
        _rms_norm_gemma_fwd_kernel[(rows,)](x_2d, weight, y, rstd, D=D, BLOCK=block, eps=eps, num_warps=4)
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        D = x_2d.shape[-1]
        rows = x_2d.shape[0]
        dy_2d = dy.contiguous().view(rows, D)
        dx = torch.empty_like(x_2d)
        block = triton.next_power_of_2(D)
        _rms_norm_gemma_bwd_dx_kernel[(rows,)](dy_2d, x_2d, weight, rstd, dx, D=D, BLOCK=block, num_warps=4)
        dw = _rms_norm_dweight(dy_2d, x_2d, rstd, weight.dtype) if ctx.needs_input_grad[1] else None
        return dx.view(ctx.orig_shape), dw, None


class _FusedAddRMSNormGemma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = residual.shape
        D = orig_shape[-1]
        res_2d = residual.contiguous().view(-1, D)
        hid_2d = hidden.contiguous().view(-1, D)
        rows = res_2d.shape[0]
        new_res = torch.empty_like(res_2d)
        y = torch.empty_like(res_2d)
        rstd = torch.empty(rows, device=residual.device, dtype=torch.float32)
        block = triton.next_power_of_2(D)
        _add_rms_norm_gemma_fwd_kernel[(rows,)](
            res_2d, hid_2d, weight, new_res, y, rstd, D=D, BLOCK=block, eps=eps, num_warps=4
        )
        ctx.save_for_backward(new_res, weight, rstd)
        ctx.orig_shape = orig_shape
        return new_res.view(orig_shape), y.view(orig_shape)

    @staticmethod
    def backward(ctx, d_new_res: torch.Tensor | None, dy: torch.Tensor | None):
        new_res, weight, rstd = ctx.saved_tensors
        D = new_res.shape[-1]
        rows = new_res.shape[0]
        if dy is None:
            return d_new_res, d_new_res, None, None
        dy_2d = dy.contiguous().view(rows, D)
        dx = torch.empty_like(new_res)
        block = triton.next_power_of_2(D)
        if d_new_res is None:
            _rms_norm_gemma_bwd_dx_kernel[(rows,)](dy_2d, new_res, weight, rstd, dx, D=D, BLOCK=block, num_warps=4)
        else:
            dres_2d = d_new_res.contiguous().view(rows, D)
            _add_rms_norm_gemma_bwd_dx_kernel[(rows,)](
                dres_2d, dy_2d, new_res, weight, rstd, dx, D=D, BLOCK=block, num_warps=4
            )
        dw = _rms_norm_dweight(dy_2d, new_res, rstd, weight.dtype) if ctx.needs_input_grad[2] else None
        dx_out = dx.view(ctx.orig_shape)
        return dx_out, dx_out, dw, None


def fused_rms_norm_gemma(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _FusedRMSNormGemma.apply(x, weight, eps)


def fused_add_rms_norm_gemma(
    residual: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedAddRMSNormGemma.apply(residual, hidden, weight, eps)


# ---------------------------------------------------------------------------
# 2. Channels-Last Causal Depthwise Conv1d (k=4) + SiLU + Contiguous QKV Split
# ---------------------------------------------------------------------------


@triton.jit
def _conv1d_silu_qkv_fwd_kernel(
    x_ptr,
    w_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    S,
    stride_xb,
    stride_xt,
    C_TOTAL: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VAL_DIM: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Process one (batch, time_tile, channel_tile) block in channels-last layout with a 4-register sliding window."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)

    c_start = pid_c * BC
    c = c_start + tl.arange(0, BC)
    c_mask = c < C_TOTAL

    # Load depthwise weights w[c, 0..3] once per CTA (weight shape [C_TOTAL, 4]).
    w0 = tl.load(w_ptr + c * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    t0 = pid_t * BT
    b_x_off = pid_b * stride_xb

    # Prime the 3 left-context registers from t0 - 3, t0 - 2, t0 - 1.
    xm3 = tl.load(
        x_ptr + b_x_off + (t0 - 3) * stride_xt + c, mask=c_mask & ((t0 - 3) >= 0) & ((t0 - 3) < S), other=0.0
    ).to(tl.float32)
    xm2 = tl.load(
        x_ptr + b_x_off + (t0 - 2) * stride_xt + c, mask=c_mask & ((t0 - 2) >= 0) & ((t0 - 2) < S), other=0.0
    ).to(tl.float32)
    xm1 = tl.load(
        x_ptr + b_x_off + (t0 - 1) * stride_xt + c, mask=c_mask & ((t0 - 1) >= 0) & ((t0 - 1) < S), other=0.0
    ).to(tl.float32)

    # Every BC-aligned channel tile falls wholly inside Q, K, or V (KEY_DIM and VAL_DIM are multiples of BC).
    out_dtype = x_ptr.dtype.element_ty
    if c_start < KEY_DIM:
        b_o_off = pid_b * S * KEY_DIM
        for dt in range(BT):
            t = t0 + dt
            t_valid = t < S
            x0 = tl.load(x_ptr + b_x_off + t * stride_xt + c, mask=c_mask & t_valid, other=0.0).to(tl.float32)
            z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            y = z * tl.sigmoid(z)
            tl.store(q_ptr + b_o_off + t * KEY_DIM + c, y.to(out_dtype), mask=c_mask & t_valid)
            xm3, xm2, xm1 = xm2, xm1, x0
    elif c_start < 2 * KEY_DIM:
        out_c = c - KEY_DIM
        b_o_off = pid_b * S * KEY_DIM
        for dt in range(BT):
            t = t0 + dt
            t_valid = t < S
            x0 = tl.load(x_ptr + b_x_off + t * stride_xt + c, mask=c_mask & t_valid, other=0.0).to(tl.float32)
            z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            y = z * tl.sigmoid(z)
            tl.store(k_ptr + b_o_off + t * KEY_DIM + out_c, y.to(out_dtype), mask=c_mask & t_valid)
            xm3, xm2, xm1 = xm2, xm1, x0
    else:
        out_c = c - 2 * KEY_DIM
        b_o_off = pid_b * S * VAL_DIM
        for dt in range(BT):
            t = t0 + dt
            t_valid = t < S
            x0 = tl.load(x_ptr + b_x_off + t * stride_xt + c, mask=c_mask & t_valid, other=0.0).to(tl.float32)
            z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            y = z * tl.sigmoid(z)
            tl.store(v_ptr + b_o_off + t * VAL_DIM + out_c, y.to(out_dtype), mask=c_mask & t_valid)
            xm3, xm2, xm1 = xm2, xm1, x0


@triton.jit
def _conv1d_silu_qkv_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dx_ptr,
    S,
    stride_xb,
    stride_xt,
    C_TOTAL: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VAL_DIM: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Exact backward recomputing pre-activation ``z`` on the fly so forward saves only ``x``."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)

    c_start = pid_c * BC
    c = c_start + tl.arange(0, BC)
    c_mask = c < C_TOTAL

    w0 = tl.load(w_ptr + c * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    if c_start < KEY_DIM:
        dy_ptr = dq_ptr
        in_dim = KEY_DIM
        in_c = c
    elif c_start < 2 * KEY_DIM:
        dy_ptr = dk_ptr
        in_dim = KEY_DIM
        in_c = c - KEY_DIM
    else:
        dy_ptr = dv_ptr
        in_dim = VAL_DIM
        in_c = c - 2 * KEY_DIM

    t0 = pid_t * BT
    b_x_off = pid_b * stride_xb
    b_dx_off = pid_b * S * C_TOTAL
    b_dy_off = pid_b * S * in_dim
    out_dtype = dx_ptr.dtype.element_ty

    xm3 = tl.load(
        x_ptr + b_x_off + (t0 - 3) * stride_xt + c, mask=c_mask & ((t0 - 3) >= 0) & ((t0 - 3) < S), other=0.0
    ).to(tl.float32)
    xm2 = tl.load(
        x_ptr + b_x_off + (t0 - 2) * stride_xt + c, mask=c_mask & ((t0 - 2) >= 0) & ((t0 - 2) < S), other=0.0
    ).to(tl.float32)
    xm1 = tl.load(
        x_ptr + b_x_off + (t0 - 1) * stride_xt + c, mask=c_mask & ((t0 - 1) >= 0) & ((t0 - 1) < S), other=0.0
    ).to(tl.float32)

    # Compute dz[t0]
    x_cur = tl.load(x_ptr + b_x_off + (t0 + 0) * stride_xt + c, mask=c_mask & ((t0 + 0) < S), other=0.0).to(tl.float32)
    z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x_cur
    sig = tl.sigmoid(z)
    dy = tl.load(dy_ptr + b_dy_off + (t0 + 0) * in_dim + in_c, mask=c_mask & ((t0 + 0) < S), other=0.0).to(tl.float32)
    dz0 = tl.where((t0 + 0) < S, dy * sig * (1.0 + z * (1.0 - sig)), 0.0)
    xm3, xm2, xm1 = xm2, xm1, x_cur

    # Compute dz[t0 + 1]
    x_cur = tl.load(x_ptr + b_x_off + (t0 + 1) * stride_xt + c, mask=c_mask & ((t0 + 1) < S), other=0.0).to(tl.float32)
    z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x_cur
    sig = tl.sigmoid(z)
    dy = tl.load(dy_ptr + b_dy_off + (t0 + 1) * in_dim + in_c, mask=c_mask & ((t0 + 1) < S), other=0.0).to(tl.float32)
    dz1 = tl.where((t0 + 1) < S, dy * sig * (1.0 + z * (1.0 - sig)), 0.0)
    xm3, xm2, xm1 = xm2, xm1, x_cur

    # Compute dz[t0 + 2]
    x_cur = tl.load(x_ptr + b_x_off + (t0 + 2) * stride_xt + c, mask=c_mask & ((t0 + 2) < S), other=0.0).to(tl.float32)
    z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x_cur
    sig = tl.sigmoid(z)
    dy = tl.load(dy_ptr + b_dy_off + (t0 + 2) * in_dim + in_c, mask=c_mask & ((t0 + 2) < S), other=0.0).to(tl.float32)
    dz2 = tl.where((t0 + 2) < S, dy * sig * (1.0 + z * (1.0 - sig)), 0.0)
    xm3, xm2, xm1 = xm2, xm1, x_cur

    for dt in range(BT):
        t = t0 + dt
        t3 = t + 3
        t3_valid = t3 < S
        x_cur = tl.load(x_ptr + b_x_off + t3 * stride_xt + c, mask=c_mask & t3_valid, other=0.0).to(tl.float32)
        z = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x_cur
        sig = tl.sigmoid(z)
        dy = tl.load(dy_ptr + b_dy_off + t3 * in_dim + in_c, mask=c_mask & t3_valid, other=0.0).to(tl.float32)
        dz3 = tl.where(t3_valid, dy * sig * (1.0 + z * (1.0 - sig)), 0.0)
        dx = w3 * dz0 + w2 * dz1 + w1 * dz2 + w0 * dz3
        tl.store(dx_ptr + b_dx_off + t * C_TOTAL + c, dx.to(out_dtype), mask=c_mask & (t < S))
        xm3, xm2, xm1 = xm2, xm1, x_cur
        dz0, dz1, dz2 = dz1, dz2, dz3


class _FusedConv1dSiLUQKV(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mixed_qkv: torch.Tensor,
        weight: torch.Tensor,
        key_dim: int,
        value_dim: int,
        head_k_dim: int,
        head_v_dim: int,
    ):
        B, S, C = mixed_qkv.shape
        # Allow strided slices (e.g., from packed [qkv|z|b|a]) with stride(-1) == 1 without copying!
        x = mixed_qkv if mixed_qkv.stride(-1) == 1 else mixed_qkv.contiguous()
        w = weight.squeeze(1).contiguous()
        q = torch.empty((B, S, key_dim // head_k_dim, head_k_dim), device=x.device, dtype=x.dtype)
        k = torch.empty((B, S, key_dim // head_k_dim, head_k_dim), device=x.device, dtype=x.dtype)
        v = torch.empty((B, S, value_dim // head_v_dim, head_v_dim), device=x.device, dtype=x.dtype)
        BT, BC = 64, 128
        grid = (triton.cdiv(S, BT), triton.cdiv(C, BC), B)
        _conv1d_silu_qkv_fwd_kernel[grid](
            x,
            w,
            q,
            k,
            v,
            S,
            x.stride(0),
            x.stride(1),
            C_TOTAL=C,
            KEY_DIM=key_dim,
            VAL_DIM=value_dim,
            BT=BT,
            BC=BC,
            num_warps=4,
        )
        ctx.save_for_backward(x, w)
        ctx.dims = (key_dim, value_dim)
        ctx.weight_shape = weight.shape
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        x, w = ctx.saved_tensors
        key_dim, value_dim = ctx.dims
        B, S, C = x.shape
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        dx = torch.empty((B, S, C), device=x.device, dtype=x.dtype)
        BT, BC = 64, 128
        grid = (triton.cdiv(S, BT), triton.cdiv(C, BC), B)
        _conv1d_silu_qkv_bwd_dx_kernel[grid](
            x,
            w,
            dq_c,
            dk_c,
            dv_c,
            dx,
            S,
            x.stride(0),
            x.stride(1),
            C_TOTAL=C,
            KEY_DIM=key_dim,
            VAL_DIM=value_dim,
            BT=BT,
            BC=BC,
            num_warps=4,
        )
        dw = None
        if ctx.needs_input_grad[1]:
            # Fallback exact dW computation when conv1d weight is trainable (full SFT).
            x_f = x.float()
            dy_f = torch.cat(
                [dq_c.view(B, S, key_dim), dk_c.view(B, S, key_dim), dv_c.view(B, S, value_dim)], dim=-1
            ).float()
            x_pad = torch.nn.functional.pad(x_f, (0, 0, 3, 0))
            w_f = w.float()
            z = (
                x_pad[:, :-3] * w_f[:, 0]
                + x_pad[:, 1:-2] * w_f[:, 1]
                + x_pad[:, 2:-1] * w_f[:, 2]
                + x_pad[:, 3:] * w_f[:, 3]
            )
            sig = torch.sigmoid(z)
            dz = dy_f * sig * (1.0 + z * (1.0 - sig))
            dw_cols = [
                (dz * x_pad[:, :-3]).sum((0, 1)),
                (dz * x_pad[:, 1:-2]).sum((0, 1)),
                (dz * x_pad[:, 2:-1]).sum((0, 1)),
                (dz * x_pad[:, 3:]).sum((0, 1)),
            ]
            dw = torch.stack(dw_cols, dim=-1).view(ctx.weight_shape).to(w.dtype)
        return dx, dw, None, None, None, None


def fused_conv1d_silu_qkv(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedConv1dSiLUQKV.apply(mixed_qkv, weight, key_dim, value_dim, head_k_dim, head_v_dim)


# ---------------------------------------------------------------------------
# 3. Fused Q/K Zero-Centered Gemma RMSNorm + Partial RoPE (in FA3 [B,S,H,D] layout)
# ---------------------------------------------------------------------------


@triton.jit
def _qk_norm_partial_rope_fwd_kernel(
    qg_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    qrstd_ptr,
    krstd_ptr,
    S,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF: tl.constexpr,
    eps,
):
    """One program per (token_row, head) across all HQ query heads and HK key heads."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, D)
    pass_mask = cols >= ROT
    out_dtype = q_out_ptr.dtype.element_ty

    if head < HQ:
        # q_and_gate layout: [B*S, HQ, 2*D]; q is [:D], gate is [D:2*D].
        qg_base = (row * HQ + head) * (2 * D)
        q_base = (row * HQ + head) * D
        x = tl.load(qg_ptr + qg_base + cols).to(tl.float32)
        gate = tl.load(qg_ptr + qg_base + D + cols)
        tl.store(gate_out_ptr + q_base + cols, gate)

        w = tl.load(qw_ptr + cols).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(qrstd_ptr + row * HQ + head, rstd)
        normed = (x * rstd * (1.0 + w)).to(out_dtype)
        tl.store(q_out_ptr + q_base + cols, normed, mask=pass_mask)
        if HALF > 0:
            h_cols = tl.arange(0, HALF)
            x1 = tl.load(qg_ptr + qg_base + h_cols).to(tl.float32)
            x2 = tl.load(qg_ptr + qg_base + HALF + h_cols).to(tl.float32)
            w1 = 1.0 + tl.load(qw_ptr + h_cols).to(tl.float32)
            w2 = 1.0 + tl.load(qw_ptr + HALF + h_cols).to(tl.float32)
            n1 = (x1 * rstd * w1).to(out_dtype).to(tl.float32)
            n2 = (x2 * rstd * w2).to(out_dtype).to(tl.float32)
            c1 = tl.load(cos_ptr + row * ROT + h_cols).to(tl.float32)
            s1 = tl.load(sin_ptr + row * ROT + h_cols).to(tl.float32)
            c2 = tl.load(cos_ptr + row * ROT + HALF + h_cols).to(tl.float32)
            s2 = tl.load(sin_ptr + row * ROT + HALF + h_cols).to(tl.float32)
            r1 = n1 * c1 - n2 * s1
            r2 = n2 * c2 + n1 * s2
            tl.store(q_out_ptr + q_base + h_cols, r1.to(out_dtype))
            tl.store(q_out_ptr + q_base + HALF + h_cols, r2.to(out_dtype))
    else:
        kh = head - HQ
        k_base = (row * HK + kh) * D
        x = tl.load(k_ptr + k_base + cols).to(tl.float32)
        w = tl.load(kw_ptr + cols).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(krstd_ptr + row * HK + kh, rstd)
        normed = (x * rstd * (1.0 + w)).to(out_dtype)
        tl.store(k_out_ptr + k_base + cols, normed, mask=pass_mask)
        if HALF > 0:
            h_cols = tl.arange(0, HALF)
            x1 = tl.load(k_ptr + k_base + h_cols).to(tl.float32)
            x2 = tl.load(k_ptr + k_base + HALF + h_cols).to(tl.float32)
            w1 = 1.0 + tl.load(kw_ptr + h_cols).to(tl.float32)
            w2 = 1.0 + tl.load(kw_ptr + HALF + h_cols).to(tl.float32)
            n1 = (x1 * rstd * w1).to(out_dtype).to(tl.float32)
            n2 = (x2 * rstd * w2).to(out_dtype).to(tl.float32)
            c1 = tl.load(cos_ptr + row * ROT + h_cols).to(tl.float32)
            s1 = tl.load(sin_ptr + row * ROT + h_cols).to(tl.float32)
            c2 = tl.load(cos_ptr + row * ROT + HALF + h_cols).to(tl.float32)
            s2 = tl.load(sin_ptr + row * ROT + HALF + h_cols).to(tl.float32)
            r1 = n1 * c1 - n2 * s1
            r2 = n2 * c2 + n1 * s2
            tl.store(k_out_ptr + k_base + h_cols, r1.to(out_dtype))
            tl.store(k_out_ptr + k_base + HALF + h_cols, r2.to(out_dtype))


@triton.jit
def _qk_norm_partial_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    dgate_ptr,
    qg_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    qrstd_ptr,
    krstd_ptr,
    dqg_ptr,
    dk_in_ptr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF: tl.constexpr,
):
    """Exact backward: inverse partial RoPE + Gemma RMSNorm backward + gate grad pack into dqg."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, D)
    out_dtype = dqg_ptr.dtype.element_ty

    if head < HQ:
        qg_base = (row * HQ + head) * (2 * D)
        q_base = (row * HQ + head) * D
        # Pack dgate directly into [D : 2*D] of dqg_ptr.
        dg = tl.load(dgate_ptr + q_base + cols)
        tl.store(dqg_ptr + qg_base + D + cols, dg)

        # Load full d_out (overwriting [:ROT] with inverse-rotated gradients below).
        do = tl.load(dq_out_ptr + q_base + cols).to(tl.float32)
        x = tl.load(qg_ptr + qg_base + cols).to(tl.float32)
        w1 = 1.0 + tl.load(qw_ptr + cols).to(tl.float32)
        rstd = tl.load(qrstd_ptr + row * HQ + head).to(tl.float32)

        # Compute inverse RoPE on [:ROT] via two HALF-wide loads (zero shared memory overhead).
        h_cols = tl.arange(0, HALF)
        do1 = tl.load(dq_out_ptr + q_base + h_cols).to(tl.float32)
        do2 = tl.load(dq_out_ptr + q_base + HALF + h_cols).to(tl.float32)
        c1 = tl.load(cos_ptr + row * ROT + h_cols).to(tl.float32)
        s1 = tl.load(sin_ptr + row * ROT + h_cols).to(tl.float32)
        c2 = tl.load(cos_ptr + row * ROT + HALF + h_cols).to(tl.float32)
        s2 = tl.load(sin_ptr + row * ROT + HALF + h_cols).to(tl.float32)
        dn1 = do1 * c1 + do2 * s2
        dn2 = do2 * c2 - do1 * s1

        # Dot product sum(dn * w1 * x) splits cleanly into pass-through [ROT:] + rotary [:ROT].
        pass_mask = cols >= ROT
        m_pass = tl.where(pass_mask, do * w1, 0.0)
        x1 = tl.load(qg_ptr + qg_base + h_cols).to(tl.float32)
        x2 = tl.load(qg_ptr + qg_base + HALF + h_cols).to(tl.float32)
        w1_1 = 1.0 + tl.load(qw_ptr + h_cols).to(tl.float32)
        w1_2 = 1.0 + tl.load(qw_ptr + HALF + h_cols).to(tl.float32)
        dot = tl.sum(m_pass * x, axis=0) + tl.sum(dn1 * w1_1 * x1 + dn2 * w1_2 * x2, axis=0)
        coeff = (rstd * rstd * rstd / D) * dot

        dx_pass = m_pass * rstd - x * coeff
        tl.store(dqg_ptr + qg_base + cols, dx_pass.to(out_dtype), mask=pass_mask)
        dx1 = dn1 * w1_1 * rstd - x1 * coeff
        dx2 = dn2 * w1_2 * rstd - x2 * coeff
        tl.store(dqg_ptr + qg_base + h_cols, dx1.to(out_dtype))
        tl.store(dqg_ptr + qg_base + HALF + h_cols, dx2.to(out_dtype))
    else:
        kh = head - HQ
        k_base = (row * HK + kh) * D
        do = tl.load(dk_out_ptr + k_base + cols).to(tl.float32)
        x = tl.load(k_ptr + k_base + cols).to(tl.float32)
        w1 = 1.0 + tl.load(kw_ptr + cols).to(tl.float32)
        rstd = tl.load(krstd_ptr + row * HK + kh).to(tl.float32)

        h_cols = tl.arange(0, HALF)
        do1 = tl.load(dk_out_ptr + k_base + h_cols).to(tl.float32)
        do2 = tl.load(dk_out_ptr + k_base + HALF + h_cols).to(tl.float32)
        c1 = tl.load(cos_ptr + row * ROT + h_cols).to(tl.float32)
        s1 = tl.load(sin_ptr + row * ROT + h_cols).to(tl.float32)
        c2 = tl.load(cos_ptr + row * ROT + HALF + h_cols).to(tl.float32)
        s2 = tl.load(sin_ptr + row * ROT + HALF + h_cols).to(tl.float32)
        dn1 = do1 * c1 + do2 * s2
        dn2 = do2 * c2 - do1 * s1

        pass_mask = cols >= ROT
        m_pass = tl.where(pass_mask, do * w1, 0.0)
        x1 = tl.load(k_ptr + k_base + h_cols).to(tl.float32)
        x2 = tl.load(k_ptr + k_base + HALF + h_cols).to(tl.float32)
        w1_1 = 1.0 + tl.load(kw_ptr + h_cols).to(tl.float32)
        w1_2 = 1.0 + tl.load(kw_ptr + HALF + h_cols).to(tl.float32)
        dot = tl.sum(m_pass * x, axis=0) + tl.sum(dn1 * w1_1 * x1 + dn2 * w1_2 * x2, axis=0)
        coeff = (rstd * rstd * rstd / D) * dot

        dx_pass = m_pass * rstd - x * coeff
        tl.store(dk_in_ptr + k_base + cols, dx_pass.to(out_dtype), mask=pass_mask)
        dx1 = dn1 * w1_1 * rstd - x1 * coeff
        dx2 = dn2 * w1_2 * rstd - x2 * coeff
        tl.store(dk_in_ptr + k_base + h_cols, dx1.to(out_dtype))
        tl.store(dk_in_ptr + k_base + HALF + h_cols, dx2.to(out_dtype))


class _FusedQKNormPartialRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_and_gate: torch.Tensor,
        k_raw: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        B, S = q_and_gate.shape[0], q_and_gate.shape[1]
        rows = B * S
        rot_dim = cos.shape[-1]
        qg_c = q_and_gate.contiguous()
        k_c = k_raw.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()

        q_out = torch.empty((B, S, num_q_heads, head_dim), device=qg_c.device, dtype=qg_c.dtype)
        k_out = torch.empty((B, S, num_kv_heads, head_dim), device=k_c.device, dtype=k_c.dtype)
        gate_out = torch.empty((B, S, num_q_heads * head_dim), device=qg_c.device, dtype=qg_c.dtype)
        qrstd = torch.empty((rows, num_q_heads), device=qg_c.device, dtype=torch.float32)
        krstd = torch.empty((rows, num_kv_heads), device=k_c.device, dtype=torch.float32)

        _qk_norm_partial_rope_fwd_kernel[(rows, num_q_heads + num_kv_heads)](
            qg_c,
            k_c,
            q_weight,
            k_weight,
            cos_c,
            sin_c,
            q_out,
            k_out,
            gate_out,
            qrstd,
            krstd,
            S,
            HQ=num_q_heads,
            HK=num_kv_heads,
            D=head_dim,
            ROT=rot_dim,
            HALF=rot_dim // 2,
            eps=eps,
            num_warps=4,
        )
        ctx.save_for_backward(qg_c, k_c, q_weight, k_weight, cos_c, sin_c, qrstd, krstd)
        ctx.meta = (num_q_heads, num_kv_heads, head_dim, rot_dim)
        return q_out, k_out, gate_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor, dgate: torch.Tensor):
        qg_c, k_c, q_weight, k_weight, cos_c, sin_c, qrstd, krstd = ctx.saved_tensors
        num_q_heads, num_kv_heads, head_dim, rot_dim = ctx.meta
        rows = qg_c.shape[0] * qg_c.shape[1]
        dqg = torch.empty_like(qg_c)
        dk_in = torch.empty_like(k_c)
        _qk_norm_partial_rope_bwd_kernel[(rows, num_q_heads + num_kv_heads)](
            dq_out.contiguous(),
            dk_out.contiguous(),
            dgate.contiguous(),
            qg_c,
            k_c,
            q_weight,
            k_weight,
            cos_c,
            sin_c,
            qrstd,
            krstd,
            dqg,
            dk_in,
            HQ=num_q_heads,
            HK=num_kv_heads,
            D=head_dim,
            ROT=rot_dim,
            HALF=rot_dim // 2,
            num_warps=4,
        )
        # q_norm and k_norm weights are frozen in LoRA; if ever trainable, fall back is checked before calling.
        return dqg, dk_in, None, None, None, None, None, None, None, None


def fused_qk_norm_partial_rope(
    q_and_gate: torch.Tensor,
    k_raw: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedQKNormPartialRoPE.apply(
        q_and_gate, k_raw, q_weight, k_weight, cos, sin, eps, num_q_heads, num_kv_heads, head_dim
    )


# ---------------------------------------------------------------------------
# 4. Fused Attention Output Sigmoid Gate: y = x * sigmoid(gate)
# ---------------------------------------------------------------------------


@triton.jit
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(g)
    tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_mul_bwd_kernel(dy_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + off, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    dx = dy * s
    dg = dy * x * s * (1.0 - s)
    tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + off, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        g_c = gate.contiguous()
        y = torch.empty_like(g_c)
        n = g_c.numel()
        BLOCK = 1024
        _sigmoid_mul_fwd_kernel[(triton.cdiv(n, BLOCK),)](x_c, g_c, y, n, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(x_c, g_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n = g_c.numel()
        BLOCK = 1024
        _sigmoid_mul_bwd_kernel[(triton.cdiv(n, BLOCK),)](dy_c, x_c, g_c, dx, dg, n, BLOCK=BLOCK, num_warps=4)
        return dx, dg


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _FusedSigmoidMul.apply(x, gate)


# ---------------------------------------------------------------------------
# 5. Fast Frozen-Base + LoRA Linear (Zero FP32 Input Cast, Supports Packed Weights)
# ---------------------------------------------------------------------------


class _FrozenBaseLoRALinear(torch.autograd.Function):
    """Exact ``x @ W_base.T + scaling * (x @ A.T) @ B.T`` for frozen ``W_base`` and FP32/BF16 LoRA weights.

    Avoids PEFT's BF16 -> FP32 activation upcast copy by casting only the tiny rank-r ``A`` and ``B`` matrices
    to ``x.dtype``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        w_b = w_base if w_base.dtype == dtype else w_base.to(dtype)
        a_cast = lora_a if lora_a.dtype == dtype else lora_a.to(dtype)
        b_cast = lora_b if lora_b.dtype == dtype else lora_b.to(dtype)

        # Base GEMM + LoRA epilogue added in-place via addmm!
        out = torch.mm(x_2d, w_b.t())
        h = torch.mm(x_2d, a_cast.t())
        out.addmm_(h, b_cast.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x_2d, w_b, lora_a, lora_b, h)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_b.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w_b, lora_a, lora_b, h = ctx.saved_tensors
        scaling = ctx.scaling
        dy_2d = dy.reshape(-1, w_b.shape[0])
        dtype = dy_2d.dtype
        a_cast = lora_a if lora_a.dtype == dtype else lora_a.to(dtype)
        b_cast = lora_b if lora_b.dtype == dtype else lora_b.to(dtype)

        # Propagate upstream gradient into the low-rank bottleneck.
        dh = torch.mm(dy_2d, b_cast)
        if scaling != 1.0:
            dh.mul_(scaling)

        # Accumulate base and LoRA input gradients.
        dx = torch.mm(dy_2d, w_b)
        dx.addmm_(dh, a_cast)

        # dB = scaling * (dy.T @ h), dA = dh.T @ x
        d_lora_b = torch.mm(dy_2d.t(), h)
        if scaling != 1.0:
            d_lora_b.mul_(scaling)
        d_lora_b = d_lora_b.to(lora_b.dtype)
        d_lora_a = torch.mm(dh.t(), x_2d).to(lora_a.dtype)
        return dx.view(ctx.orig_shape), None, d_lora_a, d_lora_b, None


def frozen_base_lora_linear(
    x: torch.Tensor,
    w_base: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    return _FrozenBaseLoRALinear.apply(x, w_base, lora_a, lora_b, scaling)


class _PackedFrozenLinear(torch.autograd.Function):
    """Single-GEMM projection for a frozen packed base matrix ``W_packed [sum_out, in]``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_packed: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        w = w_packed if w_packed.dtype == x_2d.dtype else w_packed.to(x_2d.dtype)
        out = torch.mm(x_2d, w.t())
        ctx.save_for_backward(w)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (w,) = ctx.saved_tensors
        dy_2d = dy.reshape(-1, w.shape[0])
        dx = torch.mm(dy_2d, w)
        return dx.view(ctx.orig_shape), None


def packed_frozen_linear(x: torch.Tensor, w_packed: torch.Tensor) -> torch.Tensor:
    return _PackedFrozenLinear.apply(x, w_packed)


class _PackedFrozenWithLoRA(torch.autograd.Function):
    """Single fused autograd op for ``x @ W_packed.T`` + in-place LoRA epilogues on sibling output slices."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        offsets: tuple[int, ...],
        scales: tuple[float, ...],
        *ab,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        w = w_packed if w_packed.dtype == dtype else w_packed.to(dtype)
        out_2d = torch.mm(x_2d, w.t())

        k = len(scales)
        if k > 0:
            a_list = [ab[2 * i] for i in range(k)]
            b_list = [ab[2 * i + 1] for i in range(k)]
            a_cat = torch.cat([a if a.dtype == dtype else a.to(dtype) for a in a_list], dim=0)
            h_cat = torch.mm(x_2d, a_cat.t())
            ranks = [a.shape[0] for a in a_list]
            h_splits = h_cat.split(ranks, dim=-1)
            for i in range(k):
                s0, s1 = offsets[i], offsets[i + 1]
                b_cast = b_list[i] if b_list[i].dtype == dtype else b_list[i].to(dtype)
                out_2d[:, s0:s1].addmm_(h_splits[i], b_cast.t(), beta=1.0, alpha=scales[i])
            ctx.save_for_backward(x_2d, w, h_cat, *ab)
            ctx.ranks = ranks
        else:
            ctx.save_for_backward(w)
            ctx.ranks = ()
        ctx.offsets = offsets
        ctx.scales = scales
        ctx.orig_shape = orig_shape
        return out_2d.view(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        scales = ctx.scales
        k = len(scales)
        if k == 0:
            (w,) = saved
            dy_2d = dy.reshape(-1, w.shape[0])
            dx = torch.mm(dy_2d, w)
            return dx.view(ctx.orig_shape), None, None, None

        x_2d, w, h_cat = saved[0], saved[1], saved[2]
        ab = saved[3:]
        offsets, ranks = ctx.offsets, ctx.ranks
        dy_2d = dy.reshape(-1, w.shape[0])
        dtype = dy_2d.dtype
        h_splits = h_cat.split(ranks, dim=-1)

        dh_list = []
        ab_grads: list[torch.Tensor] = []
        a_casts = []
        for i in range(k):
            s0, s1 = offsets[i], offsets[i + 1]
            a_i, b_i = ab[2 * i], ab[2 * i + 1]
            dy_i = dy_2d[:, s0:s1]
            b_cast = b_i if b_i.dtype == dtype else b_i.to(dtype)
            a_cast = a_i if a_i.dtype == dtype else a_i.to(dtype)
            a_casts.append(a_cast)

            dh_i = torch.mm(dy_i, b_cast)
            if scales[i] != 1.0:
                dh_i.mul_(scales[i])
            dh_list.append(dh_i)

            db_i = torch.mm(dy_i.t(), h_splits[i])
            if scales[i] != 1.0:
                db_i.mul_(scales[i])
            da_i = torch.mm(dh_i.t(), x_2d)
            ab_grads.append(da_i.to(a_i.dtype))
            ab_grads.append(db_i.to(b_i.dtype))

        dx = None
        if ctx.needs_input_grad[0]:
            dh_cat = torch.cat(dh_list, dim=-1)
            a_cat = torch.cat(a_casts, dim=0)
            dx = torch.mm(dy_2d, w)
            dx.addmm_(dh_cat, a_cat)
            dx = dx.view(ctx.orig_shape)
        return dx, None, None, None, *ab_grads


def packed_frozen_with_lora(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    offsets: tuple[int, ...],
    scales: tuple[float, ...],
    ab: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    return _PackedFrozenWithLoRA.apply(x, w_packed, offsets, scales, *ab)


class _PackedFrozenWithLoRASplit(torch.autograd.Function):
    """Multi-output packed frozen projection + in-place LoRA epilogues.

    Returns split views directly from ``forward`` and accumulates ``dx`` per segment with ``addmm_`` in ``backward``,
    eliminating the full-width zero-fill, scatter-copy, and tensor-add nodes created by PyTorch's ``SliceBackward0``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_packed: torch.Tensor,
        split_sizes: tuple[int, ...],
        lora_seg_indices: tuple[int, ...],
        lora_scales: tuple[float, ...],
        *ab,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        w = w_packed if w_packed.dtype == dtype else w_packed.to(dtype)
        out_2d = torch.mm(x_2d, w.t())

        seg_offsets = [0]
        for sz in split_sizes:
            seg_offsets.append(seg_offsets[-1] + sz)

        k = len(lora_scales)
        if k > 0:
            a_list = [ab[2 * i] for i in range(k)]
            b_list = [ab[2 * i + 1] for i in range(k)]
            a_cat = torch.cat([a if a.dtype == dtype else a.to(dtype) for a in a_list], dim=0)
            h_cat = torch.mm(x_2d, a_cat.t())
            ranks = [a.shape[0] for a in a_list]
            h_splits = h_cat.split(ranks, dim=-1)
            for i in range(k):
                seg = lora_seg_indices[i]
                s0, s1 = seg_offsets[seg], seg_offsets[seg + 1]
                b_cast = b_list[i] if b_list[i].dtype == dtype else b_list[i].to(dtype)
                out_2d[:, s0:s1].addmm_(h_splits[i], b_cast.t(), beta=1.0, alpha=lora_scales[i])
            ctx.save_for_backward(x_2d, w, h_cat, *ab)
            ctx.ranks = ranks
        else:
            ctx.save_for_backward(w)
            ctx.ranks = ()

        ctx.split_sizes = split_sizes
        ctx.seg_offsets = tuple(seg_offsets)
        ctx.lora_seg_indices = lora_seg_indices
        ctx.lora_scales = lora_scales
        ctx.orig_shape = orig_shape
        return tuple(out_2d.view(*orig_shape[:-1], w.shape[0]).split(split_sizes, dim=-1))

    @staticmethod
    def backward(ctx, *dys: torch.Tensor):
        saved = ctx.saved_tensors
        split_sizes = ctx.split_sizes
        seg_offsets = ctx.seg_offsets
        lora_seg_indices = ctx.lora_seg_indices
        lora_scales = ctx.lora_scales
        k = len(lora_scales)

        if k == 0:
            (w,) = saved
            dx = None
            if ctx.needs_input_grad[0]:
                for j, dy_j in enumerate(dys):
                    if dy_j is None:
                        continue
                    dy_j_2d = dy_j.reshape(-1, split_sizes[j])
                    w_j = w[seg_offsets[j] : seg_offsets[j + 1]]
                    if dx is None:
                        dx = torch.mm(dy_j_2d, w_j)
                    else:
                        dx.addmm_(dy_j_2d, w_j)
                if dx is not None:
                    dx = dx.view(ctx.orig_shape)
            return dx, None, None, None, None

        x_2d, w, h_cat = saved[0], saved[1], saved[2]
        ab = saved[3:]
        ranks = ctx.ranks
        dtype = x_2d.dtype
        h_splits = h_cat.split(ranks, dim=-1)

        dy_2d_list = [dy_j.reshape(-1, split_sizes[j]) if dy_j is not None else None for j, dy_j in enumerate(dys)]

        dh_list = []
        ab_grads: list[torch.Tensor] = []
        a_casts = []
        for i in range(k):
            seg = lora_seg_indices[i]
            dy_i = dy_2d_list[seg]
            a_i, b_i = ab[2 * i], ab[2 * i + 1]
            if dy_i is None:
                ab_grads.append(torch.zeros_like(a_i))
                ab_grads.append(torch.zeros_like(b_i))
                continue
            b_cast = b_i if b_i.dtype == dtype else b_i.to(dtype)
            a_cast = a_i if a_i.dtype == dtype else a_i.to(dtype)
            a_casts.append(a_cast)

            dh_i = torch.mm(dy_i, b_cast)
            if lora_scales[i] != 1.0:
                dh_i.mul_(lora_scales[i])
            dh_list.append(dh_i)

            db_i = torch.mm(dy_i.t(), h_splits[i])
            if lora_scales[i] != 1.0:
                db_i.mul_(lora_scales[i])
            da_i = torch.mm(dh_i.t(), x_2d)
            ab_grads.append(da_i.to(a_i.dtype))
            ab_grads.append(db_i.to(b_i.dtype))

        dx = None
        if ctx.needs_input_grad[0]:
            for j, dy_j_2d in enumerate(dy_2d_list):
                if dy_j_2d is None:
                    continue
                w_j = w[seg_offsets[j] : seg_offsets[j + 1]]
                if dx is None:
                    dx = torch.mm(dy_j_2d, w_j)
                else:
                    dx.addmm_(dy_j_2d, w_j)
            if dh_list:
                dh_cat = torch.cat(dh_list, dim=-1)
                a_cat = torch.cat(a_casts, dim=0)
                if dx is None:
                    dx = torch.mm(dh_cat, a_cat)
                else:
                    dx.addmm_(dh_cat, a_cat)
            if dx is not None:
                dx = dx.view(ctx.orig_shape)
        return dx, None, None, None, None, *ab_grads


def packed_frozen_with_lora_split(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    split_sizes: tuple[int, ...],
    lora_seg_indices: tuple[int, ...],
    lora_scales: tuple[float, ...],
    ab: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    return _PackedFrozenWithLoRASplit.apply(x, w_packed, split_sizes, lora_seg_indices, lora_scales, *ab)


# ---------------------------------------------------------------------------
# 5b. Fused Strided-Gate RMSNorm * SiLU(z) for Qwen3.5 GDN output gating
# ---------------------------------------------------------------------------


@triton.jit
def _rms_norm_silu_gate_fwd_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    S,
    stride_zb,
    stride_zs,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute ``y = (w * rms_norm(x)) * silu(z)`` reading strided ``z`` with zero intermediate copies."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hg = tl.program_id(1)
    b = pid_t // S
    s = pid_t % S

    h_offs = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, D)
    offs = h_offs[:, None] * D + d_offs[None, :]

    x_base = x_ptr + pid_t * (H * D)
    z_base = z_ptr + b * stride_zb + s * stride_zs
    out_dtype = x_ptr.dtype.element_ty

    x = tl.load(x_base + offs).to(tl.float32)
    z = tl.load(z_base + offs).to(tl.float32)
    w = tl.load(w_ptr + d_offs).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    # Match Qwen3_5RMSNormGated: cast normalized x to input dtype before scaling by weight and silu(z).
    normed = (x * rstd[:, None]).to(out_dtype).to(tl.float32) * w[None, :]
    y = normed * (z * tl.sigmoid(z))

    tl.store(y_ptr + pid_t * (H * D) + offs, y.to(out_dtype))
    tl.store(rstd_ptr + pid_t * H + h_offs, rstd)


@triton.jit
def _rms_norm_silu_gate_bwd_kernel(
    dy_ptr,
    x_ptr,
    z_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dz_ptr,
    S,
    stride_zb,
    stride_zs,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact backward for ``y = (w * rms_norm(x)) * silu(z)`` producing contiguous ``dx`` and ``dz``."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hg = tl.program_id(1)
    b = pid_t // S
    s = pid_t % S

    h_offs = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, D)
    offs = h_offs[:, None] * D + d_offs[None, :]

    base = pid_t * (H * D)
    z_base = z_ptr + b * stride_zb + s * stride_zs
    out_dtype = x_ptr.dtype.element_ty

    dy = tl.load(dy_ptr + base + offs).to(tl.float32)
    x = tl.load(x_ptr + base + offs).to(tl.float32)
    z = tl.load(z_base + offs).to(tl.float32)
    w = tl.load(w_ptr + d_offs).to(tl.float32)
    rstd = tl.load(rstd_ptr + pid_t * H + h_offs)

    normed = (x * rstd[:, None]) * w[None, :]
    sig = tl.sigmoid(z)
    silu_z = z * sig
    dsilu_z = sig * (1.0 + z * (1.0 - sig))

    dz = dy * normed * dsilu_z
    m = dy * silu_z * w[None, :]
    coeff = (rstd * rstd * rstd / D) * tl.sum(m * x, axis=1)
    dx = rstd[:, None] * m - coeff[:, None] * x

    tl.store(dx_ptr + base + offs, dx.to(out_dtype))
    tl.store(dz_ptr + base + offs, dz.to(out_dtype))


class _FusedRMSNormSiLUGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        # x: [B, S, H, D] contiguous; z: [B, S, H * D] with stride(-1) == 1 (possibly strided along S).
        B, S, H, D = x.shape
        x_c = x.contiguous()
        z_s = z if z.stride(-1) == 1 else z.contiguous()
        w_c = weight.contiguous()
        y = torch.empty((B, S, H * D), device=x.device, dtype=x.dtype)
        rstd = torch.empty((B, S, H), device=x.device, dtype=torch.float32)
        block_h = 4 if H % 4 == 0 else 1
        grid = (B * S, H // block_h)
        _rms_norm_silu_gate_fwd_kernel[grid](
            x_c,
            z_s,
            w_c,
            y,
            rstd,
            S,
            z_s.stride(0),
            z_s.stride(1),
            eps,
            H=H,
            D=D,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, z_s, w_c, rstd)
        ctx.dims = (B, S, H, D, block_h)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, z_s, w_c, rstd = ctx.saved_tensors
        B, S, H, D, block_h = ctx.dims
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        dz = torch.empty((B, S, H * D), device=x_c.device, dtype=x_c.dtype)
        grid = (B * S, H // block_h)
        _rms_norm_silu_gate_bwd_kernel[grid](
            dy_c,
            x_c,
            z_s,
            w_c,
            rstd,
            dx,
            dz,
            S,
            z_s.stride(0),
            z_s.stride(1),
            H=H,
            D=D,
            BLOCK_H=block_h,
            num_warps=4,
        )
        dw = None
        if ctx.needs_input_grad[2]:
            dw = torch.zeros(D, device=x_c.device, dtype=torch.float32)
            x_2d = x_c.view(-1, D)
            z_2d = z_s.reshape(-1, D)
            dy_2d = dy_c.view(-1, D)
            r_1d = rstd.view(-1, 1)
            for start in range(0, x_2d.shape[0], 65536):
                stop = min(start + 65536, x_2d.shape[0])
                zf = z_2d[start:stop].float()
                dw += (
                    dy_2d[start:stop].float() * (zf * torch.sigmoid(zf)) * x_2d[start:stop].float() * r_1d[start:stop]
                ).sum(0)
            dw = dw.to(w_c.dtype)
        return dx, dz, dw, None


def fused_rms_norm_silu_gate(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _FusedRMSNormSiLUGate.apply(x, z, weight, eps)


# ---------------------------------------------------------------------------
# 6. No-Recompute Cached GDN Autograd Wrapper (Fused Gate + Beta + Saved h/w/v_new)
# ---------------------------------------------------------------------------


class _FastChunkGatedDeltaRule(torch.autograd.Function):
    """FLA chunk gated delta rule with fused gate/beta kernels and optional forward-state caching.

    When ``cache_states=True``, saves ``(h, w, v_new)`` from forward so backward completely skips both
    ``recompute_w_u_fwd`` and the second ``chunk_gated_delta_rule_fwd_h`` pass — exact bit-for-bit tensors
    with ~20-25% lower GDN runtime.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a_raw: torch.Tensor,
        b_raw: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        cache_states: bool,
    ) -> torch.Tensor:
        # FLA's fused_beta_sigmoid, fused_beta_sigmoid_bwd, and gdn_gate_bwd assume 1D/contiguous storage.
        # Materialize the tiny [B, S, H] gate slices contiguously before forward and backward use.
        a_c = a_raw.contiguous()
        b_c = b_raw.contiguous()
        q, q_rstd = l2norm_fwd(q)
        k, k_rstd = l2norm_fwd(k)
        beta = fused_beta_sigmoid(b_c, scale=1.0)
        g = gdn_gate_chunk_cumsum(
            g=a_c,
            A_log=A_log,
            chunk_size=64,
            scale=RCP_LN2,
            dt_bias=dt_bias,
            cu_seqlens=None,
            chunk_indices=None,
        )
        w, u, A = chunk_gated_delta_rule_fwd_intra(
            k=k, v=v, g=g, beta=beta, cu_seqlens=None, chunk_indices=None, chunk_size=64
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=None,
            chunk_indices=None,
            state_v_first=False,
            chunk_size=64,
        )
        o = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g,
            scale=scale,
            cu_seqlens=None,
            chunk_indices=None,
            state_v_first=False,
            chunk_size=64,
        )
        if cache_states:
            ctx.save_for_backward(q, q_rstd, k, k_rstd, v, g, b_c, beta, A, a_c, A_log, dt_bias, h, w, v_new)
        else:
            ctx.save_for_backward(q, q_rstd, k, k_rstd, v, g, b_c, beta, A, a_c, A_log, dt_bias)
        ctx.scale = scale
        ctx.cache_states = cache_states
        return o.to(q.dtype)

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        saved = ctx.saved_tensors
        q, q_rstd, k, k_rstd, v, g, b_raw, beta, A, a_raw, A_log, dt_bias = saved[:12]
        if ctx.cache_states:
            h, w, v_new = saved[12], saved[13], saved[14]
        else:
            w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g=g, cu_seqlens=None, chunk_indices=None)
            h, v_new, _ = chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u,
                g=g,
                initial_state=None,
                output_final_state=False,
                cu_seqlens=None,
                chunk_indices=None,
                state_v_first=False,
                chunk_size=64,
            )

        do_c = do.contiguous()
        dv = chunk_bwd_dv_local(
            q=q, k=k, g=g, do=do_c, scale=ctx.scale, cu_seqlens=None, chunk_indices=None, chunk_size=64
        )
        dh, _, dv = chunk_gated_delta_rule_bwd_dhu(
            q=q,
            k=k,
            w=w,
            g=g,
            h0=None,
            dht=None,
            do=do_c,
            dv=dv,
            scale=ctx.scale,
            cu_seqlens=None,
            chunk_indices=None,
            state_v_first=False,
            chunk_size=64,
        )
        # Dispatches straight to Halo's Hopper split-score Triton backward registered in gated_delta_backward.py!
        dq, dk, dw, dg = chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v_new,
            w=w,
            g=g,
            h=h,
            dv=dv,
            do=do_c,
            dh=dh,
            scale=ctx.scale,
            cu_seqlens=None,
            chunk_indices=None,
            state_v_first=False,
            chunk_size=64,
        )
        dk2, dv, db, dg2 = prepare_wy_repr_bwd(
            k=k, v=v, beta=beta, g=g, A=A, dw=dw, du=dv, cu_seqlens=None, chunk_indices=None
        )
        dk.add_(dk2)
        dg.add_(dg2)
        dg = chunk_local_cumsum(dg, chunk_size=64, reverse=True, cu_seqlens=None, chunk_indices=None)
        da, dA_log, ddt_bias = gdn_gate_bwd(g=a_raw, A_log=A_log, dt_bias=dt_bias, dyg=dg)
        dq = l2norm_bwd(q, q_rstd, dq)
        dk = l2norm_bwd(k, k_rstd, dk)
        db = fused_beta_sigmoid_bwd(b_raw, db, scale=1.0)
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            da.to(a_raw.dtype),
            db.to(b_raw.dtype),
            dA_log if ctx.needs_input_grad[5] else None,
            ddt_bias if ctx.needs_input_grad[6] else None,
            None,
            None,
        )


def fast_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    *,
    cache_states: bool = True,
) -> torch.Tensor:
    return _FastChunkGatedDeltaRule.apply(q, k, v, a_raw, b_raw, A_log, dt_bias, scale, cache_states)

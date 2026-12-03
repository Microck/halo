"""Frozen centered RMSNorm and residual junction in the Muse Glimmer text decoder."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rms(x, width, eps):
    return tl.rsqrt(tl.sum(x * x, 0) / width + eps)


@triton.jit
def _junction_fwd(
    X,
    R,
    W,
    V,
    Z,
    Y,
    S,
    T,
    width: tl.constexpr,
    eps: tl.constexpr,
    pre_eps: tl.constexpr,
    PRE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = row * width + cols
    mask = cols < width
    x = tl.load(X + idx, mask, 0).to(tl.float32)
    scale = 1.0 + tl.load(W + cols, mask, 0).to(tl.float32)
    s = _rms(x, width, eps)
    tl.store(S + row, s)
    # Both the norm and the residual add round to the activation dtype upstream.
    post = ((x * s) * scale).to(X.dtype.element_ty)
    residual = tl.load(R + idx, mask, 0)
    z = (residual.to(tl.float32) + post.to(tl.float32)).to(X.dtype.element_ty)
    tl.store(Z + idx, z, mask)
    if PRE:
        z32 = z.to(tl.float32)
        t = _rms(z32, width, pre_eps)
        pre_scale = 1.0 + tl.load(V + cols, mask, 0).to(tl.float32)
        tl.store(T + row, t)
        tl.store(Y + idx, (z32 * t) * pre_scale, mask)


@triton.jit
def _norm_dx(x, grad, scale, rstd, width):
    weighted = grad * scale
    dot = tl.sum(x * weighted, 0)
    return weighted * rstd - x * ((dot / width) * (rstd * rstd * rstd))


@triton.jit
def _junction_bwd(X, W, V, Z, S, T, DZ, DY, DX, DR, width: tl.constexpr, PRE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = row * width + cols
    mask = cols < width
    dz = tl.load(DZ + idx, mask, 0).to(tl.float32)
    if PRE:
        z = tl.load(Z + idx, mask, 0).to(tl.float32)
        dy = tl.load(DY + idx, mask, 0).to(tl.float32)
        pre_scale = 1.0 + tl.load(V + cols, mask, 0).to(tl.float32)
        contribution = _norm_dx(z, dy, pre_scale, tl.load(T + row), width).to(X.dtype.element_ty)
        dz = (dz + contribution.to(tl.float32)).to(X.dtype.element_ty).to(tl.float32)
        tl.store(DR + idx, dz, mask)
    x = tl.load(X + idx, mask, 0).to(tl.float32)
    scale = 1.0 + tl.load(W + cols, mask, 0).to(tl.float32)
    tl.store(DX + idx, _norm_dx(x, dz, scale, tl.load(S + row), width), mask)


class _NormResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps, pre_weight, pre_eps):
        width = x.shape[-1]
        rows = x.numel() // width
        summed = torch.empty_like(x, memory_format=torch.contiguous_format)
        s = x.new_empty(rows, dtype=torch.float32)
        pre = pre_weight is not None
        normalized, t = (torch.empty_like(summed), torch.empty_like(s)) if pre else (None, None)
        x = x.contiguous()
        _junction_fwd[(rows,)](
            x,
            residual.contiguous(),
            weight,
            pre_weight,
            summed,
            normalized,
            s,
            t,
            width,
            eps,
            pre_eps,
            pre,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, weight, pre_weight, summed if pre else None, s, t)
        return (summed, normalized) if pre else (summed,)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_sum, grad_normalized=None):
        x, weight, pre_weight, summed, s, t = ctx.saved_tensors
        width = x.shape[-1]
        pre = pre_weight is not None
        grad_sum = grad_sum.contiguous()
        dx = torch.empty_like(x)
        dr = torch.empty_like(x) if pre else grad_sum
        _junction_bwd[(s.numel(),)](
            x,
            weight,
            pre_weight,
            summed,
            s,
            t,
            grad_sum,
            grad_normalized.contiguous() if pre else None,
            dx,
            dr,
            width,
            pre,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
        return dx, dr, None, None, None, None


def norm_residual(x, residual, weight, eps, pre_weight=None, pre_eps=0.0):
    """Return the residual sum and, when requested, its pre-MLP normalization. The affine weights must be frozen."""
    return _NormResidual.apply(x, residual, weight, eps, pre_weight, pre_eps)


@triton.jit
def _row_norm(
    X,
    W,
    S,
    Y,
    DY,
    rows,
    width: tl.constexpr,
    eps: tl.constexpr,
    BACKWARD: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    idx = row[:, None] * width + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < width)
    x = tl.load(X + idx, mask, 0).to(tl.float32)
    if W is not None:
        scale = 1.0 + tl.load(W + col, col < width, 0).to(tl.float32)
    if BACKWARD:
        inv = tl.load(S + row, row < rows, 0)
        g = tl.load(DY + idx, mask, 0).to(tl.float32)
        if W is not None:
            g *= scale[None, :]
        dot = tl.sum(x * g, 1)
        out = g * inv[:, None] - x * ((dot / width) * inv * inv * inv)[:, None]
    else:
        inv = tl.rsqrt(tl.sum(x * x, 1) / width + eps)
        tl.store(S + row, inv, row < rows)
        out = x * inv[:, None]
        if W is not None:
            out *= scale[None, :]
    tl.store(Y + idx, out, mask)


class _RowNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        x = x.contiguous()
        width = x.shape[-1]
        rows = x.numel() // width
        # Narrow attention heads share a program to amortize the row reductions.
        tile = 16 if width <= 256 else 1
        ctx.grid = (triton.cdiv(rows, tile),)
        ctx.params = (rows, width, eps)
        ctx.tile = (tile, triton.next_power_of_2(width))
        inv = x.new_empty(rows, dtype=torch.float32)
        out = torch.empty_like(x)
        _row_norm[ctx.grid](x, weight, inv, out, None, *ctx.params, False, *ctx.tile, enable_fp_fusion=False)
        ctx.save_for_backward(x, weight, inv)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, inv = ctx.saved_tensors
        dx = torch.empty_like(x)
        _row_norm[ctx.grid](
            x, weight, inv, dx, grad.contiguous(), *ctx.params, True, *ctx.tile, enable_fp_fusion=False
        )
        return dx, None, None


def row_norm(x, eps, centered_weight=None):
    """Normalize the last dimension, optionally applying a frozen centered weight."""
    # The attention projections transpose sequence and heads. Work in physical
    # row order so neither direction needs a whole-activation layout copy.
    if x.ndim == 4 and not x.is_contiguous() and x.transpose(1, 2).is_contiguous():
        return _RowNorm.apply(x.transpose(1, 2), centered_weight, eps).transpose(1, 2)
    return _RowNorm.apply(x, centered_weight, eps)


@triton.jit
def _swiglu(G, U, Y, DY, DU, n, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + i, i < n, 0).to(tl.float32)
    u = tl.load(U + i, i < n, 0).to(tl.float32)
    s = tl.sigmoid(g)
    activated = (g * s).to(G.dtype.element_ty).to(tl.float32)
    if BACKWARD:
        grad = tl.load(DY + i, i < n, 0).to(tl.float32)
        # Match the activation-dtype gradient between stock mul and SiLU.
        dact = (grad * u).to(G.dtype.element_ty).to(tl.float32)
        out = dact * (s * (1.0 + g * (1.0 - s)))
        tl.store(DU + i, grad * activated, i < n)
    else:
        out = activated * u
    tl.store(Y + i, out, i < n)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        gate, up = gate.contiguous(), up.contiguous()
        out = torch.empty_like(gate)
        ctx.grid = (triton.cdiv(gate.numel(), 512),)
        _swiglu[ctx.grid](gate, up, out, None, None, gate.numel(), False, 512, enable_fp_fusion=False)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        _swiglu[ctx.grid](gate, up, dg, grad.contiguous(), du, gate.numel(), True, 512, enable_fp_fusion=False)
        return dg, du


def swiglu(gate, up):
    """Multiply SiLU(gate) by up with the projection dtype's intermediate rounding."""
    return _SwiGLU.apply(gate, up)

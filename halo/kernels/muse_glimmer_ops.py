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

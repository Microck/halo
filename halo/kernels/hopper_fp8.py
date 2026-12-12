"""Frozen-weight Hopper (SM90) FP8 GEMM kernels for BF16 LoRA fine-tuning.

On Hopper GPUs, ``torch._scaled_grouped_mm`` and ``torch._scaled_mm`` execute FP8 tensor-core GEMMs with
per-row activation scales and per-column weight scales. When an expert or linear weight is frozen
(``requires_grad=False``), pre-quantizing both forward (``W``) and backward (``W^T``) layouts once lets every
training step skip saving input activations for weight gradients and halve weight HBM reads at large batch/sequence
lengths, while keeping BF16 LoRA adapters and gradients untouched.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import is_hopper_gpu

# Opt-out escape hatch for debugging or parity bisection.
_HOPPER_FROZEN_FP8_ENABLED = env_flag("HALO_HOPPER_FROZEN_FP8", True)
# Fast FP8 tensor-core accumulation trades slight FP32 accumulation precision for ~5-10% extra GEMM speed;
# keep exact FP32 accumulation by default so 25-step loss parity stays well inside 0.1%.
_HOPPER_FP8_FAST_ACCUM = env_flag("HALO_HOPPER_FP8_FAST_ACCUM", False)

# Below this total routed-token row count, PyTorch's BF16 small-tile grouped GEMM is faster than FP8 + quant.
FROZEN_FP8_GROUPED_MM_MIN_ROWS = 5632
# Below this row or inner dimension, 2D BF16 cuBLAS beats FP8 + rowwise quant.
FROZEN_FP8_LINEAR_MIN_ROWS = 1024
FROZEN_FP8_LINEAR_MIN_K = 1024

_FP8_MAX = 448.0
_SCALE_EPS = 1e-12
_EXPERT_CACHE_ATTR = "_halo_hopper_fp8_expert_cache"
_LINEAR_CACHE_ATTR = "_halo_hopper_fp8_linear_cache"


def hopper_frozen_fp8_enabled() -> bool:
    """True when running on Hopper (SM90) with native scaled FP8 GEMMs and the env flag enabled."""
    return (
        _HOPPER_FROZEN_FP8_ENABLED
        and is_hopper_gpu()
        and hasattr(torch, "_scaled_grouped_mm")
        and hasattr(torch, "_scaled_mm")
    )


@triton.jit(do_not_specialize=["M"])
def _quant_rowwise_fp8_1pass_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    M,
    stride_xm,
    stride_ym,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass per-row dynamic absmax FP8 (e4m3fn) quantization for power-of-two or arbitrary K <= 8192."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    vals = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    q = tl.clamp(vals * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(y_ptr + row * stride_ym + cols, q, mask=mask)


def quant_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D CUDA BF16/FP16 tensor ``[M, K]`` rowwise to ``(float8_e4m3fn [M, K], float32 [M])``."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    rows, width = x.shape
    y = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((rows,), device=x.device, dtype=torch.float32)
    if rows == 0:
        return y, s
    block_k = triton.next_power_of_2(width)
    num_warps = 8 if block_k >= 2048 else 4
    _quant_rowwise_fp8_1pass_kernel[(rows,)](
        x, y, s, rows, x.stride(0), y.stride(0), K=width, BLOCK_K=block_k, num_warps=num_warps
    )
    return y, s


def quantize_expert_weight_pair(w_ekn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a frozen 3D expert bank ``[E, K, N]`` into column-major FP8 forward and backward layouts.

    ``torch._scaled_grouped_mm`` requires ``mat2`` to be ``[E, K, N]`` with unit stride along ``K`` (column-major
    inner matrix) and ``scale_b`` of shape ``[E, N]``.
    """
    with torch.no_grad():
        # Forward: [E, K, N] col-major (contiguous [E, N, K] transposed).
        w_enk = w_ekn.transpose(1, 2).contiguous()
        s_fwd = w_enk.abs().amax(dim=-1).float().clamp(min=_SCALE_EPS) / _FP8_MAX  # [E, N]
        w_fwd = (
            (w_enk.float() / s_fwd.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).transpose(1, 2)
        )
        # Backward: W^T is [E, N, K] col-major (contiguous [E, K, N] transposed).
        w_ekn_c = w_ekn.contiguous()
        s_bwd = w_ekn_c.abs().amax(dim=-1).float().clamp(min=_SCALE_EPS) / _FP8_MAX  # [E, K]
        w_bwd = (
            (w_ekn_c.float() / s_bwd.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).transpose(1, 2)
        )
    return w_fwd, s_fwd, w_bwd, s_bwd


def dequantize_expert_weight_bf16(w_fwd: torch.Tensor, s_fwd: torch.Tensor) -> torch.Tensor:
    """Reconstruct ``[E, K, N]`` BF16 expert weights from a quantized forward pair ``(w_fwd, s_fwd)``."""
    with torch.no_grad():
        return (w_fwd.transpose(1, 2).float() * s_fwd.unsqueeze(-1)).transpose(1, 2).to(torch.bfloat16).contiguous()


def dequantize_linear_weight_bf16(w_fwd: torch.Tensor, s_fwd: torch.Tensor) -> torch.Tensor:
    """Reconstruct ``[N, K]`` BF16 linear weights from a quantized forward pair ``(w_fwd, s_fwd)``."""
    with torch.no_grad():
        return (w_fwd.t().float() * s_fwd.t()).to(torch.bfloat16).contiguous()


def _get_cached_expert_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (weight.data_ptr(), weight._version)
    cached = getattr(weight, _EXPERT_CACHE_ATTR, None)
    if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
        return cached[2]
    packed = quantize_expert_weight_pair(weight.detach())
    setattr(weight, _EXPERT_CACHE_ATTR, (key[0], key[1], packed))
    return packed


def quantize_linear_weight_pair(w_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a frozen 2D linear weight ``[N, K]`` into column-major FP8 forward (``[K, N]``) and backward
    (``[N, K]``) layouts with ``[1, N]`` and ``[1, K]`` FP32 scales for ``torch._scaled_mm``."""
    with torch.no_grad():
        w_c = w_nk.contiguous()
        s_fwd_col = w_c.abs().amax(dim=-1, keepdim=True).float().clamp(min=_SCALE_EPS) / _FP8_MAX  # [N, 1]
        s_fwd = s_fwd_col.t().contiguous()  # [1, N]
        w_fwd = (w_c.float() / s_fwd_col).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).t()
        w_kn = w_nk.t().contiguous()
        s_bwd_col = w_kn.abs().amax(dim=-1, keepdim=True).float().clamp(min=_SCALE_EPS) / _FP8_MAX  # [K, 1]
        s_bwd = s_bwd_col.t().contiguous()  # [1, K]
        w_bwd = (w_kn.float() / s_bwd_col).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).t()
    return w_fwd, s_fwd, w_bwd, s_bwd


def _get_cached_linear_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (weight.data_ptr(), weight._version)
    cached = getattr(weight, _LINEAR_CACHE_ATTR, None)
    if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
        return cached[2]
    packed = quantize_linear_weight_pair(weight.detach())
    setattr(weight, _LINEAR_CACHE_ATTR, (key[0], key[1], packed))
    return packed


class _FrozenFP8GroupedMM(torch.autograd.Function):
    """Frozen-weight FP8 grouped GEMM: skips saving ``x`` because the base expert weight needs no gradient."""

    @staticmethod
    def forward(ctx, x, w_fwd, s_fwd, w_bwd, s_bwd, offs, use_fast_accum: bool):
        if offs is not None:
            offs = offs.to(torch.int32)
        if x.shape[0] == 0:
            ctx.save_for_backward(w_bwd, s_bwd, offs)
            ctx.use_fast_accum = use_fast_accum
            return torch.empty((0, w_fwd.shape[2]), device=x.device, dtype=x.dtype)
        xq, xs = quant_rowwise_fp8(x)
        out = torch._scaled_grouped_mm(
            xq, w_fwd, xs, s_fwd, offs=offs, out_dtype=x.dtype, use_fast_accum=use_fast_accum
        )
        ctx.save_for_backward(w_bwd, s_bwd, offs)
        ctx.use_fast_accum = use_fast_accum
        return out

    @staticmethod
    def backward(ctx, grad_out):
        w_bwd, s_bwd, offs = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        if grad_out.shape[0] == 0:
            return (
                torch.empty((0, w_bwd.shape[2]), device=grad_out.device, dtype=grad_out.dtype),
                None,
                None,
                None,
                None,
                None,
                None,
            )
        if any(s == 0 for s in grad_out.stride()):
            grad_out = grad_out.contiguous()
        gq, gs = quant_rowwise_fp8(grad_out)
        dx = torch._scaled_grouped_mm(
            gq, w_bwd, gs, s_bwd, offs=offs, out_dtype=grad_out.dtype, use_fast_accum=ctx.use_fast_accum
        )
        return dx, None, None, None, None, None, None


class _FrozenFP8Linear(torch.autograd.Function):
    """Frozen-weight FP8 2D linear projection: skips saving ``x`` because the base weight needs no gradient."""

    @staticmethod
    def forward(ctx, x, w_fwd, s_fwd, w_bwd, s_bwd, use_fast_accum: bool):
        in_shape = x.shape
        x2d = x.reshape(-1, in_shape[-1])
        xq, xs = quant_rowwise_fp8(x2d)
        out = torch._scaled_mm(xq, w_fwd, xs.unsqueeze(1), s_fwd, out_dtype=x.dtype, use_fast_accum=use_fast_accum)
        ctx.save_for_backward(w_bwd, s_bwd)
        ctx.in_shape = in_shape
        ctx.use_fast_accum = use_fast_accum
        return out.view(*in_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        w_bwd, s_bwd = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        gq, gs = quant_rowwise_fp8(g2d)
        dx = torch._scaled_mm(
            gq, w_bwd, gs.unsqueeze(1), s_bwd, out_dtype=grad_out.dtype, use_fast_accum=ctx.use_fast_accum
        )
        return dx.view(ctx.in_shape), None, None, None, None, None


def frozen_fp8_grouped_mm_packed(
    x: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    offs: torch.Tensor,
    *,
    use_fast_accum: bool | None = None,
) -> torch.Tensor:
    """Compute ``grouped_mm(x, weight, offs)`` via Hopper FP8 using a pre-quantized ``(w_fwd, s_fwd, w_bwd, s_bwd)``."""
    fast_acc = _HOPPER_FP8_FAST_ACCUM if use_fast_accum is None else use_fast_accum
    return _FrozenFP8GroupedMM.apply(x, *packed, offs, fast_acc)


def frozen_fp8_grouped_mm(
    x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, *, use_fast_accum: bool | None = None
) -> torch.Tensor:
    """Compute ``grouped_mm(x, weight, offs)`` via Hopper FP8 using lazily cached quantized weights."""
    return frozen_fp8_grouped_mm_packed(x, _get_cached_expert_fp8(weight), offs, use_fast_accum=use_fast_accum)


def frozen_fp8_linear_packed(
    x: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    use_fast_accum: bool | None = None,
) -> torch.Tensor:
    """Compute ``F.linear(x, weight)`` via Hopper FP8 using a pre-quantized ``(w_fwd, s_fwd, w_bwd, s_bwd)`` tuple."""
    fast_acc = _HOPPER_FP8_FAST_ACCUM if use_fast_accum is None else use_fast_accum
    return _FrozenFP8Linear.apply(x, *packed, fast_acc)


def frozen_fp8_linear(x: torch.Tensor, weight: torch.Tensor, *, use_fast_accum: bool | None = None) -> torch.Tensor:
    """Compute ``F.linear(x, weight)`` via Hopper FP8 using lazily cached quantized weights."""
    return frozen_fp8_linear_packed(x, _get_cached_linear_fp8(weight), use_fast_accum=use_fast_accum)


def warm_hopper_fp8_kernels(
    device: torch.device, dtype: torch.dtype, hidden: int, intermediate: int, num_experts: int
) -> None:
    """Pre-compile the rowwise FP8 Triton quantizers and Hopper CUTLASS FP8 grouped GEMMs before EP dispatch."""
    if not hopper_frozen_fp8_enabled() or device.type != "cuda" or dtype != torch.bfloat16:
        return
    # Warm every width seen in MoE forward/backward (hidden, intermediate, 2*intermediate).
    for width in dict.fromkeys((hidden, intermediate, 2 * intermediate)):
        quant_rowwise_fp8(torch.zeros((16, width), device=device, dtype=dtype))
    # Warm _scaled_grouped_mm for both gate_up and down shapes.
    rows = max(num_experts, 16)
    offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * (rows // num_experts)
    offs[-1] = rows
    for k_dim, n_dim in ((hidden, 2 * intermediate), (intermediate, hidden)):
        w_dummy = torch.zeros((num_experts, k_dim, n_dim), device=device, dtype=dtype)
        w_fwd, s_fwd, w_bwd, s_bwd = quantize_expert_weight_pair(w_dummy)
        x = torch.zeros((rows, k_dim), device=device, dtype=dtype, requires_grad=True)
        out = _FrozenFP8GroupedMM.apply(x, w_fwd, s_fwd, w_bwd, s_bwd, offs, _HOPPER_FP8_FAST_ACCUM)
        torch.autograd.grad(out.sum(), (x,))
        # Also warm 2D _scaled_mm used by frozen shared experts.
        lin_packed = quantize_linear_weight_pair(torch.zeros((n_dim, k_dim), device=device, dtype=dtype))
        xl = torch.zeros((16, k_dim), device=device, dtype=dtype, requires_grad=True)
        out_l = _FrozenFP8Linear.apply(xl, *lin_packed, _HOPPER_FP8_FAST_ACCUM)
        torch.autograd.grad(out_l.sum(), (xl,))

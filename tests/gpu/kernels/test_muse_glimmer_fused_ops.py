"""Muse Glimmer residual junctions against the stock forward and its autograd derivatives."""

import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm

from halo.kernels.muse_glimmer_ops import norm_residual, row_norm, swiglu
from tests.common.harness import gpu_test_main, record_check


def _norm(x, weight, eps):
    x32 = x.float()
    return ((x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)) * (1 + weight.float())).to(x.dtype)


def _check(dtype, width, second_norm):
    torch.manual_seed(42)
    x, residual, direct, upstream = [torch.randn(2, 5, width, device="cuda", dtype=dtype) for _ in range(4)]
    w, v = [torch.randn(width, device="cuda", dtype=dtype) / 4 for _ in range(2)]
    x.requires_grad_()
    residual.requires_grad_()
    ref = residual + _norm(x, w, 1e-5)
    reference = (ref, _norm(ref, v, 1e-6)) if second_norm else (ref,)
    actual = norm_residual(x, residual, w, 1e-5, v if second_norm else None, 1e-6)
    gradients = (direct, upstream) if second_norm else (direct,)
    for outputs in zip(actual, reference, strict=True):
        torch.testing.assert_close(*outputs, atol=1e-5 if dtype == torch.float32 else 0.016, rtol=2e-5)
    reference_grads = torch.autograd.grad(reference, (x, residual), gradients)
    computed_grads = torch.autograd.grad(actual, (x, residual), gradients)
    for got, expected in zip(computed_grads, reference_grads, strict=True):
        torch.testing.assert_close(got, expected, atol=2e-5 if dtype == torch.float32 else 0.032, rtol=2e-5)
        relative = torch.linalg.vector_norm((got - expected).float()) / torch.linalg.vector_norm(expected.float())
        assert relative < (5e-6 if dtype == torch.float32 else 0.001), relative


def _check_activation(dtype, kind, device="cuda"):
    torch.manual_seed(31)
    width = 128 if kind == "qk" else 6656
    x = torch.randn(2, 5, 3, width, device=device, dtype=dtype).requires_grad_()
    inputs = (x,)
    if kind == "qk":
        v = x.transpose(1, 2)
        out = row_norm(v, 1e-6)
        ref = MuseGlimmerRMSNorm(eps=1e-6, with_scale=False)(v)
    elif kind == "input":
        w = torch.randn(width, device=device, dtype=dtype) / 4
        out, ref = row_norm(x, 1e-6, w), _norm(x, w, 1e-6)
    else:
        up = torch.randn_like(x).requires_grad_()
        inputs = (x, up)
        out, ref = swiglu(x, up), torch.nn.functional.silu(x) * up
    grad = torch.randn_like(ref)
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=1e-5 if dtype == torch.float32 else 0.016)
    for got, expected in zip(
        torch.autograd.grad(out, inputs, grad), torch.autograd.grad(ref, inputs, grad), strict=True
    ):
        torch.testing.assert_close(got, expected, rtol=2e-5, atol=2e-5 if dtype == torch.float32 else 0.032)
        relative = torch.linalg.vector_norm((got - expected).float()) / torch.linalg.vector_norm(expected.float())
        assert relative < (5e-6 if dtype == torch.float32 else 0.001), relative


def _finite_steps():
    torch.manual_seed(17)
    x = torch.randn(4, 6656, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    residual = torch.randn_like(x)
    w = torch.zeros(x.shape[-1], device="cuda", dtype=x.dtype)
    for _ in range(25):
        gated = swiglu(row_norm(x, 1e-6, w), row_norm(x, 1e-6))
        summed, normalized = norm_residual(gated, residual, w, 1e-5, w, 1e-6)
        (grad,) = torch.autograd.grad((normalized.float().square().mean() + summed.float().mean()), x)
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
        with torch.no_grad():
            x.add_(grad, alpha=-0.1)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_fused_ops", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    for dtype in (torch.float32, torch.bfloat16):
        for kind in ("qk", "input", "swiglu"):
            record_check(checks, f"{dtype}/{kind}", lambda: _check_activation(dtype, kind))
        for width in (256, 6656):
            for second in (False, True):
                record_check(checks, f"{dtype}/{width}/{second}", lambda: _check(dtype, width, second))
    record_check(checks, "finite gradients for 25 updates", _finite_steps)
    return {"checks": checks}


if __name__ == "__main__":
    run()

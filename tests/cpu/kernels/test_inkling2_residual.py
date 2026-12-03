#!/usr/bin/env python
"""Inkling 2's fused residual kernels (``halo/kernels/inkling2_residual.py``) under Triton's interpreter in a fresh
process, forward and every input gradient against the eager forms in fp64: the block attention residual over no, one
and four finished blocks, one and four queries, a strided slice of a larger stack and a trained query; the message
gate's normed input and its tanh mix. ``tests/gpu/kernels/test_inkling2_residual.py`` holds the compiled kernels to the
eager forms' own error and times them."""

from tests.common.repo import probe_findings

_MARKER = "INKLING2_RESIDUAL_MISMATCHES:"
_PROBE = (
    f"MARKER = {_MARKER!r}\n"
    + """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.inkling2_residual import block_attention_residual, message_gate_input, message_gate_mix

EPS = 1e-6
findings = []
generator = torch.Generator().manual_seed(0)


def norm(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def residual(blocks, partial, query, scale):
    stacked = norm(torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).to(query.dtype))
    weights = (stacked @ query.T * scale).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def check(label, kernel, reference, inputs, tolerance):
    kernel_leaves = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    reference_leaves = [t.detach().double().requires_grad_(t.requires_grad) for t in inputs]
    out = kernel(*kernel_leaves)
    expected = reference(*reference_leaves)
    probe = torch.randn(expected.shape, dtype=torch.float64, generator=generator)
    (out.double() * probe).sum().backward()
    (expected * probe).sum().backward()
    pairs = [("out", out, expected)]
    for i, (k, r) in enumerate(zip(kernel_leaves, reference_leaves)):
        if k.requires_grad:
            pairs.append((f"grad {i}", k.grad, r.grad))
    for name, got, want in pairs:
        gap = ((got.double() - want).abs().max() / want.abs().max()).item()
        if not gap < tolerance:
            findings.append(f"{label} {name}: {gap:.2e}")


for blocks, queries, hidden, trains in ((0, 1, 40, False), (1, 1, 1000, False), (4, 4, 40, True)):
    stack = torch.randn(2, 5, blocks + 2, hidden, generator=generator)
    partial = torch.randn(2, 5, hidden, generator=generator) * 3
    query = torch.randn(queries, hidden, generator=generator).requires_grad_(trains)
    scale = hidden ** -0.5
    check(
        f"residual {blocks} blocks {queries} queries width {hidden}",
        lambda s, p, q: block_attention_residual(s[..., 2:, :], p, q, EPS, scale),
        lambda s, p, q: residual(s[..., 2:, :], p, q, scale),
        [stack.requires_grad_(), partial.requires_grad_(), query],
        1e-5,
    )

hidden_states = (torch.randn(1, 7, 1000, generator=generator) * 2).requires_grad_()
messages = torch.randn(1, 7, 4, 1000, generator=generator).requires_grad_()
check(
    "gate input",
    lambda h, m: message_gate_input(h, m[..., 1, :], EPS, torch.float32),
    lambda h, m: torch.cat([norm(h), norm(m[..., 1, :])], dim=-1),
    [hidden_states, messages],
    1e-5,
)
logits = [(torch.randn(1, 7, 1000, generator=generator) * 2).requires_grad_() for _ in range(2)]
check(
    "gate mix",
    lambda h, m, f, g: message_gate_mix(h, m[..., 2, :], f, g),
    lambda h, m, f, g: (1 - torch.tanh(f)) * h + torch.tanh(g) * m[..., 2, :],
    [hidden_states, messages, *logits],
    1e-5,
)
print(MARKER + "|".join(findings))
"""
)


def test_the_kernels_match_the_eager_forms_in_fp64():
    assert probe_findings(_PROBE, _MARKER) == []

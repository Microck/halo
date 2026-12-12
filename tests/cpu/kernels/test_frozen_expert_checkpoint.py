"""Check the real grouped expert projection, its replay count and the gradients reaching an adapter."""

from functools import partial

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels.grouped_mm import FrozenExpertCheckpoint, grouped_mm
from halo.models.gradient_checkpointing import scoped_checkpoint_func


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capacity", [0, 1, 3])
def test_checkpoint_expert_projections(dtype, capacity):
    torch.manual_seed(7)
    weights = [torch.nn.Parameter(torch.randn(4, 16, 16, dtype=dtype) / 4, requires_grad=False) for _ in range(3)]
    offs = torch.tensor([4, 4, 9, 13])
    tokens = torch.randn(13, 16, dtype=dtype, requires_grad=True)
    adapter = torch.randn(16, 16, dtype=dtype, requires_grad=True)
    bias = torch.randn(4, 16, dtype=dtype)
    ids = torch.repeat_interleave(torch.arange(4), offs.diff(prepend=offs.new_zeros(1)))

    def experts(x):
        hidden = x + x @ adapter
        gate, up = (grouped_mm(hidden, weight, offs=offs) + bias[ids] for weight in weights[:2])
        gate = gate.clamp(max=7)
        activated = (up.clamp(-7, 7) + 1) * (gate * torch.sigmoid(gate * 1.702))
        return grouped_mm(activated, weights[2], offs=offs) + bias[ids]

    def step(run):
        tokens.grad = adapter.grad = None
        # Both invocations are live until backward and have different inputs.
        out = run(experts, tokens) + run(experts, tokens * 0.3)
        out.float().square().mean().backward()
        assert tokens.grad is not None and adapter.grad is not None
        return out.detach(), tokens.grad, adapter.grad

    reference = step(scoped_checkpoint_func(partial(checkpoint, use_reentrant=True)))
    policy = FrozenExpertCheckpoint(capacity * tokens.nbytes)
    with torch.autograd.profiler.profile() as profile:
        actual = step(scoped_checkpoint_func(policy))
    for value, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    # Six forward products, six input gradients, and only the uncached forward recomputations.
    assert profile is not None and profile.function_events is not None
    assert sum(e.name == "aten::_grouped_mm" for e in profile.function_events) == 18 - capacity
    assert policy.available_bytes == capacity * tokens.nbytes


def test_shared_expert_replay_matches_dense_fp32_and_skips_kernel_warmup():
    torch.manual_seed(10)
    x = torch.randn(10, 16, requires_grad=True)
    frozen = torch.nn.Parameter(torch.randn(4, 16, 16) / 4, requires_grad=False)
    trained = torch.nn.Parameter(torch.randn(4, 16, 16) / 4)
    ids = torch.tensor([0, 0, 0, 1, 1, 1, 1, 3, 3, 3])
    offs = torch.bincount(ids).cumsum(0)

    def dense(value, bank):
        return torch.bmm(value[:, None, :], bank[ids]).squeeze(1)

    reference = dense(dense(x, frozen).tanh() + dense(x * 2, frozen), trained)
    expected = torch.autograd.grad(reference.sum(), (x, trained))
    policy = FrozenExpertCheckpoint(2 * x.nbytes)

    def block(value):
        if not torch.is_grad_enabled():
            # Halo warms the forward and backward kernels only on the first pass.
            with torch.enable_grad():
                probe = torch.zeros_like(value, requires_grad=True)
                torch.autograd.grad(grouped_mm(probe, frozen, offs=offs).sum(), probe)
        hidden = grouped_mm(value, frozen, offs=offs).tanh() + grouped_mm(value * 2, frozen, offs=offs)
        return grouped_mm(hidden, trained, offs=offs)

    out = policy(block, x)
    assert isinstance(out, torch.Tensor)
    assert policy.available_bytes == 0
    out.sum().backward()
    torch.testing.assert_close(out, reference)
    torch.testing.assert_close(x.grad, expected[0])
    torch.testing.assert_close(trained.grad, expected[1])
    assert policy.available_bytes == 2 * x.nbytes

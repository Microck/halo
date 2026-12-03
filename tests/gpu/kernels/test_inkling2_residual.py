#!/usr/bin/env python
"""Inkling 2's fused residual kernels (``halo/kernels/inkling2_residual.py``) against their eager forms and an fp64
reference, forward and backward:

- the block attention residual over zero to five finished blocks plus the partial one, one, three and four queries,
  bf16 finished blocks with an fp32 or bf16 partial block, a strided slice of a larger stack as Inkling-2-Mini's
  message read takes it, an odd width and a trained query;
- the message gate's normed input and its tanh mix, with the message a strided slice of the four messages;
- the tiny Inkling-2-Mini model in fp32 on CUDA (the kernels) against the same model on CPU (the matmul forms), logits
  and every gradient;
- at Inkling-2-Mini's width over 8,192 tokens, the kernels run forward and backward faster than the eager forms and
  peak no higher.

Each fp32 output and gradient sits within the eager form's own distance from fp64 (and an fp32-rounding floor); a bf16
gradient within one bf16 rounding of it."""

import time

import torch

from halo.kernels.inkling2_residual import block_attention_residual, message_gate_input, message_gate_mix
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
EPS = 1e-6
# fp32 kernels and the eager forms round differently; both sit within a few fp32 ulps of the peak from fp64.
FP32_FLOOR = 2e-6
BF16_FLOOR = 2**-8


def _eager_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def _eager_residual(block_states, partial, query, scale):
    """Transformers' block attention residual, as the family patch's matmul form computes it."""
    stacked = _eager_norm(torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).to(query.dtype))
    weights = (stacked @ query.T * scale).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _eager_gate_input(hidden, message, dtype):
    return torch.cat([_eager_norm(hidden), _eager_norm(message)], dim=-1).to(dtype)


def _eager_gate_mix(hidden, message, forget, gain):
    return (1 - torch.tanh(forget)) * hidden + torch.tanh(gain) * message


def _run(fn, inputs, probe):
    """Output and input gradients of ``fn`` on fresh leaves of ``inputs`` (those requiring grad), at ``inputs``' own
    dtypes or all in fp64."""
    leaves = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    out = fn(*leaves)
    (out.double() * probe).sum().backward()
    return out.detach(), [leaf.grad for leaf in leaves if leaf.requires_grad]


def _assert_within(name, kernel, eager, reference, bf16):
    """``kernel`` no further from ``reference`` (fp64) than ``eager`` is, up to a floor."""
    kernel_err, eager_err = max_abs_rel_err(kernel, reference), max_abs_rel_err(eager, reference)
    floor = BF16_FLOOR if bf16 else FP32_FLOOR
    assert kernel_err <= max(2 * eager_err, floor), (
        f"{name}: kernel {kernel_err:.2e} vs eager {eager_err:.2e} from fp64"
    )
    return kernel_err, eager_err


def _compare(label, kernel_fn, eager_fn, inputs, out_shape):
    generator = torch.Generator(device=DEV).manual_seed(len(label))
    probe = torch.randn(out_shape, device=DEV, dtype=torch.float64, generator=generator)
    kernel_out, kernel_grads = _run(kernel_fn, inputs, probe)
    eager_out, eager_grads = _run(eager_fn, inputs, probe)
    fp64_out, fp64_grads = _run(eager_fn, [t.double() for t in inputs], probe)
    worst = _assert_within(f"{label} out", kernel_out, eager_out, fp64_out, kernel_out.dtype == torch.bfloat16)
    for index, (kernel, eager, reference) in enumerate(zip(kernel_grads, eager_grads, fp64_grads, strict=True)):
        assert kernel.dtype == eager.dtype, f"{label} grad {index}: {kernel.dtype} vs eager {eager.dtype}"
        errs = _assert_within(f"{label} grad {index}", kernel, eager, reference, kernel.dtype == torch.bfloat16)
        worst = max(worst, errs)
    log(f"  {label}: worst kernel/eager error from fp64 {worst[0]:.1e} / {worst[1]:.1e}")


def check_block_residual_matches_eager() -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    cases = (
        # tokens, finished blocks, queries, hidden, partial dtype, query trains
        (333, 0, 1, 2304, torch.float32, False),
        (333, 1, 1, 2304, torch.float32, False),
        (333, 4, 1, 2304, torch.bfloat16, False),
        (129, 5, 3, 4608, torch.float32, False),
        (257, 2, 4, 2304, torch.bfloat16, True),
        (65, 3, 1, 1000, torch.float32, True),
    )
    for tokens, blocks, queries, hidden, partial_dtype, trains in cases:
        block_states = torch.randn(2, tokens, blocks, hidden, device=DEV, generator=generator).bfloat16()
        block_states.requires_grad_(blocks > 0)  # an empty stack has no gradient to compare
        partial = (torch.randn(2, tokens, hidden, device=DEV, generator=generator) * 3).to(partial_dtype)
        partial.requires_grad_()
        query = torch.randn(queries, hidden, device=DEV, generator=generator).requires_grad_(trains)
        scale = hidden**-0.5
        _compare(
            f"{blocks} blocks, {queries} queries, width {hidden}, {partial_dtype}, query trains {trains}",
            lambda b, p, q, scale=scale: block_attention_residual(b, p, q, EPS, scale),
            lambda b, p, q, scale=scale: _eager_residual(b, p, q, scale),
            [block_states, partial, query],
            (2, tokens, queries, hidden),
        )


def check_message_read_of_a_strided_slice() -> None:
    """Inkling-2-Mini reads its messages off a slice of the block stack past the pre-loop blocks."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    stack = torch.randn(1, 300, 4, 2304, device=DEV, generator=generator).bfloat16()
    partial = torch.randn(1, 300, 2304, device=DEV, generator=generator).bfloat16()
    query = torch.randn(4, 2304, device=DEV, generator=generator)

    def kernel(s, p, q):
        return block_attention_residual(s[..., 2:, :], p, q, EPS, 2304**-0.5)

    def eager(s, p, q):
        return _eager_residual(s[..., 2:, :], p, q, 2304**-0.5)

    inputs = [stack.requires_grad_(), partial.requires_grad_(), query]
    _compare("message read of a strided slice", kernel, eager, inputs, (1, 300, 4, 2304))


def check_message_gate_matches_eager() -> None:
    generator = torch.Generator(device=DEV).manual_seed(2)
    for tokens, hidden in ((333, 2304), (17, 1000)):
        hidden_states = (torch.randn(1, tokens, hidden, device=DEV, generator=generator) * 2).requires_grad_()
        messages = torch.randn(1, tokens, 4, hidden, device=DEV, generator=generator).requires_grad_()
        _compare(
            f"gate input, width {hidden}",
            lambda h, m: message_gate_input(h, m[..., 1, :], EPS, torch.bfloat16),
            lambda h, m: _eager_gate_input(h, m[..., 1, :], torch.bfloat16),
            [hidden_states, messages],
            (1, tokens, 2 * hidden),
        )
        _compare(
            f"gate input fp32, width {hidden}",
            lambda h, m: message_gate_input(h, m[..., 3, :], EPS, torch.float32),
            lambda h, m: _eager_gate_input(h, m[..., 3, :], torch.float32),
            [hidden_states, messages],
            (1, tokens, 2 * hidden),
        )
        forget = (torch.randn(1, tokens, hidden, device=DEV, generator=generator) * 2).requires_grad_()
        gain = (torch.randn(1, tokens, hidden, device=DEV, generator=generator) * 2).requires_grad_()
        _compare(
            f"gate mix, width {hidden}",
            lambda h, m, f, g: message_gate_mix(h, m[..., 2, :], f, g),
            lambda h, m, f, g: _eager_gate_mix(h, m[..., 2, :], f, g),
            [hidden_states, messages, forget, gain],
            (1, tokens, hidden),
        )


def check_tiny_mini_matches_cpu() -> None:
    """The patched tiny Inkling-2-Mini in fp32 with excited block queries and messages: CUDA (the kernels) against CPU
    (the matmul forms), both on the eager attention so only the residual paths differ in kind."""
    apply_inkling2_patches()
    # Exact fp32 matmuls on CUDA, as on CPU, so only the residual paths differ in kind.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).float()
    excite_messages(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("attention_input.query", "mlp_input.query", "final_input.query")):
                param.normal_()
    model.config._attn_implementation = "eager"
    input_ids = torch.randint(3, model.config.vocab_size, (2, 40), generator=torch.Generator().manual_seed(3))
    results = {}
    for device in ("cpu", DEV):
        model.to(device).zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids.to(device), use_cache=False).logits
        logits.float().square().mean().backward()
        grads = {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
        results[device] = (logits.detach().cpu(), grads)
    (cpu_logits, cpu_grads), (gpu_logits, gpu_grads) = results["cpu"], results[DEV]
    assert cpu_grads.keys() == gpu_grads.keys()
    logit_gap = max_abs_rel_err(gpu_logits, cpu_logits)
    grad_gaps = {name: max_abs_rel_err(gpu_grads[name], cpu_grads[name]) for name in cpu_grads}
    worst = max(grad_gaps, key=grad_gaps.get)
    log(f"  tiny Mini CUDA vs CPU: logits {logit_gap:.1e}, worst gradient {grad_gaps[worst]:.1e} ({worst})")
    assert logit_gap < 2e-4, f"logits differ by {logit_gap:.2e}"
    assert grad_gaps[worst] < 2e-4, f"{worst} gradient differs by {grad_gaps[worst]:.2e}"


def _time_and_peak(fn, reps: int = 5) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory_at_mini_width() -> None:
    """8,192 tokens at width 2304: a decoder layer's MLP input over four finished blocks, the message read (four
    queries over two states) and one message gate's two halves, forward and backward."""
    generator = torch.Generator(device=DEV).manual_seed(4)
    tokens, hidden, scale = 8192, 2304, 2304**-0.5

    def leaf(*shape, dtype=torch.float32):
        return torch.randn(*shape, device=DEV, dtype=dtype, generator=generator).requires_grad_()

    blocks, partial, query = leaf(1, tokens, 4, hidden, dtype=torch.bfloat16), leaf(1, tokens, hidden), leaf(1, hidden)
    msg_blocks = leaf(1, tokens, 1, hidden, dtype=torch.bfloat16)
    msg_partial = leaf(1, tokens, hidden, dtype=torch.bfloat16)
    msg_query = leaf(4, hidden)
    hidden_states, messages = leaf(1, tokens, hidden), leaf(1, tokens, 4, hidden)
    forget, gain = leaf(1, tokens, hidden), leaf(1, tokens, hidden)
    query.requires_grad_(False)
    msg_query.requires_grad_(False)
    cases = {
        "block residual": (
            lambda: block_attention_residual(blocks, partial, query, EPS, scale),
            lambda: _eager_residual(blocks, partial, query, scale),
        ),
        "message read": (
            lambda: block_attention_residual(msg_blocks, msg_partial, msg_query, EPS, scale),
            lambda: _eager_residual(msg_blocks, msg_partial, msg_query, scale),
        ),
        "gate input": (
            lambda: message_gate_input(hidden_states, messages[..., 0, :], EPS, torch.bfloat16),
            lambda: _eager_gate_input(hidden_states, messages[..., 0, :], torch.bfloat16),
        ),
        "gate mix": (
            lambda: message_gate_mix(hidden_states, messages[..., 0, :], forget, gain),
            lambda: _eager_gate_mix(hidden_states, messages[..., 0, :], forget, gain),
        ),
    }
    for name, (kernel, eager) in cases.items():
        timings = {}
        for side, fn in (("kernel", kernel), ("eager", eager)):
            timings[side] = _time_and_peak(lambda fn=fn: fn().float().square().mean().backward())
        log(
            f"  {name}, {tokens:,} tokens fwd+bwd: kernel {timings['kernel'][0]:.2f} ms / {timings['kernel'][1]:.2f} "
            f"GiB peak, eager {timings['eager'][0]:.2f} ms / {timings['eager'][1]:.2f} GiB peak"
        )
        assert timings["kernel"][0] < timings["eager"][0], f"{name}: the kernel is slower than eager"
        assert timings["kernel"][1] <= timings["eager"][1], f"{name}: the kernel peaks above eager"


@gpu_test_main(exact_world_size=1, prefix="inkling2_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "block_residual_matches_eager", check_block_residual_matches_eager)
    record_check(checks, "message_read_of_a_strided_slice", check_message_read_of_a_strided_slice)
    record_check(checks, "message_gate_matches_eager", check_message_gate_matches_eager)
    record_check(checks, "tiny_mini_matches_cpu", check_tiny_mini_matches_cpu)
    record_check(checks, "speed_and_memory_at_mini_width", check_speed_and_memory_at_mini_width)
    return {"checks": checks}


if __name__ == "__main__":
    run()

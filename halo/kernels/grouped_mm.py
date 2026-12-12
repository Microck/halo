"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

from collections import deque
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.checkpoint import checkpoint

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


_expert_frame: ContextVar[tuple["FrozenExpertCheckpoint", deque, bool] | None] = ContextVar(
    "expert_frame", default=None
)


class FrozenExpertCheckpoint:
    """Reentrant checkpoint for a single-device model with frozen expert banks and deterministic routing.

    Share one instance across decoder layers. Each checkpoint owns its outputs until recompute. The byte
    budget spans outstanding checkpoints. Only the original no-grad pass records GEMMs, so the grad-enabled
    kernel warmup inside the first forward never gets mistaken for routed tokens.
    """

    def __init__(self, max_bytes: int):
        self.available_bytes = max_bytes

    def __call__(self, function, *args, **kwargs):
        outputs = deque()

        def run(*inputs):
            replay = torch.is_grad_enabled()
            token = _expert_frame.set((self, outputs, replay))
            try:
                return function(*inputs)
            finally:
                _expert_frame.reset(token)

        return checkpoint(run, *args, use_reentrant=True, **kwargs)


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, cached):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return cached if cached is not None else F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    frame = _expert_frame.get()
    if frame is None or mat_b.requires_grad or not isinstance(mat_b, torch.nn.Parameter):
        return _GroupedMMFunction.apply(mat_a, mat_b, offs, None)

    policy, outputs, replay = frame
    if replay:
        weight, cached = outputs.popleft()
        if weight is not mat_b:
            raise RuntimeError("Frozen expert order changed during checkpoint recomputation")
        if cached is not None:
            policy.available_bytes += cached.nbytes
        return _GroupedMMFunction.apply(mat_a, mat_b, offs, cached)

    out = _GroupedMMFunction.apply(mat_a, mat_b, offs, None)
    if not torch.is_grad_enabled():
        cached = out if out.nbytes <= policy.available_bytes else None
        outputs.append((mat_b, cached))
        if cached is not None:
            policy.available_bytes -= cached.nbytes
    return out

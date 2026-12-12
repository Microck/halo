"""Full-step forward + backward CUDA Graph capture for Qwen3.5 training.

Eliminates the ~90-180 ms Python/CUDA dispatch floor on small-to-medium token budgets while preserving exact
PyTorch autograd semantics (including gradient accumulation, clip_grad_norm_, and fused AdamW).

Lifecycle per ``(batch, seq, has_denom_override, param_ptrs)`` key:
- Call 0: runs 3 side-stream ``torch.autograd.grad`` warmups (compiling Triton kernels and initializing cuBLAS/caches
  without binding default-stream ``AccumulateGrad`` nodes), captures ``(fwd_graph, bwd_graph)`` sharing one graph
  memory pool, and replays them for Call 0's forward and backward.
- Call >= 1: copies inputs into static buffers and replays ``fwd_graph`` / ``bwd_graph`` directly.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass
class _CapturedGraph:
    key: tuple
    static_ids: torch.Tensor
    static_labels: torch.Tensor
    static_denom: torch.Tensor | None
    static_loss: torch.Tensor
    static_grad_loss: torch.Tensor
    static_grads: tuple[torch.Tensor, ...]
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph


class _GraphedForwardBackward(torch.autograd.Function):
    """Autograd bridge that replays captured forward and backward CUDA graphs for all trainable parameters."""

    @staticmethod
    def forward(
        ctx,
        captured: _CapturedGraph,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        denom_tensor: torch.Tensor | None,
        clone_grads: bool,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        captured.static_ids.copy_(input_ids)
        captured.static_labels.copy_(labels)
        if captured.static_denom is not None and denom_tensor is not None:
            captured.static_denom.copy_(denom_tensor.reshape(()))
        captured.fwd_graph.replay()
        ctx.captured = captured
        ctx.clone_grads = clone_grads
        # Return a tiny 4-byte scalar clone so later replays cannot mutate a saved loss reference.
        return captured.static_loss.clone()

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        captured: _CapturedGraph = ctx.captured
        captured.static_grad_loss.copy_(grad_loss.to(captured.static_grad_loss.dtype))
        captured.bwd_graph.replay()
        grads = tuple(g.clone() for g in captured.static_grads) if ctx.clone_grads else captured.static_grads
        return (None, None, None, None, None, *grads)


class CudaGraphStepRunner:
    """Manages lazy warmup + CUDA Graph capture for a model's fast training forward+backward."""

    def __init__(self) -> None:
        self._warmed_key: tuple | None = None
        self._captured: _CapturedGraph | None = None
        self._disabled: bool = False

    def clear(self) -> None:
        self._captured = None
        self._warmed_key = None

    def run(
        self,
        run_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor],
        params: tuple[torch.Tensor, ...],
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        denom_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        if self._disabled or not params:
            return run_fn(input_ids, labels, denom_tensor)

        key = (
            tuple(input_ids.shape),
            tuple(labels.shape),
            denom_tensor is not None,
            tuple(p.data_ptr() for p in params),
        )

        # Fast path: replay already-captured graphs.
        if self._captured is not None and self._captured.key == key:
            clone_grads = any(p.grad is not None for p in params)
            return _GraphedForwardBackward.apply(self._captured, input_ids, labels, denom_tensor, clone_grads, *params)

        # Shape or parameter layout changed: drop any previous graph to release its memory pool.
        if self._captured is not None:
            self._captured = None
            torch.cuda.empty_cache()

        # Capture (fwd_graph, bwd_graph) on first call for this shape after side-stream warmup.
        # Capturing before the caller's first .backward() avoids default-stream AccumulateGrad binding.
        try:
            captured = self._capture(run_fn, params, input_ids, labels, denom_tensor, key)
        except Exception as exc:
            logger.warning(f"Qwen3.5 CUDA Graph capture failed ({type(exc).__name__}: {exc}); falling back to eager.")
            self._disabled = True
            self._captured = None
            torch.cuda.empty_cache()
            return run_fn(input_ids, labels, denom_tensor)

        self._captured = captured
        clone_grads = any(p.grad is not None for p in params)
        return _GraphedForwardBackward.apply(self._captured, input_ids, labels, denom_tensor, clone_grads, *params)

    @staticmethod
    def _capture(
        run_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor],
        params: tuple[torch.Tensor, ...],
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        denom_tensor: torch.Tensor | None,
        key: tuple,
    ) -> _CapturedGraph:
        device = input_ids.device
        static_ids = input_ids.detach().clone()
        static_labels = labels.detach().clone()
        static_denom = (
            denom_tensor.detach().to(device=device, dtype=torch.float32).reshape(()).clone()
            if denom_tensor is not None
            else None
        )
        static_grad_loss = torch.ones((), device=device, dtype=torch.float32)

        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))

        # 3 side-stream warmups using autograd.grad (never mutates params or creates AccumulateGrad nodes).
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    warm_loss = run_fn(static_ids, static_labels, static_denom)
                _ = torch.autograd.grad(warm_loss, params, grad_outputs=static_grad_loss, allow_unused=False)
                del warm_loss
        torch.cuda.current_stream(device).wait_stream(capture_stream)
        torch.cuda.synchronize(device)

        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()

        with torch.cuda.stream(capture_stream):
            with (
                torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                static_loss = run_fn(static_ids, static_labels, static_denom)
            with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream):
                static_grads = torch.autograd.grad(
                    static_loss,
                    params,
                    grad_outputs=static_grad_loss,
                    allow_unused=False,
                )

        torch.cuda.current_stream(device).wait_stream(capture_stream)
        torch.cuda.synchronize(device)

        return _CapturedGraph(
            key=key,
            static_ids=static_ids,
            static_labels=static_labels,
            static_denom=static_denom,
            static_loss=static_loss,
            static_grad_loss=static_grad_loss,
            static_grads=tuple(static_grads),
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
        )

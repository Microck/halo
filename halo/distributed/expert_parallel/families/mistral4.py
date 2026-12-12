"""EP layer for Mistral4 MoE: group-limited routing with a softmax score, no correction bias, router linear fast path,
fused frozen shared-expert GLU, and Hopper frozen-weight FP8 grouped GEMMs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine
from halo.kernels.hopper_fp8 import (
    FROZEN_FP8_GROUPED_MM_MIN_ROWS,
    FROZEN_FP8_LINEAR_MIN_K,
    FROZEN_FP8_LINEAR_MIN_ROWS,
    frozen_fp8_grouped_mm,
    frozen_fp8_linear_packed,
    hopper_frozen_fp8_enabled,
    quantize_linear_weight_pair,
    warm_hopper_fp8_kernels,
)
from halo.models.moe.family_specs import MISTRAL4


def _is_plain_frozen_linear(module: nn.Module | None) -> bool:
    return (
        isinstance(module, nn.Linear)
        and type(module).forward is nn.Linear.forward
        and module.bias is None
        and not module.weight.requires_grad
    )


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Compute bare router logits directly without running ``Mistral4TopkRouter.forward``'s discarded top-k."""
        return self._linear_router_logits(flat)

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def _get_fused_shared_cache(self, shared: nn.Module):
        """Lazily build and cache a fused ``[gate; up]`` weight (plus FP8 packs on Hopper) for frozen shared experts."""
        gate = getattr(shared, "gate_proj", None)
        up = getattr(shared, "up_proj", None)
        down = getattr(shared, "down_proj", None)
        if not (_is_plain_frozen_linear(gate) and _is_plain_frozen_linear(up) and _is_plain_frozen_linear(down)):
            return None
        if not gate.weight.is_cuda or gate.weight.dtype != torch.bfloat16:
            return None
        key = (
            gate.weight.data_ptr(),
            gate.weight._version,
            up.weight.data_ptr(),
            up.weight._version,
            down.weight.data_ptr(),
            down.weight._version,
        )
        cache = getattr(self, "_fused_shared_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        with torch.no_grad():
            gu_w = torch.cat([gate.weight.detach(), up.weight.detach()], dim=0).contiguous()
            down_w = down.weight.detach()
            if hopper_frozen_fp8_enabled() and gu_w.shape[1] >= FROZEN_FP8_LINEAR_MIN_K:
                gu_fp8 = quantize_linear_weight_pair(gu_w)
                down_fp8 = quantize_linear_weight_pair(down_w)
            else:
                gu_fp8 = down_fp8 = None
        entry = (gu_w, down_w, gu_fp8, down_fp8, GluCombine.silu())
        self._fused_shared_cache = (key, entry)
        return entry

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared = getattr(self, self._shared_expert_attr)
        entry = self._get_fused_shared_cache(shared)
        if entry is None or hidden_states.dtype != torch.bfloat16:
            return shared(hidden_states)
        gu_w, down_w, gu_fp8, down_fp8, silu_glu = entry
        rows = hidden_states.numel() // hidden_states.shape[-1]
        if gu_fp8 is not None and rows >= FROZEN_FP8_LINEAR_MIN_ROWS:
            gu = frozen_fp8_linear_packed(hidden_states, gu_fp8)
            act = silu_glu.packed(gu)
            return frozen_fp8_linear_packed(act, down_fp8)
        gu = F.linear(hidden_states, gu_w)
        act = silu_glu.packed(gu)
        return F.linear(act, down_w)

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Route frozen BF16 expert banks through Hopper FP8 ``_scaled_grouped_mm`` at compute-bound token counts."""
        param = getattr(self, weight_attr)
        if (
            self._lowp is None
            and not param.requires_grad
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and param.dtype == torch.bfloat16
            and x.shape[0] >= FROZEN_FP8_GROUPED_MM_MIN_ROWS
            and hopper_frozen_fp8_enabled()
        ):
            return frozen_fp8_grouped_mm(x, param, offs)
        return super()._expert_base_proj(x, weight_attr, offs, out_dtype)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        if self._lowp is None and hopper_frozen_fp8_enabled() and device.type == "cuda" and dtype == torch.bfloat16:
            warm_hopper_fp8_kernels(device, dtype, hidden, self._expert_intermediate_width(), self.experts_per_rank)

"""EP layer for Mistral4 MoE: group-limited routing with a softmax score, no correction bias, router linear fast path,
fused frozen shared-expert GLU, and Hopper frozen-weight FP8 grouped GEMMs with zero-duplication BF16 storage release."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine
from halo.kernels.hopper_fp8 import (
    FROZEN_FP8_GROUPED_MM_MIN_ROWS,
    FROZEN_FP8_LINEAR_MIN_K,
    FROZEN_FP8_LINEAR_MIN_ROWS,
    dequantize_expert_weight_bf16,
    dequantize_linear_weight_bf16,
    frozen_fp8_grouped_mm_packed,
    frozen_fp8_linear_packed,
    hopper_frozen_fp8_enabled,
    quantize_expert_weight_pair,
    quantize_linear_weight_pair,
    warm_hopper_fp8_kernels,
)
from halo.models.moe.family_specs import MISTRAL4

# Release redundant frozen BF16 GPU storage once Hopper FP8 forward+backward weights are cached,
# cutting static GPU memory by ~30 GiB/rank at EP8 so AutoEPCheckpointingCallback can disable GC at 4k/8k.
_RELEASE_FROZEN_BF16 = env_flag("HALO_HOPPER_FP8_RELEASE_BF16", True)


def _is_plain_frozen_linear(module: nn.Module | None) -> bool:
    return (
        isinstance(module, nn.Linear)
        and type(module).forward is nn.Linear.forward
        and module.bias is None
        and not module.weight.requires_grad
    )


def _restore_released_fp8_state_dict(module: EPMistral4MoELayer, destination, prefix, local_metadata):
    """Reconstruct dequantized BF16 weights into ``state_dict`` if frozen BF16 storage was released."""
    packs = getattr(module, "_fp8_expert_packs", None)
    if packs:
        for attr, (w_fwd, s_fwd, _w_bwd, _s_bwd) in packs.items():
            key = prefix + attr
            if key in destination and destination[key].untyped_storage().nbytes() == 0:
                destination[key] = dequantize_expert_weight_bf16(w_fwd, s_fwd)
    shared_cache = getattr(module, "_fused_shared_cache", None)
    if shared_cache is not None and shared_cache[2] is not None:
        gu_fp8, down_fp8 = shared_cache[2], shared_cache[3]
        shared_prefix = f"{prefix}{module._shared_expert_attr}."
        gate_k = shared_prefix + "gate_proj.weight"
        up_k = shared_prefix + "up_proj.weight"
        down_k = shared_prefix + "down_proj.weight"
        if gate_k in destination and destination[gate_k].untyped_storage().nbytes() == 0:
            gu_bf16 = dequantize_linear_weight_bf16(gu_fp8[0], gu_fp8[1])
            g_bf16, u_bf16 = gu_bf16.chunk(2, dim=0)
            destination[gate_k] = g_bf16.contiguous()
            destination[up_k] = u_bf16.contiguous()
        if down_k in destination and destination[down_k].untyped_storage().nbytes() == 0:
            destination[down_k] = dequantize_linear_weight_bf16(down_fp8[0], down_fp8[1])
    return destination


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._register_state_dict_hook(_restore_released_fp8_state_dict)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Compute bare router logits directly without running ``Mistral4TopkRouter.forward``'s discarded top-k."""
        return self._linear_router_logits(flat)

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def _get_fused_shared_cache(self, shared: nn.Module, rows: int):
        """Lazily build and cache a fused ``[gate; up]`` weight (plus FP8 packs on Hopper) for frozen shared experts."""
        cache = getattr(self, "_fused_shared_cache", None)
        if cache is not None:
            return cache
        gate = getattr(shared, "gate_proj", None)
        up = getattr(shared, "up_proj", None)
        down = getattr(shared, "down_proj", None)
        if not (_is_plain_frozen_linear(gate) and _is_plain_frozen_linear(up) and _is_plain_frozen_linear(down)):
            return None
        if not gate.weight.is_cuda or gate.weight.dtype != torch.bfloat16:
            return None
        if gate.weight.untyped_storage().nbytes() == 0:
            return None
        with torch.no_grad():
            gu_w = torch.cat([gate.weight.detach(), up.weight.detach()], dim=0).contiguous()
            down_w = down.weight.detach()
            use_fp8 = (
                hopper_frozen_fp8_enabled()
                and gu_w.shape[1] >= FROZEN_FP8_LINEAR_MIN_K
                and rows >= FROZEN_FP8_LINEAR_MIN_ROWS
            )
            if use_fp8:
                gu_fp8 = quantize_linear_weight_pair(gu_w)
                down_fp8 = quantize_linear_weight_pair(down_w)
                if self.ep_size > 1 and self.training and _RELEASE_FROZEN_BF16:
                    # Release redundant frozen BF16 storage now that FP8 packs serve forward & backward.
                    gu_w = None
                    down_w = None
                    gate.weight.data.untyped_storage().resize_(0)
                    up.weight.data.untyped_storage().resize_(0)
                    down.weight.data.untyped_storage().resize_(0)
            else:
                gu_fp8 = down_fp8 = None
        entry = (gu_w, down_w, gu_fp8, down_fp8, GluCombine.silu())
        self._fused_shared_cache = entry
        return entry

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared = getattr(self, self._shared_expert_attr)
        rows = hidden_states.numel() // hidden_states.shape[-1]
        entry = self._get_fused_shared_cache(shared, rows)
        if entry is None or hidden_states.dtype != torch.bfloat16:
            return shared(hidden_states)
        gu_w, down_w, gu_fp8, down_fp8, silu_glu = entry
        if gu_fp8 is not None and (gu_w is None or rows >= FROZEN_FP8_LINEAR_MIN_ROWS):
            gu = frozen_fp8_linear_packed(hidden_states, gu_fp8)
            act = silu_glu.packed(gu)
            return frozen_fp8_linear_packed(act, down_fp8)
        gu = F.linear(hidden_states, gu_w)
        act = silu_glu.packed(gu)
        return F.linear(act, down_w)

    def _get_or_build_expert_fp8(
        self, weight_attr: str, param: torch.nn.Parameter, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        packs = getattr(self, "_fp8_expert_packs", None)
        if packs is not None and weight_attr in packs:
            return packs[weight_attr]
        if (
            self._lowp is not None
            or param.requires_grad
            or not param.is_cuda
            or param.dtype != torch.bfloat16
            or rows < FROZEN_FP8_GROUPED_MM_MIN_ROWS
            or not hopper_frozen_fp8_enabled()
        ):
            return None
        packed = quantize_expert_weight_pair(param.detach())
        if packs is None:
            packs = {}
            self._fp8_expert_packs = packs
        packs[weight_attr] = packed
        if self.ep_size > 1 and self.training and _RELEASE_FROZEN_BF16:
            # Free the 27 GiB/rank duplicate frozen BF16 expert storage once FP8 fwd+bwd packs are resident.
            param.data.untyped_storage().resize_(0)
        return packed

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Route frozen BF16 expert banks through Hopper FP8 ``_scaled_grouped_mm`` at compute-bound token counts."""
        param = getattr(self, weight_attr)
        if x.is_cuda and x.dtype == torch.bfloat16:
            packed = self._get_or_build_expert_fp8(weight_attr, param, x.shape[0])
            if packed is not None:
                return frozen_fp8_grouped_mm_packed(x, packed, offs)
        return super()._expert_base_proj(x, weight_attr, offs, out_dtype)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        if self._lowp is None and hopper_frozen_fp8_enabled() and device.type == "cuda" and dtype == torch.bfloat16:
            warm_hopper_fp8_kernels(device, dtype, hidden, self._expert_intermediate_width(), self.experts_per_rank)

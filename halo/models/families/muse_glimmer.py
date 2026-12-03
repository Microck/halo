"""Use fused norm/residual junctions in single-device Muse Glimmer text layers with frozen norm weights."""

import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer
from transformers.utils.deprecation import deprecate_kwarg

from halo.kernels.muse_glimmer_ops import norm_residual


class _FusedGlimmerLayer(MuseGlimmerTextDecoderLayer):
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        post = self.post_attention_layernorm
        pre = self.pre_feedforward_layernorm
        final = self.post_feedforward_layernorm
        # The fused backward returns activation gradients. Full fine-tuning needs the norm weight gradients too.
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype not in (torch.float32, torch.bfloat16)
            or any(norm.weight.requires_grad for norm in (post, pre, final))
            or (torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.get_autocast_dtype("cuda"))
        ):
            return super().forward(hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs)
        attn, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        residual, normalized = norm_residual(attn, hidden_states, post.weight, post.eps, pre.weight, pre.eps)
        (out,) = norm_residual(self.mlp(normalized), residual, final.weight, final.eps)
        return out


def fuse_glimmer_decoder(model):
    """Keep the original parameter objects, projection paths and transformers' layer checkpoint wrapper."""
    for module in model.modules():
        if type(module) is MuseGlimmerTextDecoderLayer:
            module.__class__ = _FusedGlimmerLayer

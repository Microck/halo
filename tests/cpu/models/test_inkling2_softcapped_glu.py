"""Inkling 2's EP layers latch the fused softcapped SwiGLU at their module's own caps, on Small's block and on
Inkling-2-Mini's copy, and keep the module's forward when it computes another formula. The CPU combine is eager, so
these pin the wiring and the eager reference; ``tests/gpu/kernels/test_fused_glu.py`` pins the Triton kernels."""

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul, softcapped_silu_mul_eager
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.parallelism import single_process_ep_config

E, H, M, K = 8, 64, 32, 2
# Caps away from the release's 4 and 25, so a kernel that hardcoded those would show.
GATE_CAP, UP_CAP = 0.5, 0.3


def _small_block() -> Inkling2SparseMoeBlock:
    torch.manual_seed(0)
    config = Inkling2TextConfig(
        hidden_size=H,
        moe_intermediate_size=M,
        n_routed_experts=E,
        num_experts_per_tok=K,
        mlp_gate_softcap=GATE_CAP,
        mlp_up_softcap=UP_CAP,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
    )
    block = Inkling2SparseMoeBlock(config)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    block.gate.float()
    return block


def _mini_block() -> Inkling2LoopSparseMoeBlock:
    torch.manual_seed(0)
    caps = {"mlp_gate_softcap": GATE_CAP, "mlp_up_softcap": UP_CAP}
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, **caps})
    block = Inkling2LoopSparseMoeBlock(config)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    block.gate.float()
    return block


@pytest.mark.parametrize(
    ("layer_cls", "make_block"), [(EPInkling2MoELayer, _small_block), (EPInkling2LoopMoELayer, _mini_block)]
)
def test_the_layer_latches_the_softcapped_kernel_at_the_modules_caps(layer_cls, make_block):
    block = make_block()
    layer = layer_cls(block, single_process_ep_config(block.experts.num_experts))
    assert layer._fused_glu_mul == GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    assert layer._glu_combine_name() == ("softcapped_silu" if fused_glu.fused_glu_enabled() else "eager")


@pytest.mark.parametrize(
    ("layer_cls", "make_block"), [(EPInkling2MoELayer, _small_block), (EPInkling2LoopMoELayer, _mini_block)]
)
def test_the_packed_combine_is_the_modules_own_activation(layer_cls, make_block):
    block = make_block()
    layer = layer_cls(block, single_process_ep_config(block.experts.num_experts))
    width = block.experts.intermediate_dim
    gate_up = torch.randn(7, 2 * width, generator=torch.Generator().manual_seed(1)) * 3
    expected = block.experts.act_fn(*gate_up.chunk(2, dim=-1))
    assert torch.equal(layer._glu_combine_packed(gate_up), expected)


def test_the_eager_reference_is_bit_identical_to_upstream_in_every_dtype():
    """The probe compares bit for bit, so the reference keeps upstream's op order and its fp32 product."""
    act_fn = Inkling2SoftcappedSwiGLU(Inkling2TextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
    generator = torch.Generator().manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        gate, up = (torch.randn(33, 40, generator=generator).mul(30).to(dtype) for _ in range(2))
        expected = act_fn(gate, up)
        actual = softcapped_silu_mul_eager(gate, up, 4.0, 25.0)
        assert actual.dtype == expected.dtype == dtype
        assert torch.equal(actual, expected)


def test_the_resolver_keeps_a_module_computing_another_formula():
    """Other caps, or caps swapped between gate and up, compute another function: the latch stays eager."""
    act_fn = Inkling2SoftcappedSwiGLU(Inkling2TextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
    assert resolve_softcapped_glu_mul(act_fn, 4.0, 25.0) == GluCombine.softcapped_silu(4.0, 25.0)
    assert resolve_softcapped_glu_mul(act_fn, 25.0, 4.0) is None
    assert resolve_softcapped_glu_mul(act_fn, 4.0, 24.0) is None
    assert resolve_softcapped_glu_mul(lambda gate, up: torch.nn.functional.silu(gate) * up, 4.0, 25.0) is None
    assert resolve_softcapped_glu_mul("not-callable", 4.0, 25.0) is None


class _UncappedUpSwiGLU(Inkling2SoftcappedSwiGLU):
    """A formula the kernel does not compute: the gate softcapped, ``up`` left raw."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return (self.gate_softcap(gate.float()) * torch.sigmoid(gate.float()) * up.float()).to(gate.dtype)


def test_a_layer_whose_module_computes_another_formula_latches_its_forward():
    block = _small_block()
    block.experts.act_fn = _UncappedUpSwiGLU(Inkling2TextConfig(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP))
    layer = EPInkling2MoELayer(block, single_process_ep_config(E))
    assert not isinstance(layer._fused_glu_mul, GluCombine)
    gate, up = torch.randn(3, M) * 3, torch.randn(3, M) * 3
    torch.testing.assert_close(layer._glu_combine(gate, up), block.experts.act_fn(gate, up))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

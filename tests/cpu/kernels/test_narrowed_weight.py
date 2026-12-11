#!/usr/bin/env python
"""An fp32 expert weight narrowed to bf16 (``halo.kernels.narrowed_weight``): the cast's values and the cast's gradient
bit for bit, the gradient widened by one kernel launch on CUDA, the plain cast everywhere else, and every fp32 bank
of an EP layer narrowed through it in the warm-up that compiles the kernel."""

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.narrowed_weight import _widen_kernel, narrow_weight
from tests.common.grouped_gemm_layers import GEMM_FAMILIES, gemm_layer
from tests.common.repo import probe_findings

_MARKER = "NARROWED_WEIGHT_FINDINGS:"


def _findings(call: str) -> list[str]:
    """``call`` of the reference module in a fresh process, as ``TRITON_INTERPRET`` is read at kernel definition."""
    return probe_findings(
        f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common import widen_kernel_reference
print({_MARKER!r} + "|".join(widen_kernel_reference.{call}))
""",
        _MARKER,
    )


def test_the_widening_kernel_writes_what_the_converting_copy_writes():
    assert _findings("widen_mismatches()") == []


def test_a_narrowed_cuda_weight_takes_the_casts_gradient_through_one_launch():
    assert _findings("narrowed_gradient_mismatches()") == []


@pytest.mark.parametrize(
    ("weight_dtype", "dtype"),
    [(torch.float32, torch.bfloat16), (torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)],
)
def test_off_cuda_and_off_the_fp32_to_bf16_pair_the_cast_is_the_plain_one(weight_dtype, dtype):
    weight = torch.randn(2, 4, 6, generator=torch.Generator().manual_seed(0)).to(weight_dtype).requires_grad_()
    narrowed = narrow_weight(weight, dtype)
    assert torch.equal(narrowed, weight.to(dtype)) and narrowed.dtype == dtype
    assert type(narrowed.grad_fn).__name__ != "_NarrowedWeightBackward"


@pytest.mark.parametrize(
    ("weight_dtype", "dtype", "widens"),
    [
        (torch.float32, torch.bfloat16, True),
        (torch.float32, torch.float32, False),
        (torch.float32, torch.float16, False),
        (torch.bfloat16, torch.bfloat16, False),
    ],
)
def test_on_cuda_only_the_fp32_to_bf16_pair_leaves_the_plain_cast(weight_dtype, dtype, widens, monkeypatch):
    """A host tensor that reports CUDA: any other pair through the narrowing function would come back bf16."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    weight = torch.randn(2, 4, 6, generator=torch.Generator().manual_seed(0)).to(weight_dtype).requires_grad_()
    narrowed = narrow_weight(weight, dtype)
    assert torch.equal(narrowed, weight.to(dtype)) and narrowed.dtype == dtype
    assert (type(narrowed.grad_fn).__name__ == "_NarrowedWeightBackward") == widens


def test_a_gradient_of_any_size_and_alignment_runs_the_binary_the_warm_up_compiled():
    """Triton compiles per class of an integer argument (1, a multiple of 16, neither) and per 16-byte alignment of a
    pointer; a bank's size and its gradient's address follow the model and the allocator."""
    params = {param.name: param for param in _widen_kernel.params}
    assert params["n"].do_not_specialize
    assert params["src_ptr"].do_not_specialize_on_alignment and params["dst_ptr"].do_not_specialize_on_alignment


@pytest.mark.parametrize("family", sorted(GEMM_FAMILIES))
def test_the_expert_warm_up_narrows_every_fp32_bank_to_the_compute_dtype(family, monkeypatch):
    """The warm-up's backward is the kernel's first launch on CUDA, so it has to reach every bank the step narrows."""
    layer = gemm_layer(family, "ep2", "fp32_experts")
    banks = {id(param): name for name, param in layer._base_expert_named_params() if param.ndim == 3}
    assert banks and all(param.dtype == torch.float32 for _, param in layer._base_expert_named_params())
    narrowed, differentiated = [], set()

    def recording(weight, dtype):
        name = banks.get(id(weight))
        narrowed.append((name, weight.dtype, dtype))
        bank = narrow_weight(weight, dtype)
        bank.register_hook(lambda gradient: differentiated.add(name))
        return bank

    monkeypatch.setattr(compute, "narrow_weight", recording)
    layer._warm_expert_gemm(torch.device("cpu"), torch.bfloat16, layer.hidden_dim)
    assert {name for name, _, _ in narrowed} == set(banks.values()) == differentiated
    assert {(weight_dtype, dtype) for _, weight_dtype, dtype in narrowed} == {(torch.float32, torch.bfloat16)}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

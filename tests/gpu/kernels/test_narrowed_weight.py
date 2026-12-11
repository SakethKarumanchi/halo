#!/usr/bin/env python
"""A narrowed fp32 weight on CUDA: the widening kernel writes ``Tensor.float``'s bits for every one of the 65,536 bf16
values, subnormals included, at sizes around its block, and an expert layer's fp32 banks take the gradient the plain
cast gives them, bit for bit."""

import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.narrowed_weight import _BLOCK, _widened, narrow_weight
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive
from tests.common.harness import gpu_test_main, record_check


def _every_bf16_value() -> torch.Tensor:
    return torch.arange(-(2**15), 2**15, dtype=torch.int16, device="cuda").view(torch.bfloat16)


def _same_bits(got: torch.Tensor, want: torch.Tensor) -> bool:
    return got.dtype == want.dtype == torch.float32 and torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_every_bf16_value_widens_to_the_converting_copys_bits():
    values = _every_bf16_value()
    assert _same_bits(_widened(values), values.float())


def test_sizes_around_a_block_and_a_view_at_an_odd_offset():
    values = _every_bf16_value()
    for n in (1, _BLOCK - 1, _BLOCK, _BLOCK + 1, 3 * _BLOCK + 5):
        assert _same_bits(_widened(values[:n]), values[:n].float()), n
        assert _same_bits(_widened(values[3 : 3 + n]), values[3 : 3 + n].float()), n
    assert _widened(values[:0]).shape == (0,)


def test_a_strided_gradient_takes_the_converting_copy():
    strided = _every_bf16_value().view(256, 256).t()
    assert _same_bits(_widened(strided), strided.float())


def _bank_gradients(layer, narrow) -> list[torch.Tensor]:
    saved, compute.narrow_weight = compute.narrow_weight, narrow
    try:
        tokens, experts, weights, counts = routed_receive(layer, 3)
        generator = torch.Generator(device="cuda").manual_seed(0)
        tokens = torch.randn(tokens.shape, generator=generator, device="cuda").to(tokens.dtype)
        out = layer._compute_experts(tokens, experts, weights, tokens.dtype, recv_counts=counts)
        banks = [param for _, param in layer._base_expert_named_params() if param.ndim == 3]
        return list(torch.autograd.grad(out.float().pow(2).sum(), banks))
    finally:
        compute.narrow_weight = saved


def test_an_expert_layers_fp32_banks_take_the_plain_casts_gradient():
    layer = gemm_layer("qwen3_moe", "ep2", "fp32_experts", device="cuda")
    for got, want in zip(
        _bank_gradients(layer, narrow_weight), _bank_gradients(layer, lambda w, dtype: w.to(dtype)), strict=True
    ):
        assert want.abs().sum() > 0 and _same_bits(got, want)


@gpu_test_main(exact_world_size=1, prefix="narrowed_weight", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "every_bf16_value_widens_to_the_converting_copys_bits",
        test_every_bf16_value_widens_to_the_converting_copys_bits,
    )
    record_check(
        checks,
        "sizes_around_a_block_and_a_view_at_an_odd_offset",
        test_sizes_around_a_block_and_a_view_at_an_odd_offset,
    )
    record_check(
        checks, "a_strided_gradient_takes_the_converting_copy", test_a_strided_gradient_takes_the_converting_copy
    )
    record_check(
        checks,
        "an_expert_layers_fp32_banks_take_the_plain_casts_gradient",
        test_an_expert_layers_fp32_banks_take_the_plain_casts_gradient,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()

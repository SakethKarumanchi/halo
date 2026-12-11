#!/usr/bin/env python
"""Liger's RMSNorm on CUDA with the toolkit's rebuilt kernels: at row counts that are and are not 1 or a multiple of
16, the gradients are those of Liger's own kernels, bit for bit, and the backward kernel holds one compiled binary
after all of them where Liger's own compiles one per kind of count."""

import math

import torch
import triton
from liger_kernel.ops import rms_norm
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from triton.runtime.jit import JITFunction

from halo.model_loading.liger.row_counts import patch_rms_norm_row_counts
from tests.common.harness import gpu_test_main, record_check

SEED = 42
WIDTH = 1024


def _first_row_count(processors: int, rows_in_16s: bool, per_program_in_16s: bool) -> int:
    """The smallest count past two rows a program whose divisibility by 16, and its per-program count's, are these."""
    rows = 2 * processors + 1
    while (rows % 16 == 0) != rows_in_16s or (math.ceil(rows / processors) % 16 == 0) != per_program_in_16s:
        rows += 1
    return rows


def _row_counts() -> list[int]:
    """One count per binary Liger's own backward kernel compiles, the last two with one row a program and one row."""
    processors = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    pairings = ((False, False), (True, False), (False, True), (True, True))
    return [_first_row_count(processors, *pairing) for pairing in pairings] + [16, 1]


def _gradients(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(SEED + rows)
    norm = LigerRMSNorm(WIDTH).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(WIDTH, device="cuda", generator=generator))
    hidden = torch.randn(rows, WIDTH, device="cuda", generator=generator).to(torch.bfloat16).requires_grad_()
    probe = torch.randn(rows, WIDTH, device="cuda", generator=generator)
    (norm(hidden).float() * probe).sum().backward()
    return hidden.grad, norm.weight.grad


def _compiled_binaries(kernel: JITFunction) -> int:
    return sum(len(caches[0]) for caches in kernel.device_caches.values())


def _run_every_row_count() -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    gradients = [_gradients(rows) for rows in _row_counts()]
    return gradients, _compiled_binaries(rms_norm._rms_norm_backward_kernel)


def _ligers_own_kernels() -> None:
    for name, kernel in list(vars(rms_norm).items()):
        if isinstance(kernel, JITFunction):
            setattr(rms_norm, name, triton.jit(kernel.fn))


def test_the_rebuilt_kernels_give_ligers_gradients_in_one_binary():
    _ligers_own_kernels()
    own_gradients, own_binaries = _run_every_row_count()
    patch_rms_norm_row_counts()
    gradients, binaries = _run_every_row_count()
    assert own_binaries == len(_row_counts()), f"Liger's own backward kernel compiled {own_binaries} binaries"
    assert binaries == 1, f"the rebuilt backward kernel compiled {binaries} binaries"
    for rows, own, rebuilt in zip(_row_counts(), own_gradients, gradients, strict=True):
        for want, got in zip(own, rebuilt, strict=True):
            assert want.abs().sum() > 0 and torch.equal(got, want), rows


@gpu_test_main(exact_world_size=1, prefix="liger_rms_norm_row_counts", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "the_rebuilt_kernels_give_ligers_gradients_in_one_binary",
        test_the_rebuilt_kernels_give_ligers_gradients_in_one_binary,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()

"""Liger's RMSNorm kernels rebuilt so the row count of a launch selects no new Triton binary."""

from __future__ import annotations

import inspect

import triton
from liger_kernel.ops import rms_norm
from triton.runtime.interpreter import InterpretedFunction
from triton.runtime.jit import JITFunction

# Triton compiles a kernel anew for an integer argument that is 1 or a multiple of 16. These follow a batch's token
# count, so a step whose count is first one of those would compile, or load, a kernel inside its backward.
_ROW_COUNT_ARGUMENTS = ("n_rows", "rows_per_program")


def _row_counts(kernel) -> list[str]:
    parameters = inspect.signature(kernel.fn).parameters
    return [argument for argument in _ROW_COUNT_ARGUMENTS if argument in parameters]


def patch_rms_norm_row_counts() -> None:
    """Rebind each Triton kernel of ``liger_kernel.ops.rms_norm`` that takes a row count to one compiled for every
    count. Idempotent: a kernel already rebuilt keeps its compiled binaries. Raises when no kernel takes one, as the
    argument names then no longer match Liger's."""
    kernels = {
        name: kernel
        for name, kernel in vars(rms_norm).items()
        if isinstance(kernel, JITFunction | InterpretedFunction) and _row_counts(kernel)
    }
    if not kernels:
        raise RuntimeError(
            f"No Triton kernel of liger_kernel.ops.rms_norm takes any of {_ROW_COUNT_ARGUMENTS}, so the row count of a "
            f"launch may select a kernel no warm-up compiled. Update _ROW_COUNT_ARGUMENTS to Liger's argument names."
        )
    for name, kernel in kernels.items():
        counts = _row_counts(kernel)
        # The interpreter compiles nothing, so its kernels stay as they are.
        if isinstance(kernel, JITFunction) and not set(counts) <= set(kernel.do_not_specialize):
            setattr(rms_norm, name, triton.jit(do_not_specialize=counts)(kernel.fn))

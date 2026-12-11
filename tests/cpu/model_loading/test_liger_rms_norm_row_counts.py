"""Liger's RMSNorm kernels as the toolkit binds them: the row count of a launch selects no new Triton binary. Triton
specializes an integer argument that is 1 or a multiple of 16, and ``n_rows`` and ``rows_per_program`` follow a batch's
token count, so Liger's own kernels compile anew in the step whose count is first one of those."""

import inspect
import math

import pytest
import torch
import triton
import triton.language as tl
from liger_kernel.ops import rms_norm
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from triton.backends.compiler import BaseBackend
from triton.runtime.interpreter import InterpretedFunction
from triton.runtime.jit import JITFunction, create_function_from_signature

from halo.model_loading.liger.dispatch import sanitize_liger_config
from halo.model_loading.liger.row_counts import patch_rms_norm_row_counts

# A B200's streaming multiprocessors: Liger launches one program per processor over ``ceil(rows / processors)`` rows.
PROCESSORS = 148
# Token counts of four packed steps, the first with each pairing of a row count and a per-program count that is or is
# not a multiple of 16, then a batch below the processor count and a single row.
ROW_COUNTS = (3349, 3824, 4732, 4688, 16, 1)
# The kernels a launch's row count reaches; the row-wise forward takes none.
COUNTED_KERNELS = ("_rms_norm_backward_kernel", "_block_rms_norm_forward_kernel", "_block_rms_norm_backward_kernel")
WIDTH = 64


def _launch_arguments(kernel, rows: int) -> list:
    """One value per parameter of ``kernel``, as Liger's launch passes them for ``rows`` rows of ``WIDTH`` columns."""
    by_name = {
        "n_rows": rows,
        "rows_per_program": math.ceil(rows / PROCESSORS),
        "n_cols": WIDTH,
        "eps": 1e-6,
        "offset": 0.0,
        "X_dtype": tl.bfloat16,
        "casting_mode": 0,
        "elementwise_affine": True,
        "BLOCK_SIZE": WIDTH,
        "BLOCK_ROW": 16,
    }
    values = []
    for name in inspect.signature(kernel.fn).parameters:
        if name.endswith("_ptr"):
            values.append(torch.zeros(WIDTH, dtype=torch.float32))
        elif name.endswith("_row_stride"):
            values.append(WIDTH)
        else:
            values.append(by_name[name])
    return values


def _specializations(kernel) -> set[tuple]:
    """What Triton keys the compiled binary on for each of ``ROW_COUNTS``, from its own argument binder."""
    binder = create_function_from_signature(kernel.signature, kernel.params, BaseBackend)
    return {tuple(binder(*_launch_arguments(kernel, rows))[1]) for rows in ROW_COUNTS}


@pytest.fixture
def ligers_own_kernels(monkeypatch):
    """Every kernel as Liger decorates it, whatever an earlier test's Liger application rebound."""
    for name, kernel in list(vars(rms_norm).items()):
        if isinstance(kernel, JITFunction):
            monkeypatch.setattr(rms_norm, name, triton.jit(kernel.fn))


def test_the_backward_kernel_takes_in_one_binary_the_row_counts_ligers_own_compiles_one_each_for(ligers_own_kernels):
    """The first count is the control: once it is 1, Triton or Liger has fixed it and the rebuild can go."""
    own = len(_specializations(rms_norm._rms_norm_backward_kernel))
    patch_rms_norm_row_counts()
    assert (own, len(_specializations(rms_norm._rms_norm_backward_kernel))) == (len(ROW_COUNTS), 1)


@pytest.mark.parametrize("name", COUNTED_KERNELS)
def test_a_rebuilt_kernel_takes_every_row_count_in_one_binary(ligers_own_kernels, name):
    patch_rms_norm_row_counts()
    assert len(_specializations(getattr(rms_norm, name))) == 1


def test_both_liger_application_sites_rebuild_the_kernels(ligers_own_kernels):
    sanitize_liger_config({}, needs_ep_layers=False, model_config=CONFIG_MAPPING["qwen3"]())
    assert len(_specializations(rms_norm._rms_norm_backward_kernel)) == 1


def test_a_second_application_keeps_the_kernels_and_their_compiled_binaries(ligers_own_kernels):
    patch_rms_norm_row_counts()
    rebuilt = {name: getattr(rms_norm, name) for name in COUNTED_KERNELS}
    patch_rms_norm_row_counts()
    assert all(getattr(rms_norm, name) is kernel for name, kernel in rebuilt.items())


def test_the_rebuild_keeps_ligers_kernel_body(ligers_own_kernels):
    bodies = {name: getattr(rms_norm, name).fn for name in COUNTED_KERNELS}
    patch_rms_norm_row_counts()
    assert all(getattr(rms_norm, name).fn is body for name, body in bodies.items())


def test_an_interpreted_kernel_is_left_as_it_is(monkeypatch):
    """Under ``TRITON_INTERPRET=1`` nothing is compiled, and a rebuild would hand the interpreter a compiled kernel."""
    interpreted = {name: InterpretedFunction(getattr(rms_norm, name).fn) for name in COUNTED_KERNELS}
    for name, kernel in interpreted.items():
        monkeypatch.setattr(rms_norm, name, kernel)
    patch_rms_norm_row_counts()
    assert all(getattr(rms_norm, name) is kernel for name, kernel in interpreted.items())


def test_renamed_row_counts_raise_and_name_the_remedy(monkeypatch):
    for name in COUNTED_KERNELS:
        monkeypatch.delattr(rms_norm, name)
    with pytest.raises(RuntimeError, match="_ROW_COUNT_ARGUMENTS"):
        patch_rms_norm_row_counts()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

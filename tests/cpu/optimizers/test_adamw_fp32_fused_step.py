#!/usr/bin/env python
"""AdamWBF16's fp32 parameters (``fp32_experts``, ``fp32_router``) step through its fused kernel, without the bf16
rounding: the eager fp32 step's update, the clip scale and the skip flag inside the pass, launches of one dtype, and
``HALO_ADAMW_FP32_FUSED=0`` or a gradient the kernel cannot address keeping the eager step. Each check runs the kernel
under Triton's interpreter in a fresh process, since ``TRITON_INTERPRET`` is read at kernel definition."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "FP32_STEP_FINDINGS:"


def _findings(call: str) -> list[str]:
    return probe_findings(
        f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common import adamw_fp32_reference
print({_MARKER!r} + "|".join(adamw_fp32_reference.{call}))
""",
        _MARKER,
    )


@pytest.mark.parametrize("skipped", [None, 7], ids=["every step", "step 7 skipped"])
def test_the_fused_step_tracks_the_eager_fp32_step(skipped):
    assert _findings(f"eager_step_mismatches({skipped})") == []


def test_the_fused_step_lands_inside_the_fp32_roundoff_of_the_float64_update():
    assert _findings("float64_mismatches()") == []


def test_a_skipped_step_leaves_every_fp32_tensor_as_it_was():
    assert _findings("skipped_step_mismatches()") == []


def test_the_deferred_clip_scale_steps_as_gradients_scaled_in_place_and_writes_no_gradient():
    """``defer_grad_scale`` promises the step clip-then-step would take, bit for bit."""
    assert _findings("deferred_scale_mismatches()") == []


def test_each_tensor_steps_as_it_would_alone():
    """Sharing a launch moves no tensor's update."""
    assert _findings("shared_launch_mismatches()") == []


def test_fp32_tensors_launch_among_their_dtype_and_the_switch_or_an_unaddressable_gradient_keeps_the_eager_step():
    assert _findings("routing_mismatches()") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

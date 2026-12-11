#!/usr/bin/env python
"""AdamWBF16's fp32 parameters (``fp32_experts``, ``fp32_router``) step through one pass of PyTorch's fused AdamW per
group and device, in place of the eager fp32 update: the same update within the eager step's own distance from stock
fused AdamW, the deferred clip scale applied as ``grad.mul_``, a skipped step leaving every tensor untouched, and
``HALO_ADAMW_FP32_FUSED=0`` restoring the eager path."""

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.device_step_skip import adamw_bf16_builder, device_skip_mismatches
from tests.common.float64_optimizer_reference import BETAS, adamw_float64

# fp32 tensors around the fused kernel's 65,536-element chunk and its four-wide vector loads, a one-element tensor, an
# expert bank's layout, and a bf16 parameter beside them that keeps the Triton path.
_FP32_SHAPES = ((4, 16, 24), (4, 24, 16), (65537,), (1,), (7, 3))
_ALL = tuple(range(len(_FP32_SHAPES)))
_STEPS = 20
_CLIP = 0.7
# Twice the eager fp32 step's own distance from stock fused AdamW over these 20 steps on the base (3.6e-7 absolute in
# a parameter or moment); the fused step is measured at the same 3.6e-7 from the eager one.
_TOL = {"rtol": 0, "atol": 7.2e-7}


def _build(*, fused: bool, monkeypatch, picks: tuple[int, ...] = _ALL):
    """The fp32 tensors ``picks`` names and the bf16 one, each in the group, and with the start, its index gives it:
    even indices decayed, odd ones undecayed on their own betas."""
    monkeypatch.setenv("HALO_ADAMW_FP32_FUSED", "1" if fused else "0")
    indices = (*picks, len(_FP32_SHAPES))
    params = [
        nn.Parameter(
            torch.randn(
                _FP32_SHAPES[i] if i < len(_FP32_SHAPES) else (40, 24), generator=torch.Generator().manual_seed(i)
            )
        )
        for i in indices
    ]
    params[-1] = nn.Parameter(params[-1].detach().bfloat16())
    groups = [
        {
            "params": [p for i, p in zip(indices, params, strict=True) if i % 2 == parity],
            "param_names": [f"p{i}" for i in indices if i % 2 == parity],
            **options,
        }
        for parity, options in ((0, {"weight_decay": 0.1}), (1, {"weight_decay": 0.0, "betas": (0.8, 0.99)}))
    ]
    return indices, params, AdamWBF16(groups, lr=1e-2, use_triton=False)


def _set_grads(indices, params, step: int) -> None:
    for i, p in zip(indices, params, strict=True):
        p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(1000 * step + i)).to(p.dtype)


def _snapshot(params, optimizer) -> list[torch.Tensor]:
    return [
        t.detach().clone()
        for p in params
        for t in (p, optimizer.state[p]["exp_avg"], optimizer.state[p]["exp_avg_sq"])
        if p.dtype == torch.float32
    ]


def _trajectory(*, fused: bool, monkeypatch, skipped: int | None = None, picks: tuple[int, ...] = _ALL):
    indices, params, optimizer = _build(fused=fused, monkeypatch=monkeypatch, picks=picks)
    states = []
    for step in range(1, _STEPS + 1):
        _set_grads(indices, params, step)
        optimizer.defer_grad_scale(torch.tensor(_CLIP))
        optimizer.skip_next_step_if(torch.tensor(step == skipped))
        optimizer.step()
        states.append(_snapshot(params, optimizer))
    return states


@pytest.mark.parametrize("skipped", [None, 7], ids=["every step", "step 7 skipped"])
def test_the_fused_step_tracks_the_eager_fp32_step(skipped, monkeypatch):
    fused = _trajectory(fused=True, monkeypatch=monkeypatch, skipped=skipped)
    eager = _trajectory(fused=False, monkeypatch=monkeypatch, skipped=skipped)
    for step, (a, b) in enumerate(zip(fused, eager, strict=True), start=1):
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, **_TOL, msg=lambda m, step=step: f"step {step}: {m}")
    assert any(not torch.equal(x, y) for x, y in zip(fused[0], fused[-1], strict=True)), "the parameters never moved"


@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_in_float64_the_fused_step_lands_inside_the_fp32_roundoff_of_the_exact_update(step, weight_decay, monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_FP32_FUSED", "1")
    generator = torch.Generator().manual_seed(step)
    state = {
        "p": torch.randn(4099, generator=generator) * 0.05,
        "grad": torch.randn(4099, generator=generator) * 1e-3,
        "exp_avg": torch.randn(4099, generator=generator) * 1e-3 * (step > 1),
        "exp_avg_sq": torch.rand(4099, generator=generator) * 1e-6 * (step > 1),
    }
    p = nn.Parameter(state["p"].clone())
    p.grad = state["grad"].clone()
    optimizer = AdamWBF16([{"params": [p], "param_names": ["w"], "weight_decay": weight_decay}], lr=1e-3, betas=BETAS)
    optimizer.state[p] = {
        "step": step - 1,
        "exp_avg": state["exp_avg"].clone(),
        "exp_avg_sq": state["exp_avg_sq"].clone(),
    }
    optimizer.step()
    reference = adamw_float64(state, step=step, lr=1e-3, eps=1e-8, weight_decay=weight_decay)
    out = {"p": p.detach(), "exp_avg": optimizer.state[p]["exp_avg"], "exp_avg_sq": optimizer.state[p]["exp_avg_sq"]}
    for name, (value, slack) in reference.items():
        miss = (out[name].double() - value).abs() > slack
        assert not miss.any(), f"{name}: {int(miss.sum())} elements outside the fp32 roundoff of the float64 update"


def test_a_skipped_step_leaves_every_fp32_tensor_as_it_was(monkeypatch):
    indices, params, optimizer = _build(fused=True, monkeypatch=monkeypatch)
    _set_grads(indices, params, 1)
    optimizer.step()
    before = _snapshot(params, optimizer)
    _set_grads(indices, params, 2)
    optimizer.defer_grad_scale(torch.tensor(_CLIP))
    optimizer.skip_next_step_if(torch.tensor(True))
    optimizer.step()
    for x, y in zip(_snapshot(params, optimizer), before, strict=True):
        assert torch.equal(x, y) and torch.equal(x.signbit(), y.signbit())


def test_the_fused_step_keeps_the_device_skip_contract(monkeypatch):
    """Non-finite steps under the flag write nothing and settle as untaken; finite ones step as unflagged."""
    monkeypatch.setenv("HALO_ADAMW_FP32_FUSED", "1")
    assert device_skip_mismatches(adamw_bf16_builder("cpu"), adamw_bf16_builder("cpu")) == []


def test_the_deferred_clip_scale_steps_as_gradients_scaled_in_place(monkeypatch):
    """``defer_grad_scale`` promises the step clip-then-step would take, bit for bit."""
    deferred = _trajectory(fused=True, monkeypatch=monkeypatch)
    indices, params, optimizer = _build(fused=True, monkeypatch=monkeypatch)
    for step in range(1, _STEPS + 1):
        _set_grads(indices, params, step)
        for p in params:
            p.grad.mul_(torch.tensor(_CLIP))
        optimizer.skip_next_step_if(torch.tensor(False))
        optimizer.step()
        assert all(torch.equal(x, y) for x, y in zip(_snapshot(params, optimizer), deferred[step - 1], strict=True))


def test_each_tensor_steps_as_it_would_alone(monkeypatch):
    """Sharing a launch moves no tensor's update."""
    together = _trajectory(fused=True, monkeypatch=monkeypatch)[-1]
    for index in range(len(_FP32_SHAPES)):
        alone = _trajectory(fused=True, monkeypatch=monkeypatch, picks=(index,))[-1]
        assert all(torch.equal(x, y) for x, y in zip(alone, together[3 * index : 3 * index + 3], strict=True))


@pytest.mark.parametrize("fused", [True, False])
def test_one_fused_launch_per_group_and_the_switch_restores_the_eager_path(fused, monkeypatch):
    indices, params, optimizer = _build(fused=fused, monkeypatch=monkeypatch)
    calls = []
    stock = torch._fused_adamw_
    monkeypatch.setattr(
        torch, "_fused_adamw_", lambda tensors, *a, **k: calls.append(len(tensors)) or stock(tensors, *a, **k)
    )
    _set_grads(indices, params, 1)
    optimizer.step()
    fp32_per_group = sorted(sum(p.dtype == torch.float32 for p in group["params"]) for group in optimizer.param_groups)
    assert sorted(calls) == (fp32_per_group if fused else [])


def test_a_gradient_the_fused_kernel_cannot_take_keeps_the_eager_step(monkeypatch):
    """A gradient whose strides differ from its parameter's, or whose dtype does, steps through the eager path."""
    steps = {}
    for fused in (True, False):
        monkeypatch.setenv("HALO_ADAMW_FP32_FUSED", "1" if fused else "0")
        generator = torch.Generator().manual_seed(0)
        strided, mixed = (
            nn.Parameter(torch.randn(6, 8, generator=generator)),
            nn.Parameter(torch.randn(5, generator=generator)),
        )
        strided.grad = torch.randn(8, 6, generator=generator).t()
        mixed.grad_dtype = None
        mixed.grad = torch.randn(5, generator=generator).bfloat16()
        optimizer = AdamWBF16([{"params": [strided, mixed], "param_names": ["s", "m"]}], lr=1e-2)
        optimizer.step()
        steps[fused] = (strided.detach().clone(), mixed.detach().clone())
    assert all(torch.equal(x, y) for x, y in zip(steps[True], steps[False], strict=True))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

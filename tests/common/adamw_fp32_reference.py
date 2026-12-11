"""AdamWBF16's fused step over fp32 parameters against its eager fp32 step and the float64 update, on CPU tensors:
imported only by a process that set ``TRITON_INTERPRET=1`` before Triton, since the kernel reads it at definition."""

import contextlib
import os

import torch
import torch.nn as nn
from torch import Tensor

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import _MAX_TENSORS_PER_LAUNCH, AdamWBF16, _launch_fused, _launch_tables
from tests.common.float64_optimizer_reference import BETAS, adamw_float64

# fp32 tensors around the kernel's 1,024-element block and its 16-block program, a one-element tensor, an expert
# bank's layout, and a bf16 parameter beside them that keeps its rounded step.
FP32_SHAPES = ((4, 16, 24), (4, 24, 16), (16 * 1024 + 1,), (1,), (7, 3), (1024,))
_ALL = tuple(range(len(FP32_SHAPES)))
STEPS = 20
CLIP = 0.7
# Twice the eager fp32 step's own distance from stock fused AdamW over these 20 steps on the base (3.6e-7 absolute in
# a parameter or moment).
TOLERANCE = 7.2e-7


def _launch_host_tables(updates, grad_scale, skip) -> None:
    """``_fused_adam_bf16_step`` less its pinned copy of the tables to a device."""
    _launch_fused(updates, *_launch_tables(updates), grad_scale, skip, _MAX_TENSORS_PER_LAUNCH)


@contextlib.contextmanager
def cuda_step_on_host(launches: list[list[torch.dtype]] | None = None):
    """Inside, ``AdamWBF16.step`` takes its CUDA path over CPU tensors: every tensor reports ``is_cuda`` and a launch
    holds up to the cap. ``launches`` collects each launch's parameter dtypes."""

    def launch(updates, grad_scale, skip) -> None:
        if launches is not None:
            launches.append([update.tensors[0].dtype for update in updates])
        _launch_host_tables(updates, grad_scale, skip)

    saved = adamw_bf16._fused_adam_bf16_step, adamw_bf16._tensors_per_launch
    adamw_bf16._fused_adam_bf16_step, adamw_bf16._tensors_per_launch = launch, lambda device: _MAX_TENSORS_PER_LAUNCH
    torch.Tensor.is_cuda = property(lambda self: True)
    try:
        yield
    finally:
        del torch.Tensor.is_cuda
        adamw_bf16._fused_adam_bf16_step, adamw_bf16._tensors_per_launch = saved


def _build(picks: tuple[int, ...] = _ALL):
    """The fp32 tensors ``picks`` names and the bf16 one, each in the group, and with the start, its index gives it:
    even indices decayed, odd ones undecayed on their own betas."""
    indices = (*picks, len(FP32_SHAPES))
    params = [
        nn.Parameter(
            torch.randn(
                FP32_SHAPES[i] if i < len(FP32_SHAPES) else (40, 24), generator=torch.Generator().manual_seed(i)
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
    return indices, params, AdamWBF16(groups, lr=1e-2)


def _set_grads(indices, params, step: int) -> None:
    for i, p in zip(indices, params, strict=True):
        p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(1000 * step + i)).to(p.dtype)


def _snapshot(params, optimizer) -> list[Tensor]:
    return [
        t.detach().clone()
        for p in params
        for t in (p, optimizer.state[p]["exp_avg"], optimizer.state[p]["exp_avg_sq"])
        if p.dtype == torch.float32
    ]


def _trajectory(
    *, fused: bool, skipped: int | None = None, picks: tuple[int, ...] = _ALL, prescaled: bool = False
) -> list[list[Tensor]]:
    """Each step's fp32 parameters and moments. ``prescaled`` clips the gradients in place before the step instead
    of deferring the scale to it."""
    indices, params, optimizer = _build(picks)
    states = []
    for step in range(1, STEPS + 1):
        _set_grads(indices, params, step)
        if prescaled:
            for p in params:
                p.grad.mul_(torch.tensor(CLIP))
        else:
            optimizer.defer_grad_scale(torch.tensor(CLIP))
        optimizer.skip_next_step_if(torch.tensor(step == skipped))
        with cuda_step_on_host() if fused else contextlib.nullcontext():
            optimizer.step()
        states.append(_snapshot(params, optimizer))
    return states


def _same_bits(a: Tensor, b: Tensor) -> bool:
    return torch.equal(a, b) and torch.equal(a.signbit(), b.signbit())


def eager_step_mismatches(skipped: int | None) -> list[str]:
    """Steps whose fused fp32 tensors leave the eager step's by more than :data:`TOLERANCE`, and a trajectory that
    never moved."""
    fused, eager = _trajectory(fused=True, skipped=skipped), _trajectory(fused=False, skipped=skipped)
    found = []
    for step, (a, b) in enumerate(zip(fused, eager, strict=True), start=1):
        worst = max(float((x.double() - y.double()).abs().max()) for x, y in zip(a, b, strict=True))
        if not worst <= TOLERANCE:
            found.append(f"step {step}: {worst:.3e} from the eager step")
    if all(torch.equal(x, y) for x, y in zip(fused[0], fused[-1], strict=True)):
        found.append("the parameters never moved")
    return found


def float64_mismatches() -> list[str]:
    """Fused steps landing outside the fp32 roundoff of the float64 update, from zero and from warm moments."""
    found = []
    for step in (1, 3):
        for weight_decay in (0.0, 0.1):
            generator = torch.Generator().manual_seed(step)
            state = {
                "p": torch.randn(4099, generator=generator) * 0.05,
                "grad": torch.randn(4099, generator=generator) * 1e-3,
                "exp_avg": torch.randn(4099, generator=generator) * 1e-3 * (step > 1),
                "exp_avg_sq": torch.rand(4099, generator=generator) * 1e-6 * (step > 1),
            }
            p = nn.Parameter(state["p"].clone())
            p.grad = state["grad"].clone()
            group = {"params": [p], "param_names": ["w"], "weight_decay": weight_decay}
            optimizer = AdamWBF16([group], lr=1e-3, betas=BETAS)
            moments = {"exp_avg": state["exp_avg"].clone(), "exp_avg_sq": state["exp_avg_sq"].clone()}
            optimizer.state[p] = {"step": step - 1, **moments}
            with cuda_step_on_host():
                optimizer.step()
            reference = adamw_float64(state, step=step, lr=1e-3, eps=1e-8, weight_decay=weight_decay)
            out = {"p": p.detach(), **moments}
            for name, (value, slack) in reference.items():
                miss = (out[name].double() - value).abs() > slack
                if miss.any():
                    found.append(f"step {step}, decay {weight_decay}: {int(miss.sum())} of {name} off the update")
    return found


def skipped_step_mismatches() -> list[str]:
    """fp32 tensors a step under a set skip flag, with a clip scale deferred, wrote."""
    indices, params, optimizer = _build()
    _set_grads(indices, params, 1)
    with cuda_step_on_host():
        optimizer.step()
    before = _snapshot(params, optimizer)
    _set_grads(indices, params, 2)
    optimizer.defer_grad_scale(torch.tensor(CLIP))
    optimizer.skip_next_step_if(torch.tensor(True))
    with cuda_step_on_host():
        optimizer.step()
    after = _snapshot(params, optimizer)
    return [
        f"tensor {i} was written" for i, (x, y) in enumerate(zip(after, before, strict=True)) if not _same_bits(x, y)
    ]


def deferred_scale_mismatches() -> list[str]:
    """Steps whose deferred clip scale lands off the step over gradients clipped in place, and a step that wrote
    the scaled gradient back."""
    deferred, in_place = _trajectory(fused=True), _trajectory(fused=True, prescaled=True)
    found = [
        f"step {step}"
        for step, (a, b) in enumerate(zip(deferred, in_place, strict=True), start=1)
        if not all(_same_bits(x, y) for x, y in zip(a, b, strict=True))
    ]
    indices, params, optimizer = _build()
    _set_grads(indices, params, 1)
    grads = [p.grad.clone() for p in params]
    optimizer.defer_grad_scale(torch.tensor(CLIP))
    with cuda_step_on_host():
        optimizer.step()
    if not all(torch.equal(p.grad, grad) for p, grad in zip(params, grads, strict=True)):
        found.append("the step wrote a gradient")
    return found


def shared_launch_mismatches() -> list[str]:
    """fp32 tensors whose update in a shared launch differs from the launch that steps them alone."""
    together = _trajectory(fused=True)[-1]
    found = []
    for index in range(len(FP32_SHAPES)):
        alone = _trajectory(fused=True, picks=(index,))[-1]
        if not all(_same_bits(x, y) for x, y in zip(alone, together[3 * index : 3 * index + 3], strict=True)):
            found.append(f"tensor {index} {FP32_SHAPES[index]}")
    return found


def _launched_dtypes(optimizer, indices, params) -> list[list[torch.dtype]]:
    launches: list[list[torch.dtype]] = []
    _set_grads(indices, params, 1)
    with cuda_step_on_host(launches):
        optimizer.step()
    return launches


def routing_mismatches() -> list[str]:
    """What departs from: every fp32 parameter in one launch that holds fp32 parameters only;
    ``HALO_ADAMW_FP32_FUSED=0`` and a gradient the kernel cannot address (strided, or not fp32) keeping the eager fp32
    step, bit for bit."""
    found = []
    indices, params, optimizer = _build()
    launches = _launched_dtypes(optimizer, indices, params)
    if sum(launch.count(torch.float32) for launch in launches) != len(FP32_SHAPES):
        found.append(f"{len(FP32_SHAPES)} fp32 parameters, launched {launches}")
    if any(len(set(launch)) != 1 for launch in launches):
        found.append(f"a launch mixes dtypes: {launches}")

    os.environ["HALO_ADAMW_FP32_FUSED"] = "0"
    try:
        indices, params, optimizer = _build()
    finally:
        del os.environ["HALO_ADAMW_FP32_FUSED"]
    if any(torch.float32 in launch for launch in _launched_dtypes(optimizer, indices, params)):
        found.append("HALO_ADAMW_FP32_FUSED=0 still launched fp32 tensors")

    steps = {}
    for fused in (True, False):
        generator = torch.Generator().manual_seed(0)
        strided = nn.Parameter(torch.randn(6, 8, generator=generator))
        mixed = nn.Parameter(torch.randn(5, generator=generator))
        strided.grad = torch.randn(8, 6, generator=generator).t()
        mixed.grad_dtype = None
        mixed.grad = torch.randn(5, generator=generator).bfloat16()
        optimizer = AdamWBF16([{"params": [strided, mixed], "param_names": ["s", "m"]}], lr=1e-2)
        launches = []
        with cuda_step_on_host(launches) if fused else contextlib.nullcontext():
            optimizer.step()
        if launches:
            found.append(f"a strided or bf16 gradient was launched: {launches}")
        steps[fused] = (strided.detach().clone(), mixed.detach().clone())
    if not all(_same_bits(x, y) for x, y in zip(steps[True], steps[False], strict=True)):
        found.append("a parameter the kernel cannot take left the eager step")
    return found

"""``halo.kernels.narrowed_weight`` on CPU tensors: its widening kernel against ``Tensor.float`` and a narrowed
weight's gradient against the cast's own. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton,
since the kernel reads it at definition."""

import contextlib

import torch
from torch import Tensor

from halo.kernels import narrowed_weight
from halo.kernels.narrowed_weight import _BLOCK, _widened, narrow_weight


def _bf16(n: int, seed: int) -> Tensor:
    """Random bf16 bit patterns: zeros of both signs, normal values, infinities and NaNs. Subnormals are zeroed, as
    Triton's interpreter widens them wrong (0x0025 comes out 0x00140000); the GPU tier widens every bf16 value."""
    bits = torch.randint(-(2**15), 2**15, (n,), dtype=torch.int16, generator=torch.Generator().manual_seed(seed))
    subnormal = (bits & 0x7F80) == 0
    return torch.where(subnormal, bits & -(2**15), bits).view(torch.bfloat16)


def _differs(got: Tensor, want: Tensor) -> bool:
    """Whether two fp32 tensors differ in shape, in where they hold NaN, or in a bit elsewhere."""
    if got.shape != want.shape or got.dtype != want.dtype or not torch.equal(got.isnan(), want.isnan()):
        return True
    finite = ~want.isnan()
    return not torch.equal(got[finite].view(torch.int32), want[finite].view(torch.int32))


class _Launches:
    """The module's kernel behind a counter of its launches."""

    def __init__(self, kernel):
        self.kernel, self.count = kernel, 0

    def __getitem__(self, grid):
        self.count += 1
        return self.kernel[grid]


@contextlib.contextmanager
def _counted_launches():
    launches = _Launches(narrowed_weight._widen_kernel)
    narrowed_weight._widen_kernel = launches
    try:
        yield launches
    finally:
        narrowed_weight._widen_kernel = launches.kernel


def widen_mismatches() -> list[str]:
    """Gradients the widening leaves off ``grad.float()``: sizes around a block, a bank, a view at an odd offset, a
    strided view and an fp32 gradient (the last two take ATen's copy), and a contiguous one that launched no kernel."""
    cases = {f"{n} elements": _bf16(n, n) for n in (0, 1, _BLOCK - 1, _BLOCK, _BLOCK + 1, 3 * _BLOCK + 5)}
    cases["a bank"] = _bf16(3 * 40 * 56, 1).view(3, 40, 56)
    cases["an odd offset"] = _bf16(2 * _BLOCK, 2)[3 : _BLOCK + 10]
    found = []
    for name, grad in cases.items():
        with _counted_launches() as launches:
            got = _widened(grad)
        if _differs(got, grad.float()):
            found.append(name)
        if launches.count != (grad.numel() > 0):
            found.append(f"{name}: {launches.count} launches")
    for name, grad in (("strided", _bf16(4 * 6, 3).view(4, 6).t()), ("fp32", _bf16(64, 4).float())):
        with _counted_launches() as launches:
            got = _widened(grad)
        if _differs(got, grad.float()) or launches.count:
            found.append(f"{name}: off ATen's copy, or launched ({launches.count})")
    return found


def _loss_and_grad(weight: Tensor, narrowed: Tensor) -> tuple[Tensor, Tensor]:
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(7)).bfloat16()
    loss = (x @ narrowed[1]).float().pow(2).sum()
    return loss.detach(), torch.autograd.grad(loss, weight)[0]


def narrowed_gradient_mismatches() -> list[str]:
    """What departs from: an fp32 weight reporting ``is_cuda`` narrows to the cast's values and takes the cast's
    gradient, bit for bit, through one kernel launch."""
    weight = torch.randn(3, 8, 16, generator=torch.Generator().manual_seed(0), requires_grad=True)
    want_loss, want_grad = _loss_and_grad(weight, weight.to(torch.bfloat16))
    torch.Tensor.is_cuda = property(lambda self: True)
    try:
        narrowed = narrow_weight(weight, torch.bfloat16)
    finally:
        del torch.Tensor.is_cuda
    found = []
    if type(narrowed.grad_fn).__name__ != "_NarrowedWeightBackward":
        found.append(f"the narrowed weight's grad_fn is {type(narrowed.grad_fn).__name__}")
    if not torch.equal(narrowed, weight.to(torch.bfloat16)):
        found.append("the narrowed values differ from the cast's")
    with _counted_launches() as launches:
        loss, grad = _loss_and_grad(weight, narrowed)
    if launches.count != 1:
        found.append(f"{launches.count} kernel launches for one gradient")
    if not torch.equal(loss, want_loss) or _differs(grad, want_grad):
        found.append("the loss or the gradient differs from the cast's")
    return found

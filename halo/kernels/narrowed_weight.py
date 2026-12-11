"""An fp32 master weight narrowed to bf16 for one use. The cast forward is ATen's; its gradient is widened back to
fp32 by one vectorized launch in place of ATen's converting copy, which runs at a third of the memory's rate."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable

_BLOCK = 4096
# 16 elements a thread: one 32-byte read and one 64-byte write.
_NUM_WARPS = _BLOCK // 16 // 32


# ``n`` and the two addresses are unspecialized, so a gradient of any size and alignment runs the binary the expert
# warm-up compiled.
@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["src_ptr", "dst_ptr"])
def _widen_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(dst_ptr + offsets, tl.load(src_ptr + offsets, mask=mask).to(tl.float32), mask=mask)


def _widened(grad: Tensor) -> Tensor:
    """``grad.float()``, every bf16 value being an fp32 value."""
    if grad.dtype != torch.bfloat16 or not grad.is_contiguous():
        return grad.float()
    out = torch.empty_like(grad, dtype=torch.float32)
    if grad.numel():
        _widen_kernel[(triton.cdiv(grad.numel(), _BLOCK),)](
            grad, out, grad.numel(), BLOCK=_BLOCK, num_warps=_NUM_WARPS
        )
    return out


class _NarrowedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: Tensor) -> Tensor:
        return weight.to(torch.bfloat16)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor) -> Tensor:
        return _widened(grad)


def narrow_weight(weight: Tensor, dtype: torch.dtype) -> Tensor:
    """``weight.to(dtype)``, with the same values and the same gradient. An fp32 CUDA weight narrowed to bf16 takes
    its gradient through the widening kernel, whose first launch compiles: warm it before a step runs."""
    if weight.dtype == torch.float32 and dtype == torch.bfloat16 and weight.is_cuda:
        return _NarrowedWeight.apply(weight)
    return weight.to(dtype)

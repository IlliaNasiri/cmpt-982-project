"""Single-head FP32 FlashAttention (scale 1/sqrt(d), head dim 64 or 128) as a torch autograd function.
Forward: the tensor-core kernel (fwd_cute.cu, 3xTF32: FP32 accuracy and range) by default, or forward="v4" for the
CUDA-core kernel (fwd_v4.cu). Backward: the tensor-core kernel (bwd_cute.cu) by default, or backward="v4" for the
CUDA-core kernel (bwd_v4.cu). Both forwards save the same lse, so either feeds either backward."""
import math
import torch
from . import _C
from .masks import block_lists, expand_mask, num_blocks


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, block_mask, fwd, bwd):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        lists = block_lists(block_mask) if block_mask is not None else (None,) * 4
        o, lse = fwd(q, k, v, *lists[:2])
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.lists = lists            # built once, reused by backward (int32 tensors, tiny)
        ctx.bwd = bwd
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = ctx.bwd(q, k, v, o, lse, do.contiguous(), *ctx.lists)
        return dq, dk, dv, None, None, None


FORWARDS = {"cute": _C.fwd_cute, "v4": _C.fwd}
BACKWARDS = {"v4": _C.bwd, "cute": _C.bwd_cute}


def attention(q, k, v, block_mask=None, forward="cute", backward="cute"):
    """softmax(q k^T / sqrt(d)) v for (N, d) fp32 CUDA tensors. block_mask: optional bool (nB, nB) CUDA tensor
    (see masks.py); masked-out blocks are skipped. Query rows that keep nothing give 0.
    forward: "cute" (tensor cores, default) or "v4" (CUDA cores). backward: "cute" (tensor cores, default) or "v4" (CUDA cores)."""
    if block_mask is not None and block_mask.shape != (num_blocks(q.shape[0]),) * 2:
        raise ValueError(f"block_mask must have shape {(num_blocks(q.shape[0]),) * 2}, got {tuple(block_mask.shape)}")
    if forward not in FORWARDS:
        raise ValueError(f"forward must be one of {list(FORWARDS)}, got {forward!r}")
    if backward not in BACKWARDS:
        raise ValueError(f"backward must be one of {list(BACKWARDS)}, got {backward!r}")
    return _Attention.apply(q, k, v, block_mask, FORWARDS[forward], BACKWARDS[backward])


def reference(q, k, v, block_mask=None):
    """Materialized attention in plain PyTorch (any dtype, differentiable); rows that keep nothing give 0."""
    s = q @ k.T / math.sqrt(q.shape[1])
    if block_mask is None:
        return torch.softmax(s, -1) @ v
    keep = expand_mask(block_mask, q.shape[0])
    # finfo.min instead of -inf: an empty row then softmaxes to uniform (no NaN, also in backward) and is zeroed after
    p = torch.softmax(s.masked_fill(~keep, torch.finfo(s.dtype).min), -1)
    return (p * keep.any(1, keepdim=True)) @ v

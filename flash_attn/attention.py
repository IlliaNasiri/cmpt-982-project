"""Single-head FP32 FlashAttention (scale 1/sqrt(d), head dim 64 or 128) as a torch autograd function."""
import math
import torch
from . import _C
from .masks import block_lists, expand_mask, num_blocks


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, block_mask):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        lists = block_lists(block_mask) if block_mask is not None else (None,) * 4
        o, lse = _C.fwd(q, k, v, *lists[:2])
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.lists = lists            # built once, reused by backward (int32 tensors, tiny)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = _C.bwd(q, k, v, o, lse, do.contiguous(), *ctx.lists)
        return dq, dk, dv, None


def attention(q, k, v, block_mask=None):
    """softmax(q k^T / sqrt(d)) v for (N, d) fp32 CUDA tensors. block_mask: optional bool (nB, nB) CUDA tensor
    (see masks.py); masked-out blocks are skipped. Query rows that keep nothing give 0."""
    if block_mask is not None and block_mask.shape != (num_blocks(q.shape[0]),) * 2:
        raise ValueError(f"block_mask must have shape {(num_blocks(q.shape[0]),) * 2}, got {tuple(block_mask.shape)}")
    return _Attention.apply(q, k, v, block_mask)


def reference(q, k, v, block_mask=None):
    """Materialized attention in plain PyTorch (any dtype, differentiable); rows that keep nothing give 0."""
    s = q @ k.T / math.sqrt(q.shape[1])
    if block_mask is None:
        return torch.softmax(s, -1) @ v
    keep = expand_mask(block_mask, q.shape[0])
    # finfo.min instead of -inf: an empty row then softmaxes to uniform (no NaN, also in backward) and is zeroed after
    p = torch.softmax(s.masked_fill(~keep, torch.finfo(s.dtype).min), -1)
    return (p * keep.any(1, keepdim=True)) @ v

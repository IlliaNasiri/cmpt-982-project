"""Forward and backward of flash_attn.attention against an fp64 reference, dense and block-sparse,
with both forwards: "cute" (tensor cores, the default) and "v4" (CUDA cores)."""
import pytest
import torch
from flash_attn import attention, random_mask, reference, sliding_window_mask
from flash_attn.masks import num_blocks

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

FWD_TOL = 1e-4   # max abs error of the output
BWD_TOL = 1e-3   # max |diff| / max |ref| per gradient


def make_mask(kind, N):
    nB = num_blocks(N)
    if kind == "dense":
        return None
    if kind == "all_ones":
        return torch.ones(nB, nB, dtype=torch.bool, device="cuda")
    if kind == "random0.1":
        return random_mask(N, 0.1, seed=1)
    if kind == "random0.5":
        return random_mask(N, 0.5, seed=2)
    if kind == "window":
        return sliding_window_mask(N, 1)
    mask = random_mask(N, 0.5, seed=3)
    if kind == "empty_query_block":
        mask[nB // 2, :] = False
    elif kind == "unused_key_block":
        mask[:, nB // 2] = False
    return mask


FORWARDS = ["cute", "v4"]


def check(N, d, kind, forward):
    g = torch.Generator(device="cuda").manual_seed(N * 7 + d)
    q, k, v, do = (torch.randn(N, d, device="cuda", generator=g) for _ in range(4))
    mask = make_mask(kind, N)

    q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
    o_ref = reference(q64, k64, v64, mask)
    grads_ref = torch.autograd.grad(o_ref, (q64, k64, v64), do.double())

    for backward in ("cute", "v4"):   # the default backward (bwd_cute) and the CUDA-core one
        qg, kg, vg = (t.clone().requires_grad_() for t in (q, k, v))
        o = attention(qg, kg, vg, mask, forward, backward)
        grads = torch.autograd.grad(o, (qg, kg, vg), do)

        assert (o - o_ref).abs().max() < FWD_TOL
        for name, g, g_ref in zip("qkv", grads, grads_ref):
            err = (g - g_ref).abs().max() / g_ref.abs().max().clamp_min(1e-3)   # floor: some gradients are exactly 0 (e.g. N=1)
            assert err < BWD_TOL, f"{backward} d{name}: rel err {err:.2e}"


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [1, 63, 64, 65, 257, 1025])
@pytest.mark.parametrize("kind", ["dense", "all_ones", "random0.1", "random0.5", "window",
                                  "empty_query_block", "unused_key_block"])
@pytest.mark.parametrize("forward", FORWARDS)
def test_attention(N, d, kind, forward):
    check(N, d, kind, forward)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("kind", ["dense", "random0.1", "window"])
@pytest.mark.parametrize("forward", FORWARDS)
def test_attention_long(d, kind, forward):
    check(4097, d, kind, forward)


@pytest.mark.parametrize("forward", FORWARDS)
def test_all_ones_mask_equals_dense(forward):
    q, k, v = (torch.randn(300, 64, device="cuda") for _ in range(3))
    o_sparse, o_dense = attention(q, k, v, make_mask("all_ones", 300), forward), attention(q, k, v, forward=forward)
    if forward == "v4":   # the dense and sparse instances run the same loop
        assert torch.equal(o_sparse, o_dense)
    else:                 # cute: sparse blocks have 64 rows and 32-key tiles, dense 128 rows and 64-key tiles
        assert (o_sparse - o_dense).abs().max() < 1e-6


@pytest.mark.parametrize("forward", FORWARDS)
def test_empty_query_block_gives_zero_rows(forward):
    q, k, v = (torch.randn(256, 64, device="cuda") for _ in range(3))
    mask = torch.eye(4, dtype=torch.bool, device="cuda")
    mask[2] = False
    o = attention(q, k, v, mask, forward)
    assert (o[128:192] == 0).all() and not torch.isnan(o).any()


@pytest.mark.parametrize("make_bad", [
    lambda: [torch.randn(64, 32, device="cuda")] * 3,                      # unsupported head dim
    lambda: [torch.randn(64, 64, device="cuda", dtype=torch.float64)] * 3,  # not fp32
    lambda: [torch.randn(64, 64)] * 3,                                     # CPU tensors
    lambda: [torch.randn(64, 64, device="cuda"), torch.randn(32, 64, device="cuda"), torch.randn(32, 64, device="cuda")],  # q/k length differ
], ids=["head_dim", "dtype", "cpu", "shape"])
@pytest.mark.parametrize("forward", FORWARDS)
def test_bad_inputs_raise(make_bad, forward):
    with pytest.raises((RuntimeError, ValueError)):
        attention(*make_bad(), forward=forward)


def test_bad_mask_shape_raises():
    q, k, v = (torch.randn(128, 64, device="cuda") for _ in range(3))
    with pytest.raises(ValueError):
        attention(q, k, v, torch.ones(3, 3, dtype=torch.bool, device="cuda"))

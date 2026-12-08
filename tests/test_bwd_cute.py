"""The tensor-core backward (_C.bwd_cute, bwd_cute.cu) through flash_attn.attention(backward="cute") against an fp64
reference, dense and block-sparse, plus its input checks."""
import pytest
import torch
from flash_attn import _C, attention, reference
from flash_attn.masks import block_lists
from test_flash_attn import BWD_TOL, make_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def check(N, d, kind, forward="cute"):
    g = torch.Generator(device="cuda").manual_seed(N * 7 + d)
    q, k, v, do = (torch.randn(N, d, device="cuda", generator=g) for _ in range(4))
    mask = make_mask(kind, N)

    q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
    grads_ref = torch.autograd.grad(reference(q64, k64, v64, mask), (q64, k64, v64), do.double())

    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    grads = torch.autograd.grad(attention(q, k, v, mask, forward, backward="cute"), (q, k, v), do)
    for name, g, g_ref in zip("qkv", grads, grads_ref):
        assert not torch.isnan(g).any(), f"d{name} has NaN"
        err = (g - g_ref).abs().max() / g_ref.abs().max().clamp_min(1e-3)
        assert err < BWD_TOL, f"d{name}: rel err {err:.2e}"


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [1, 63, 64, 65, 257, 1025, 4097])
def test_dense(N, d):
    check(N, d, "dense")


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [1, 63, 65, 257, 1025])
@pytest.mark.parametrize("kind", ["all_ones", "random0.1", "random0.5", "window",
                                  "empty_query_block", "unused_key_block"])
def test_sparse(N, d, kind):
    check(N, d, kind)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("kind", ["random0.1", "window"])
def test_sparse_long(d, kind):
    check(4097, d, kind)


@pytest.mark.parametrize("d", [64, 128])
def test_v4_forward(d):
    check(257, d, "dense", forward="v4")


def test_empty_query_block_gives_zero_dq():
    q, k, v, do = (torch.randn(256, 64, device="cuda") for _ in range(4))
    mask = torch.eye(4, dtype=torch.bool, device="cuda")
    mask[2] = False
    o, lse = _C.fwd_cute(q, k, v, *block_lists(mask)[:2])
    dq, dk, dv = _C.bwd_cute(q, k, v, o, lse, do, *block_lists(mask))
    assert (dq[128:192] == 0).all() and not any(torch.isnan(t).any() for t in (dq, dk, dv))


def test_missing_lists_raise():
    q, k, v, do = (torch.randn(128, 64, device="cuda") for _ in range(4))
    o, lse = _C.fwd_cute(q, k, v)
    q_ptr, q_idx, k_ptr, k_idx = block_lists(torch.ones(2, 2, dtype=torch.bool, device="cuda"))
    with pytest.raises(RuntimeError):
        _C.bwd_cute(q, k, v, o, lse, do, k_ptr=k_ptr, k_idx=k_idx)


def test_bad_backward_name_raises():
    q, k, v = (torch.randn(64, 64, device="cuda") for _ in range(3))
    with pytest.raises(ValueError):
        attention(q, k, v, backward="v5")

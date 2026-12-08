"""The tensor-core forward (_C.fwd_cute, fwd_cute.cu) on its own: every block-sparse tile config, input range,
lse, and the dense/sparse instances against each other. flash_attn.attention is covered by test_flash_attn.py."""
import pytest
import torch
from flash_attn import _C, random_mask, reference, sliding_window_mask
from flash_attn.masks import block_lists, expand_mask, num_blocks

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

FWD_TOL = 1e-4
BC = {64: [0, -1, 32, 64], 128: [0, -1, 32, 16]}   # 0 = default (see sparse_r3tc_forward), -1 = 8 warps


def inputs(N, d, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(N, d, device="cuda", generator=g) for _ in range(3)]


def lse_ref(q, k, mask):
    s = q.double() @ k.double().T / q.shape[1] ** 0.5
    if mask is not None:
        s = s.masked_fill(~expand_mask(mask, q.shape[0]), float("-inf"))
    return torch.logsumexp(s, -1)


MASKS = {"random0.25": lambda N: random_mask(N, 0.25, seed=4), "window": lambda N: sliding_window_mask(N, 2),
         "causal": lambda N: torch.ones(num_blocks(N), num_blocks(N), dtype=torch.bool, device="cuda").tril()}


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [1, 65, 1000, 4096])
def test_dense(N, d):
    q, k, v = inputs(N, d)
    o, lse = _C.fwd_cute(q, k, v)
    assert (o.double() - reference(q.double(), k.double(), v.double())).abs().max() < FWD_TOL
    assert (lse.double() - lse_ref(q, k, None)).abs().max() < FWD_TOL


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [65, 1000, 4096])
@pytest.mark.parametrize("kind", list(MASKS))
def test_sparse_every_tile_config(kind, N, d):
    q, k, v = inputs(N, d)
    mask = MASKS[kind](N)
    q_ptr, q_idx, _, _ = block_lists(mask)
    o_ref = reference(q.double(), k.double(), v.double(), mask)
    for bc in BC[d]:
        o, lse = _C.fwd_cute(q, k, v, q_ptr, q_idx, bc)
        assert (o.double() - o_ref).abs().max() < FWD_TOL, f"Bc={bc}"
        assert (lse.double() - lse_ref(q, k, mask)).abs().max() < FWD_TOL, f"Bc={bc}"


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [64, 1000, 16384])
def test_sparse_all_kept_matches_dense(N, d):
    q, k, v = inputs(N, d)
    q_ptr, q_idx, _, _ = block_lists(torch.ones(num_blocks(N), num_blocks(N), dtype=torch.bool, device="cuda"))
    o_s, lse_s = _C.fwd_cute(q, k, v, q_ptr, q_idx)
    o_d, lse_d = _C.fwd_cute(q, k, v)
    assert (o_s - o_d).abs().max() < 1e-6 and (lse_s - lse_d).abs().max() < 1e-5


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("sparse", [False, True])
def test_full_fp32_range(sparse, d):
    # 3xTF32 keeps FP32's input range (a 3xFP16 kernel would overflow on V x 1e5)
    q, k, v = inputs(1000, d)
    v = v * 1e5
    mask = random_mask(1000, 0.25, seed=5) if sparse else None
    lists = block_lists(mask)[:2] if sparse else ()
    o, _ = _C.fwd_cute(q, k, v, *lists)
    o_ref = reference(q.double(), k.double(), v.double(), mask)
    assert torch.isfinite(o).all()
    assert ((o.double() - o_ref).abs().max() / v.abs().max()) < FWD_TOL


def test_bad_tile_config_raises():
    q, k, v = inputs(256, 64)
    q_ptr, q_idx, _, _ = block_lists(sliding_window_mask(256, 1))
    with pytest.raises(RuntimeError):
        _C.fwd_cute(q, k, v, q_ptr, q_idx, 16)
    with pytest.raises(RuntimeError):
        _C.fwd_cute(q, k, v, None, None, 32)   # Bc is sparse-only


@pytest.mark.parametrize("d", [64, 128])
def test_heavy_first_only_changes_the_launch_order(d):
    # the order query blocks are launched in does not change any block's arithmetic: bit-identical output
    q, k, v = inputs(1000, d)
    for kind in MASKS:
        q_ptr, q_idx, _, _ = block_lists(MASKS[kind](1000))
        a = _C.fwd_cute(q, k, v, q_ptr, q_idx, 0, True)
        b = _C.fwd_cute(q, k, v, q_ptr, q_idx, 0, False)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# the 8-warp path (Bc = -1): a block is two mask rows and walks the union of their kept blocks
def _ones(N):
    return torch.ones(num_blocks(N), num_blocks(N), dtype=torch.bool, device="cuda")


def _band(N, w):   # query block i keeps key blocks i - w .. i
    i = torch.arange(num_blocks(N), device="cuda")
    return (i[:, None] - i[None, :] >= 0) & (i[:, None] - i[None, :] <= w)


W8_MASKS = {"all": _ones, "random0.5": lambda N: random_mask(N, 0.5, seed=1),
            "random0.25": lambda N: random_mask(N, 0.25, seed=4), "random0.1": lambda N: random_mask(N, 0.1, seed=2),
            "causal": lambda N: _ones(N).tril(), "window": lambda N: sliding_window_mask(N, 2),
            "causal_window": lambda N: _band(N, 2)}


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [65, 1000, 4096, 4097])   # 4097: 65 mask rows, the last block has no second row
@pytest.mark.parametrize("kind", list(W8_MASKS))
def test_sparse_8warp(kind, N, d):
    q, k, v = inputs(N, d)
    mask = W8_MASKS[kind](N)
    q_ptr, q_idx, _, _ = block_lists(mask)
    o, lse = _C.fwd_cute(q, k, v, q_ptr, q_idx, -1)
    assert (o.double() - reference(q.double(), k.double(), v.double(), mask)).abs().max() < FWD_TOL
    assert (lse.double() - lse_ref(q, k, mask)).abs().max() < FWD_TOL


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [64, 1000, 4096, 16384])
def test_sparse_8warp_all_kept_is_dense(N, d):
    # same tiles in the same order and the same arithmetic as the dense kernel: bit-identical where dense does not
    # split the keys (N = 16384); dense split-KV at small N only reorders the sums
    q, k, v = inputs(N, d)
    q_ptr, q_idx, _, _ = block_lists(_ones(N))
    o_s, lse_s = _C.fwd_cute(q, k, v, q_ptr, q_idx, -1)
    o_d, lse_d = _C.fwd_cute(q, k, v)
    if N == 16384:
        assert torch.equal(o_s, o_d) and torch.equal(lse_s, lse_d)
    else:
        assert (o_s - o_d).abs().max() < 1e-6 and (lse_s - lse_d).abs().max() < 1e-5


@pytest.mark.parametrize("bc", [0, -1, 32])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("N", [1000, 4097])
def test_sparse_empty_query_blocks(N, d, bc):
    # rows with no kept block give O = 0, lse = -inf; mask rows 1 and 2 are empty (one in each 8-warp pair), and
    # the last one: the second row of the last pair (N = 1000, 16 mask rows) or a pair with no second row (4097)
    q, k, v = inputs(N, d)
    mask = random_mask(N, 0.3, seed=3)
    mask[1] = False
    mask[2] = False
    mask[-1] = False
    q_ptr, q_idx, _, _ = block_lists(mask)
    o, lse = _C.fwd_cute(q, k, v, q_ptr, q_idx, bc)
    empty = ~expand_mask(mask, N).any(1)
    assert (o.double() - reference(q.double(), k.double(), v.double(), mask)).abs().max() < FWD_TOL
    assert (o[empty] == 0).all() and (lse[empty] == float("-inf")).all()
    assert (lse.double() - lse_ref(q, k, mask))[~empty].abs().max() < FWD_TOL


@pytest.mark.parametrize("N", [1000, 4097])
@pytest.mark.parametrize("d", [64, 128])
def test_8warp_heavy_first_bit_identical(d, N):
    q, k, v = inputs(N, d)
    for kind in W8_MASKS:
        q_ptr, q_idx, _, _ = block_lists(W8_MASKS[kind](N))
        a = _C.fwd_cute(q, k, v, q_ptr, q_idx, -1, True)
        b = _C.fwd_cute(q, k, v, q_ptr, q_idx, -1, False)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize("N, kind, expect", [(4096, "window", 16), (8192, "causal", 16), (16384, "causal", 32),
                                             (8192, "all", -1), (1000, "causal", 16)])
def test_default_tile_follows_the_work_per_row(N, kind, expect):
    # d = 128, Bc = 0: 8 warps (-1) for near-dense masks when pick_8warp allows, else 4 warps with Bc = 16 when mask
    # rows keep <= 96 blocks on average and Bc = 32 otherwise (the default runs the same kernel: same bits)
    q, k, v = inputs(N, 128)
    mask = torch.ones(num_blocks(N), num_blocks(N), dtype=torch.bool, device="cuda") if kind == "all" else MASKS[kind](N)
    q_ptr, q_idx, _, _ = block_lists(mask)
    a, b = _C.fwd_cute(q, k, v, q_ptr, q_idx, 0), _C.fwd_cute(q, k, v, q_ptr, q_idx, expect)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])

"""Block-sparse masks. A mask is a bool (nB, nB) CUDA tensor over 64x64 blocks, nB = ceil(N / 64);
entry [i, j] says whether query block i attends to key block j."""
import math
import torch

BLOCK = 64   # must match fa::MASK_BLOCK in csrc/common.cuh


def num_blocks(N):
    return math.ceil(N / BLOCK)


def sliding_window_mask(N, window_blocks, device="cuda"):
    """Query block i attends to key blocks within window_blocks of the diagonal (a band of width 2*window_blocks+1)."""
    i = torch.arange(num_blocks(N), device=device)
    return (i[:, None] - i[None, :]).abs() <= window_blocks


def random_mask(N, density, seed=0, keep_diagonal=True, device="cuda"):
    """Each block is kept independently with probability `density`. With keep_diagonal (default) the diagonal
    blocks are always kept, so no query row is empty (the true density is then slightly higher)."""
    nB = num_blocks(N)
    gen = torch.Generator().manual_seed(seed)
    mask = (torch.rand(nB, nB, generator=gen) < density).to(device)
    if keep_diagonal:
        mask |= torch.eye(nB, dtype=torch.bool, device=device)
    return mask


def expand_mask(block_mask, N):
    """Element-level bool (N, N) mask: every kept block keeps all of its 64x64 entries."""
    m = block_mask.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return m[:N, :N]


def block_lists(block_mask):
    """CSR (by query block) and CSC (by key block) lists of the kept blocks, as int32 CUDA tensors
    (q_ptr, q_idx, k_ptr, k_idx). For query block b the kept key blocks are q_idx[q_ptr[b]:q_ptr[b+1]], ascending;
    k_ptr/k_idx is the same for the transposed mask."""
    def csr(m):
        ptr = torch.zeros(m.shape[0] + 1, dtype=torch.int32, device=m.device)
        ptr[1:] = m.sum(1).cumsum(0)
        return ptr, m.nonzero()[:, 1].to(torch.int32).contiguous()   # nonzero is row-major: ascending per row
    return (*csr(block_mask), *csr(block_mask.T))

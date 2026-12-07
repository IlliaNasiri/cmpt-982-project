"""Block-sparse library vs density: forward and forward+backward time, extra memory.
Baselines: the library's dense kernels, and PyTorch SDPA given the element-level boolean mask (expand_mask).
Times of the library's sparse runs include building the block lists from the mask.
Patterns: random blocks (density = fraction of kept blocks, diagonal always kept) and a sliding window of matching width.
    python bench/bench_sparse.py"""
import torch
from common import iters_for, make, peak_mib, save_json, sdpa, time_ms
from flash_attn import attention, expand_mask, random_mask, sliding_window_mask
from flash_attn.masks import num_blocks

DENSITIES = [1.0, 0.5, 0.25, 0.1]


def window_mask(N, density):
    nB = num_blocks(N)
    return sliding_window_mask(N, max(round((density * nB - 1) / 2), 0))   # band width 2w+1 ~ density * nB


@torch.no_grad()
def fwd_only(fn, q, k, v):
    return fn(q, k, v)


def fwd_bwd(fn, q, k, v, do):
    def run():
        o = fn(q, k, v)
        return torch.autograd.grad(o, (q, k, v), do)
    return run


rows = []
print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
print(f"{'d':>4} {'N':>6} {'pattern':>8} {'density':>8} {'variant':>12} {'ms':>9} {'MiB':>8}")
for d in (64, 128):
    for N in (4096, 16384):
        q, k, v = (t.requires_grad_() for t in make(N, d))
        do = make(N, d, 1, seed=7)[0]
        cases = [("dense", None)] + [(p, mk(N, x)) for p, mk in (("random", random_mask), ("window", window_mask))
                                     for x in DENSITIES[1:]]
        for pattern, mask in cases:
            density = 1.0 if mask is None else mask.float().mean().item()
            elem = None if mask is None else expand_mask(mask, N)
            fns = {"library": lambda q, k, v: attention(q, k, v, mask),
                   "sdpa": lambda q, k, v: sdpa(q, k, v, attn_mask=elem)}   # dense: no mask
            for label, fn in fns.items():
                for part, run in (("fwd", lambda: fwd_only(fn, q, k, v)), ("fwd_bwd", fwd_bwd(fn, q, k, v, do))):
                    ms, mib = time_ms(run, iters_for(N)), peak_mib(run)
                    rows.append(dict(d=d, N=N, pattern=pattern, density=density, variant=f"{label}_{part}", ms=ms, mib=mib))
                    print(f"{d:>4} {N:>6} {pattern:>8} {density:>8.3f} {label + '_' + part:>12} {ms:>9.3f} {mib:>8.0f}", flush=True)
        del q, k, v, do
        torch.cuda.empty_cache()
save_json("sparse", rows)

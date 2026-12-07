"""Benchmark + correctness check: tuning variants of our FP32 flash kernel vs PyTorch SDPA and naive attention.
Usage:  python bench.py            (needs a CUDA GPU, nvcc, torch >= 2.1)
"""
import os, statistics, torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
dev = "cuda"
maj, mnr = torch.cuda.get_device_capability()
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{maj}.{mnr}")   # silences the arch warning
PERF_N = [256, 1024, 4096, 16384]
CHECK_N = [255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 16383, 16384, 16385]
MiB = 1024 ** 2


def build(D, src, tag, flags=()):
    return load(name=f"flash_{tag}_d{D}", sources=[os.path.join(HERE, src)],
                extra_cuda_cflags=[f"-DHEAD_DIM={D}", "-O3", *flags], verbose=False)


def make(N, D, dtype=torch.float32, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return [torch.randn(N, D, device=dev, dtype=dtype, generator=g).contiguous() for _ in range(3)]


def sdpa(Q, K, V, backend=None):
    q, k, v = (t[None, None] for t in (Q, K, V))      # views, no copy
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v)[0, 0]
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v)[0, 0]


def time_ms(fn, iters):
    for _ in range(3): fn()                            # warmup
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()  # sync before reading the clock
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def peak_mib(fn):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()               # inputs already allocated
    torch.cuda.reset_peak_memory_stats()
    out = fn(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base    # extra memory, output included
    del out
    return peak / MiB


# (tag, source file, extra flags).  r32 / r64 = rows per block; "p" = Q rows padded by 4 floats (avoids bank conflicts)
def kernels_for(D):
    ks = [("v3", "flash_ext3.cu", ())]
    if D == 64:
        ks += [("r32", "flash_ext4.cu", ("-DBR_ROWS=32",)), ("r32p", "flash_ext4.cu", ("-DBR_ROWS=32", "-DQPAD=4")),
               ("r64p", "flash_ext4.cu", ("-DBR_ROWS=64", "-DQPAD=4"))]
    else:                                              # d=128 only fits 32-row blocks
        ks += [("r32p", "flash_ext4.cu", ("-DBR_ROWS=32", "-DQPAD=4"))]
    return ks


def main():
    print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    for D in (64, 128):
        exts = {tag: build(D, src, tag, fl) for tag, src, fl in kernels_for(D)}
        tags = list(exts)
        print(f"\n===== d = {D} : correctness (max abs error vs SDPA; should be ~1e-6 or less) =====")
        print(f"{'N':>6} " + " ".join(f"{t:>10}" for t in tags))
        for N in CHECK_N:
            Q, K, V = make(N, D)
            ref = sdpa(Q, K, V)
            e = [(exts[t].forward(Q, K, V) - ref).abs().max().item() for t in tags]
            print(f"{N:>6} " + " ".join(f"{x:>10.2e}" for x in e) + ("   <<< FAIL" if max(e) > 1e-4 else ""))

        print(f"\n===== d = {D} : time (ms, median) and TFLOPS = 4*N^2*d / time =====")
        print(f"{'N':>6} | " + " ".join(f"{t+' ms':>9}" for t in tags) + f" {'SDPA ms':>9} | " +
              " ".join(f"{t+' TF':>8}" for t in tags) + f" {'SDPA TF':>8}")
        for N in PERF_N + [2048, 8192]:
            Q, K, V = make(N, D)
            iters = 50 if N <= 1024 else 20 if N <= 4096 else 8
            fns = [(lambda t=t: exts[t].forward(Q, K, V)) for t in tags] + [lambda: sdpa(Q, K, V)]
            ms = [time_ms(fn, iters) for fn in fns]
            tf = [4 * N * N * D / (t * 1e-3) / 1e12 for t in ms]
            print(f"{N:>6} | " + " ".join(f"{x:>9.3f}" for x in ms) + " | " + " ".join(f"{x:>8.2f}" for x in tf))


if __name__ == "__main__":
    main()

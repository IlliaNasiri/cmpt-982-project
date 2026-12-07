"""Forward benchmark of all four kernels (v1..v4) vs PyTorch SDPA.   python -u bench_fwd_all.py | tee fwd_all_ada.txt"""
import torch
from bench import build, make, sdpa, time_ms, peak_mib, PERF_N

KERNELS = [("v1", "flash_ext.cu"), ("v2", "flash_ext2.cu"), ("v3", "flash_ext3.cu"), ("v4", "flash_ext4.cu")]
CHECK_N = [255, 1025, 4097, 16385]

print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
for D in (64, 128):
    exts = {t: build(D, src, t) for t, src in KERNELS}
    tags = list(exts)
    print(f"\n===== d = {D} : correctness (max abs error vs SDPA) =====")
    print(f"{'N':>6} " + " ".join(f"{t:>10}" for t in tags))
    for N in CHECK_N:
        Q, K, V = make(N, D); ref = sdpa(Q, K, V)
        e = [(exts[t].forward(Q, K, V) - ref).abs().max().item() for t in tags]
        print(f"{N:>6} " + " ".join(f"{x:>10.2e}" for x in e) + ("   <<< FAIL" if max(e) > 1e-4 else ""))

    print(f"\n===== d = {D} : time (ms, median) and TFLOPS = 4*N^2*d / time =====")
    print(f"{'N':>6} | " + " ".join(f"{t+' ms':>9}" for t in tags) + f" {'SDPA ms':>9} | " +
          " ".join(f"{t+' TF':>7}" for t in tags) + f" {'SDPA TF':>8}")
    for N in sorted(PERF_N + [2048, 8192]):
        Q, K, V = make(N, D)
        iters = 50 if N <= 1024 else 20 if N <= 4096 else 8
        fns = [(lambda t=t: exts[t].forward(Q, K, V)) for t in tags] + [lambda: sdpa(Q, K, V)]
        ms = [time_ms(f, iters) for f in fns]
        tf = [4 * N * N * D / (t * 1e-3) / 1e12 for t in ms]
        print(f"{N:>6} | " + " ".join(f"{x:>9.3f}" for x in ms) + " | " + " ".join(f"{x:>7.2f}" for x in tf))

"""Forward pass: versions v1-v3 (csrc/fwd_v1..v3.cu), v4 (fwd_v4.cu), cute = the library default (fwd_cute.cu),
PyTorch SDPA, PyTorch explicit attention.
Columns of each row: time (median ms), TFLOPS = 4 N^2 d / time, extra memory, max abs error vs ground truth.
    python bench/bench_fwd.py"""
import torch
from common import (SIZES, experiments, fits, ground_truth, iters_for, load_experiment, make, peak_mib, print_table,
                    reference, save_json, sdpa, time_ms)
from flash_attn import attention

rows = []
print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
for d in (64, 128):
    exts = {label: load_experiment(path, d) for label, path in experiments("fwd").items()}
    variants = {label: (lambda q, k, v, e=e: e.forward(q, k, v)) for label, e in exts.items()}
    variants.update(**{"v4": lambda q, k, v: attention(q, k, v, forward="v4"),
                       "cute (library default)": attention}, sdpa=sdpa, explicit=reference)
    for N in SIZES:
        q, k, v = make(N, d)
        truth, _ = ground_truth(q, k, v)
        for label, fn in variants.items():
            if label == "explicit" and not fits(N, 3):
                continue
            with torch.no_grad():
                run = lambda: fn(q, k, v)
                ms = time_ms(run, iters_for(N))
                rows.append(dict(d=d, N=N, variant=label, ms=ms, tflops=4 * N * N * d / ms / 1e9,
                                 mib=peak_mib(run), err=(run().double() - truth).abs().max().item()))
        del q, k, v, truth
        torch.cuda.empty_cache()
    print_table(rows, d, "ms", "{:.3f}", "forward time (ms)")
    print_table(rows, d, "tflops", "{:.2f}", "TFLOPS")
    print_table(rows, d, "mib", "{:.0f}", "extra memory (MiB)")
    print_table(rows, d, "err", "{:.1e}", "max abs error (ground truth: fp64 for N <= 4096, else SDPA fp32)")
save_json("fwd", rows)

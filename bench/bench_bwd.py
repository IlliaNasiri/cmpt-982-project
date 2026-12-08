"""Backward pass only (forward O and lse are computed once, outside the timer): versions v1-v3 (csrc/bwd_v1..v3.cu), v4 = the library,
PyTorch SDPA, PyTorch explicit attention. Error = max|diff| / max|truth|, worst of dQ, dK, dV.
    python bench/bench_bwd.py"""
import torch
from common import (SIZES, backward_fn, experiments, fits, ground_truth, iters_for, load_experiment, make, peak_mib,
                    print_table, reference, rel_err, save_json, sdpa, time_ms)
from flash_attn import _C

rows = []
print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
for d in (64, 128):
    exts = {label: load_experiment(path, d) for label, path in experiments("bwd").items()}
    for N in SIZES:
        q, k, v = make(N, d)
        do = make(N, d, 1, seed=7)[0]
        o, lse = _C.fwd(q, k, v)
        _, truth = ground_truth(q, k, v, do)

        variants = {label: (lambda e=e: e.backward(q, k, v, o, lse, do)) for label, e in exts.items()}
        variants["v4 (library)"] = lambda: _C.bwd(q, k, v, o, lse, do)
        for label, attn, need in [("sdpa", sdpa, 0), ("explicit", reference, 6)]:
            if need and not fits(N, need):
                continue
            qg, kg, vg = (t.clone().requires_grad_() for t in (q, k, v))
            variants[label] = backward_fn(attn(qg, kg, vg), (qg, kg, vg), do)

        for label, run in variants.items():
            rows.append(dict(d=d, N=N, variant=label, ms=time_ms(run, iters_for(N)), mib=peak_mib(run),
                             err=max(rel_err(a, b) for a, b in zip(run(), truth))))
        del q, k, v, do, o, lse, truth, variants
        torch.cuda.empty_cache()
    print_table(rows, d, "ms", "{:.3f}", "backward time (ms)")
    print_table(rows, d, "mib", "{:.0f}", "extra memory (MiB)")
    print_table(rows, d, "err", "{:.1e}", "max relative error (ground truth: fp64 for N <= 4096, else SDPA fp32)")
save_json("bwd", rows)

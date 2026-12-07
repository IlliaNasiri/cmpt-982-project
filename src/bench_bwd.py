rm"""Backward-pass benchmark: our 4 backward variants vs PyTorch SDPA backward (and naive attention for small N).
Usage:  python -u bench_bwd.py | tee results_bwd.txt      (needs a CUDA GPU, nvcc, torch >= 2.1)
Timing = backward only (the forward output O and logsumexp are computed once, outside the timer).
Correctness = max |ours - reference| / max |reference|, per gradient; reference is fp64 autograd for N <= 2049, otherwise SDPA fp32.
"""
import os, torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from bench import build, make, time_ms, peak_mib, HERE, dev

PERF_N = [256, 1024, 4096, 16384]
CHECK_N = [255, 257, 1025, 2049, 4097, 16385]


def attn(q, k, v, backend=None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v)
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v)


def autograd_ref(Q, K, V, dO, backend=None, dtype=torch.float32):
    q, k, v = (t.detach().to(dtype)[None, None].requires_grad_() for t in (Q, K, V))
    out = attn(q, k, v, backend)
    return [g[0, 0] for g in torch.autograd.grad(out, (q, k, v), dO.to(dtype)[None, None])]


def sdpa_bwd_fn(Q, K, V, dO, backend=None):
    q, k, v = (t.detach()[None, None].requires_grad_() for t in (Q, K, V))
    out = attn(q, k, v, backend)
    d = dO[None, None]
    return lambda: torch.autograd.grad(out, (q, k, v), d, retain_graph=True)


def variants(D):
    v = [("B1 baseline", "bwd1.cu", ()), ("B2 float4+smem ds", "bwd2.cu", ()),
         ("B3 register tiled", "bwd3.cu", ()), ("B4 fused dQ atomics", "bwd4.cu", ())]
    if D == 64:
        v += [("B3 tiled, 64 rows", "bwd3.cu", ("-DBWD_BR=64",)), ("B4 fused, 64 rows", "bwd4.cu", ("-DBWD_BR=64",))]
    return v


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


for D in (64, 128):
    mods = []
    for i, (name, src, flags) in enumerate(variants(D)):
        tag = f"bwd_{src[:-3]}{'_r64' if flags else ''}"
        mods.append((name, build(D, src, tag, flags)))
    fwd = mods[2][1].forward                              # same forward kernel in every module

    print(f"\n===== d = {D} : correctness (max rel. error per gradient: dQ / dK / dV) =====")
    for N in CHECK_N:
        Q, K, V = make(N, D); dO = make(N, D, seed=7)[0]
        O, lse = fwd(Q, K, V)
        if N <= 2049:
            ref = autograd_ref(Q, K, V, dO, SDPBackend.MATH, torch.float64); refname = "fp64"
        else:
            ref = autograd_ref(Q, K, V, dO); refname = "sdpa"
        ref = [r.float() for r in ref]
        sdpa_err = max(rel_err(a, b) for a, b in zip(autograd_ref(Q, K, V, dO), ref)) if refname == "fp64" else 0.0
        line = f"N={N:6d} (ref {refname})"
        if refname == "fp64": line += f"  SDPA fp32: {sdpa_err:.1e}"
        print(line)
        for name, m in mods:
            g = m.backward(Q, K, V, O, lse, dO)
            e = [rel_err(a, b) for a, b in zip(g, ref)]
            print(f"    {name:22s} {e[0]:.1e} {e[1]:.1e} {e[2]:.1e}  {'OK' if max(e) < 1e-3 else 'FAIL <<<<<'}")

    print(f"\n===== d = {D} : backward time (ms) and extra memory (MiB) =====")
    cols = [n for n, _ in mods] + ["SDPA (xformers)", "naive (math)"]
    print(f"{'N':>6} " + " ".join(f"{c[:17]:>17}" for c in cols))
    for N in PERF_N:
        Q, K, V = make(N, D); dO = make(N, D, seed=7)[0]
        O, lse = fwd(Q, K, V)
        iters = 50 if N <= 1024 else 20 if N <= 4096 else 5
        row_t, row_m = [], []
        for name, m in mods:
            row_t.append(time_ms(lambda: m.backward(Q, K, V, O, lse, dO), iters))
            row_m.append(peak_mib(lambda: m.backward(Q, K, V, O, lse, dO)))
        f = sdpa_bwd_fn(Q, K, V, dO)
        row_t.append(time_ms(f, iters)); row_m.append(peak_mib(f))
        if N <= 4096:
            f = sdpa_bwd_fn(Q, K, V, dO, SDPBackend.MATH)
            row_t.append(time_ms(f, iters)); row_m.append(peak_mib(f))
        else:
            row_t.append(float("nan")); row_m.append(float("nan"))
        print(f"{N:6d} " + " ".join(f"{t:8.3f}/{m:7.1f}" for t, m in zip(row_t, row_m)), "  (time/MiB)")
        del Q, K, V, dO, O, lse
        torch.cuda.empty_cache()

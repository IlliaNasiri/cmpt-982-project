"""Our kernels against what an FP32 attention workflow would use in practice, plus G2 (memory or compute bound).
usage: python -I bench/industry_compare.py <out dir>        (SMOKE=1: small, one round; needs Triton for FlexAttention)
Results of the Dec 7 run: results/nvidia_rtx_2000_ada_generation/industry_compare/ (bench/summarize_industry.py).

Sections (same inputs per (N, d); times = median over 3 rounds of the median of 8/20 launches, interleaved):
  G2       K5_CuTe and its 1-product build (1xTF32, a third of the tensor-core work) from N = 4096 to 65536,
           as TFLOP/s; plus L2 size and measured DRAM bandwidth. K and V leave the 24 MB L2 past N ~ 24K (d = 128).
  dense    forward and forward + backward, FP32 inputs and outputs:
             ours K5_CuTe (+ bwd_cute) | SDPA FP32 default (memory-efficient, 3xTF32) | SDPA MATH, strict FP32 |
             SDPA MATH with TF32 matmuls on (set_float32_matmul_precision("high")) | FlexAttention FP32 (compiled) |
             autocast-style: cast to BF16 / FP16, SDPA (FlashAttention-2 / cuDNN backends), cast back
           every row with its error against float64 and peak extra memory.
  sparse   (G6) FlexAttention with our exact 64 x 64 block masks against sparse K5_CuTe (+ bwd_cute).
"""
import csv, math, os, statistics, sys, time, traceback
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

IL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # this repo, built in place
OUT = sys.argv[1]
sys.path.insert(0, IL)
from flash_attn import _C
from flash_attn.masks import block_lists, expand_mask
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

import warnings
import torch._dynamo
# every (shape, grad mode, mask) is its own compiled FlexAttention graph; past the default limit of 8, dynamo
# silently falls back to the unfused eager version (full N x N scores), so raise the limit and make that fallback
# an error instead of a wrong timing
for _k in ("cache_size_limit", "recompile_limit"):
    if hasattr(torch._dynamo.config, _k):
        setattr(torch._dynamo.config, _k, 1024)
if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
    torch._dynamo.config.accumulated_cache_size_limit = 8192
if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
    torch._dynamo.config.accumulated_recompile_limit = 8192
warnings.filterwarnings("error", message=".*flex_attention called without torch.compile.*")

SMOKE = os.environ.get("SMOKE") == "1"
ROUNDS = 1 if SMOKE else 3
DENSE_N = [1024] if SMOKE else [4096, 16384]
G2_N = [2048] if SMOKE else [4096, 8192, 16384, 32768, 65536]
SPARSE_N = [1024] if SMOKE else [16384]
dev = "cuda"
flex = torch.compile(flex_attention)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make(N, D, seed=0, n=3):
    g = torch.Generator(device=dev).manual_seed(seed)
    return [torch.randn(N, D, device=dev, generator=g).contiguous() for _ in range(n)]


def time_ms(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def iters_for(N):
    return 20 if N <= 4096 else 8 if N <= 16384 else 4


def peak_mib(fn):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    out = fn(); torch.cuda.synchronize()
    p = torch.cuda.max_memory_allocated() - base
    del out
    return p / 2 ** 20


def chunk_keep(bm, r0, r1, N):
    rows = torch.arange(r0, r1, device=dev) // 64
    return bm[rows][:, torch.arange(N, device=dev) // 64]


def ref64(Q, K, V, dO=None, bm=None, chunk=1024):
    q, k, v = Q.double(), K.double(), V.double()
    N, D = q.shape
    sc = 1.0 / math.sqrt(D)
    O = torch.empty_like(q); Ls = torch.empty(N, dtype=torch.float64, device=dev)
    for i in range(0, N, chunk):
        s = q[i:i + chunk] @ k.T * sc
        if bm is not None:
            s = s.masked_fill(~chunk_keep(bm, i, min(N, i + chunk), N), float("-inf"))
        Ls[i:i + chunk] = torch.logsumexp(s, -1)
        O[i:i + chunk] = torch.exp(s - Ls[i:i + chunk, None]) @ v
    if dO is None:
        return O, None
    do = dO.double(); Dv = (do * O).sum(-1)
    dQ, dK, dV = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    for i in range(0, N, chunk):
        s = q[i:i + chunk] @ k.T * sc
        if bm is not None:
            s = s.masked_fill(~chunk_keep(bm, i, min(N, i + chunk), N), float("-inf"))
        p = torch.exp(s - Ls[i:i + chunk, None]); dp = do[i:i + chunk] @ v.T
        ds = p * (dp - Dv[i:i + chunk, None])
        dQ[i:i + chunk] = ds @ k * sc; dK += ds.T @ q[i:i + chunk] * sc; dV += p.T @ do[i:i + chunk]
    return O, (dQ, dK, dV)


def rel_l2(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


class Writer:
    def __init__(self, name, header):
        self.f = open(os.path.join(OUT, name), "w", newline=""); self.w = csv.writer(self.f); self.w.writerow(header)

    def row(self, *r):
        self.w.writerow(r); self.f.flush()


# ---------------------------------------------------------------- industry variants (inputs (N, d) FP32)
def b4(t):
    return t[None, None]


def sdpa_fp32(q, k, v, backend=None, tf32=False):
    def f(q, k, v):
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
        try:
            if backend is None:
                return F.scaled_dot_product_attention(b4(q), b4(k), b4(v))[0, 0]
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(b4(q), b4(k), b4(v))[0, 0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
    return f(q, k, v)


def sdpa_cast(dtype, backend):
    def f(q, k, v):
        qh, kh, vh = (b4(t).to(dtype) for t in (q, k, v))
        if backend is None:
            o = F.scaled_dot_product_attention(qh, kh, vh)
        else:
            with sdpa_kernel(backend):
                o = F.scaled_dot_product_attention(qh, kh, vh)
        return o[0, 0].float()
    return f


def flex_fp32(block_mask=None):
    return lambda q, k, v: flex(b4(q), b4(k), b4(v), block_mask=block_mask)[0, 0]


def variants():
    return {
        "ours: K5_CuTe (3xTF32 tensor cores)": lambda q, k, v: _C.fwd_cute(q, k, v)[0],
        "SDPA FP32 default (mem-efficient, 3xTF32)": lambda q, k, v: sdpa_fp32(q, k, v),
        "SDPA MATH, strict FP32 (cuBLAS)": lambda q, k, v: sdpa_fp32(q, k, v, SDPBackend.MATH),
        "SDPA MATH, TF32 matmuls on": lambda q, k, v: sdpa_fp32(q, k, v, SDPBackend.MATH, tf32=True),
        "FlexAttention FP32 (torch.compile)": flex_fp32(),
        "cast BF16 + SDPA default": sdpa_cast(torch.bfloat16, None),
        "cast BF16 + FlashAttention-2": sdpa_cast(torch.bfloat16, SDPBackend.FLASH_ATTENTION),
        "cast FP16 + FlashAttention-2": sdpa_cast(torch.float16, SDPBackend.FLASH_ATTENTION),
        "cast BF16 + cuDNN attention": sdpa_cast(torch.bfloat16, SDPBackend.CUDNN_ATTENTION),
    }


class _Ours(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, lists):
        o, L = _C.fwd_cute(q, k, v, *lists[:2]) if lists else _C.fwd_cute(q, k, v)
        ctx.save_for_backward(q, k, v, o, L); ctx.lists = lists
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, L = ctx.saved_tensors
        g = _C.bwd_cute(q, k, v, o, L, do.contiguous(), *ctx.lists) if ctx.lists else _C.bwd_cute(q, k, v, o, L, do.contiguous())
        return g[0], g[1], g[2], None


def fwd_bwd(fn, q, k, v, do):
    def run():
        qg, kg, vg = (t.detach().requires_grad_() for t in (q, k, v))
        return torch.autograd.grad(fn(qg, kg, vg), (qg, kg, vg), do)
    return run


def main():
    os.makedirs(OUT, exist_ok=True)
    p = torch.cuda.get_device_properties(0)
    log(f"GPU {p.name}, {p.multi_processor_count} SMs, L2 {p.L2_cache_size / 2**20:.0f} MB, torch {torch.__version__}")
    env = open(os.path.join(OUT, "env.txt"), "w")
    env.write(f"{p.name}\nSMs {p.multi_processor_count}\nL2 {p.L2_cache_size / 2**20:.1f} MB\ntorch {torch.__version__}\n")

    # ---------------- G2: DRAM bandwidth, then K5 / 1-product throughput across N
    x = torch.empty(512 * 2 ** 20 // 4, device=dev); y = torch.empty_like(x)
    bw = 2 * x.numel() * 4 / (time_ms(lambda: y.copy_(x), 20) * 1e-3) / 1e9
    env.write(f"DRAM copy bandwidth {bw:.1f} GB/s (read + write of 512 MiB)\n"); env.close()
    log(f"DRAM copy bandwidth {bw:.1f} GB/s"); del x, y
    inc = [os.path.join(IL, "csrc"), os.path.join(IL, "third_party", "cutlass", "include")]
    one = load(name="rep_k4abl_one", sources=[os.path.join(IL, "csrc", "fwd_k4_ablate.cu")], extra_cflags=["-O3"],
               extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "-DONE_PRODUCT", "-DK4NS=k4ns_one"],
               extra_include_paths=inc, verbose=False)
    g2 = Writer("g2_time.csv", ["round", "d", "N", "kernel", "ms", "tflops", "kv_mib", "kv_reads_upper_gb_s"])
    for rnd in range(ROUNDS):
        for D in (64, 128):
            for N in G2_N:
                q, k, v = make(N, D)
                flops = 4 * N * N * D
                rows = 128   # K5 CTA rows (dense)
                upper = (N // rows) * N * D * 8   # every CTA re-reads all of K and V, no L2 reuse
                for name, fn in (("K5_CuTe (3xTF32)", lambda: _C.fwd_cute(q, k, v)), ("K5 1-product (1xTF32)", lambda: one.forward(q, k, v))):
                    ms = time_ms(fn, iters_for(N))
                    g2.row(rnd, D, N, name, f"{ms:.4f}", f"{flops / ms / 1e9:.3f}", f"{2 * N * D * 4 / 2**20:.1f}",
                           f"{upper / (ms * 1e-3) / 1e9:.1f}")
                del q, k, v; torch.cuda.empty_cache()
        log(f"G2 round {rnd} done")

    # ---------------- dense: accuracy, memory, time (forward and forward + backward)
    acc = Writer("dense_acc.csv", ["pass", "d", "N", "variant", "rel_l2_worst", "nonfinite"])
    mem = Writer("dense_mem.csv", ["pass", "d", "N", "variant", "peak_mib"])
    tim = Writer("dense_time.csv", ["round", "pass", "d", "N", "variant", "ms"])
    for D in (64, 128):
        for N in DENSE_N:
            q, k, v = make(N, D); do = make(N, D, seed=7, n=1)[0]
            O, grads = ref64(q, k, v, do)
            V = variants()
            fb = {n: fwd_bwd(f, q, k, v, do) for n, f in V.items()}
            fb["ours: K5_CuTe (3xTF32 tensor cores)"] = fwd_bwd(lambda a, b, c: _Ours.apply(a, b, c, None), q, k, v, do)
            for n, f in V.items():
                try:
                    o = f(q, k, v)
                    acc.row("fwd", D, N, n, f"{rel_l2(o, O):.2e}", int((~torch.isfinite(o)).sum()))
                    mem.row("fwd", D, N, n, f"{peak_mib(lambda: f(q, k, v)):.1f}")
                    g = fb[n]()
                    acc.row("fwd+bwd", D, N, n, f"{max(rel_l2(a, b) for a, b in zip(g, grads)):.2e}",
                            sum(int((~torch.isfinite(a)).sum()) for a in g))
                    mem.row("fwd+bwd", D, N, n, f"{peak_mib(fb[n]):.1f}")
                except Exception as e:   # a backend that refuses the shape or dtype
                    acc.row("fwd", D, N, n, f"error: {str(e).splitlines()[0][:80]}", "")
            del O, grads; torch.cuda.empty_cache()
            for rnd in range(ROUNDS):
                for n, f in V.items():
                    try:
                        tim.row(rnd, "fwd", D, N, n, f"{time_ms(lambda: f(q, k, v), iters_for(N)):.4f}")
                        tim.row(rnd, "fwd+bwd", D, N, n, f"{time_ms(fb[n], iters_for(N)):.4f}")
                    except Exception:
                        pass
            log(f"dense d={D} N={N} done")

    # ---------------- sparse (G6): FlexAttention with our block masks
    sacc = Writer("sparse_acc.csv", ["pass", "d", "N", "mask", "variant", "rel_l2_worst"])
    stim = Writer("sparse_time.csv", ["round", "pass", "d", "N", "mask", "density", "variant", "ms"])
    for D in (64, 128):
        for N in SPARSE_N:
            T = (N + 63) // 64
            i = torch.arange(T, device=dev); diff = i[:, None] - i[None, :]
            gen = torch.Generator().manual_seed(0)
            r10 = (torch.rand(T, T, generator=gen) < 0.1); r10.fill_diagonal_(True)
            masks = {"causal": torch.ones(T, T, dtype=torch.bool, device=dev).tril(), "random 10%": r10.to(dev),
                     "sliding window 2": (diff >= 0) & (diff <= 2)}
            q, k, v = make(N, D); do = make(N, D, seed=7, n=1)[0]
            cases = {}
            for mname, bm in masks.items():
                lists = block_lists(bm)
                fbm = create_block_mask(lambda b, h, qi, kv, bm=bm: bm[qi // 64, kv // 64], 1, 1, N, N, BLOCK_SIZE=64)
                ours_f = lambda q, k, v, l=lists: _C.fwd_cute(q, k, v, l[0], l[1])[0]
                flex_f = flex_fp32(fbm)
                cases[mname] = (bm, {"ours: sparse K5_CuTe (+ bwd_cute)": (ours_f, fwd_bwd(lambda a, b, c, l=lists: _Ours.apply(a, b, c, l), q, k, v, do)),
                                     "FlexAttention FP32, same block mask": (flex_f, fwd_bwd(flex_f, q, k, v, do))})
                O, grads = ref64(q, k, v, do, bm)
                for n, (f, fb_) in cases[mname][1].items():
                    sacc.row("fwd", D, N, mname, n, f"{rel_l2(f(q, k, v), O):.2e}")
                    sacc.row("fwd+bwd", D, N, mname, n, f"{max(rel_l2(a, b) for a, b in zip(fb_(), grads)):.2e}")
                del O, grads
            for rnd in range(ROUNDS):
                for mname, (bm, vs) in cases.items():
                    dens = f"{bm.float().mean().item():.4f}"
                    for n, (f, fb_) in vs.items():
                        stim.row(rnd, "fwd", D, N, mname, dens, n, f"{time_ms(lambda: f(q, k, v), iters_for(N)):.4f}")
                        stim.row(rnd, "fwd+bwd", D, N, mname, dens, n, f"{time_ms(fb_, iters_for(N)):.4f}")
            log(f"sparse d={D} N={N} done")
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); print("FAILED", flush=True); sys.exit(1)

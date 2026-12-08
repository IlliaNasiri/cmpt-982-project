"""Block-sparse baseline sweep: FlexAttention (FP32, same 64 x 64 block masks) against ours on every mask of the report.
usage: python -I bench/sparse_flex_sweep.py <out dir>        (SMOKE=1: N = 1024, one round)
Masks: all blocks, random 50 / 25 / 10 %, causal, sliding window (query block i keeps i-2..i), N = 4096, 8192, 16384,
d = 64, 128; forward and forward + backward; error against float64 at N = 4096. Ours = sparse K5_CuTe forward
(fwd_cute) + bwd_cute backward. Same timing protocol as report_bench.py; same CSV schema as industry_compare.py.
"""
import csv, math, os, statistics, sys, time, traceback, warnings
import torch
import torch._dynamo
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

IL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, IL)
from flash_attn import _C
from flash_attn.masks import block_lists

for _k in ("cache_size_limit", "recompile_limit"):   # one compiled graph per (shape, grad mode); see industry_compare.py
    if hasattr(torch._dynamo.config, _k):
        setattr(torch._dynamo.config, _k, 1024)
for _k in ("accumulated_cache_size_limit", "accumulated_recompile_limit"):
    if hasattr(torch._dynamo.config, _k):
        setattr(torch._dynamo.config, _k, 8192)
warnings.filterwarnings("error", message=".*flex_attention called without torch.compile.*")
flex = torch.compile(flex_attention)
OUT = sys.argv[1]
SMOKE = os.environ.get("SMOKE") == "1"
NS = [1024] if SMOKE else [4096, 8192, 16384]
ACC_N = NS[0]
ROUNDS = 1 if SMOKE else 3
dev = "cuda"
OURS, FLEX = "ours: sparse K5_CuTe (+ bwd_cute)", "FlexAttention FP32, same block mask"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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


def masks(N):
    T = (N + 63) // 64
    i = torch.arange(T, device=dev); diff = i[:, None] - i[None, :]

    def rnd(p):
        bm = torch.rand(T, T, generator=torch.Generator().manual_seed(0)) < p
        bm.fill_diagonal_(True)
        return bm.to(dev)
    return {"all blocks": torch.ones(T, T, dtype=torch.bool, device=dev), "random 50%": rnd(0.5), "random 25%": rnd(0.25),
            "random 10%": rnd(0.1), "causal": torch.ones(T, T, dtype=torch.bool, device=dev).tril(),
            "sliding window 2": (diff >= 0) & (diff <= 2)}


def ref64(Q, K, V, dO, bm, chunk=1024):
    q, k, v, do = Q.double(), K.double(), V.double(), dO.double()
    N, D = q.shape; sc = 1 / math.sqrt(D)
    keep = bm.repeat_interleave(64, 0).repeat_interleave(64, 1)[:N, :N]
    s = (q @ k.T * sc).masked_fill(~keep, float("-inf"))
    p = torch.softmax(s, -1); O = p @ v
    dp = do @ v.T; ds = p * (dp - (do * O).sum(-1, keepdim=True))
    return O, (ds @ k * sc, ds.T @ q * sc, p.T @ do)


class _Ours(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, lists):
        o, L = _C.fwd_cute(q, k, v, lists[0], lists[1])
        ctx.save_for_backward(q, k, v, o, L); ctx.lists = lists
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, L = ctx.saved_tensors
        g = _C.bwd_cute(q, k, v, o, L, do.contiguous(), *ctx.lists)
        return g[0], g[1], g[2], None


def main():
    os.makedirs(OUT, exist_ok=True)
    log(f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__}")
    acc = csv.writer(open(os.path.join(OUT, "sparse_acc.csv"), "w", newline=""))
    acc.writerow(["pass", "d", "N", "mask", "variant", "rel_l2_worst"])
    tf = open(os.path.join(OUT, "sparse_time.csv"), "w", newline=""); tim = csv.writer(tf)
    tim.writerow(["round", "pass", "d", "N", "mask", "density", "variant", "ms"])
    for D in (64, 128):
        for N in NS:
            g = torch.Generator(device=dev).manual_seed(0)
            q, k, v, do = (torch.randn(N, D, device=dev, generator=g) for _ in range(4))
            cases = {}
            for mname, bm in masks(N).items():
                lists = block_lists(bm)
                fbm = create_block_mask(lambda b, h, qi, kv, bm=bm: bm[qi // 64, kv // 64], 1, 1, N, N, BLOCK_SIZE=64)
                fw = {OURS: lambda l=lists: _C.fwd_cute(q, k, v, l[0], l[1])[0],
                      FLEX: lambda m=fbm: flex(q[None, None], k[None, None], v[None, None], block_mask=m)[0, 0]}

                def fb(fn):
                    def run():
                        qg, kg, vg = (t.detach().requires_grad_() for t in (q, k, v))
                        return torch.autograd.grad(fn(qg, kg, vg), (qg, kg, vg), do)
                    return run
                bw = {OURS: fb(lambda a, b, c, l=lists: _Ours.apply(a, b, c, l)),
                      FLEX: fb(lambda a, b, c, m=fbm: flex(a[None, None], b[None, None], c[None, None], block_mask=m)[0, 0])}
                cases[mname] = (bm, fw, bw)
                if N == ACC_N:
                    O, grads = ref64(q, k, v, do, bm)
                    for n in (OURS, FLEX):
                        rl = lambda x, r: ((x.double() - r).norm() / r.norm()).item()
                        acc.writerow(["fwd", D, N, mname, n, f"{rl(fw[n](), O):.2e}"])
                        acc.writerow(["fwd+bwd", D, N, mname, n, f"{max(rl(a, b) for a, b in zip(bw[n](), grads)):.2e}"])
            it = 20 if N <= 4096 else 8
            for rnd in range(ROUNDS):
                for mname, (bm, fw, bw) in cases.items():
                    dens = f"{bm.float().mean().item():.4f}"
                    for n in (OURS, FLEX):
                        tim.writerow([rnd, "fwd", D, N, mname, dens, n, f"{time_ms(fw[n], it):.4f}"])
                        tim.writerow([rnd, "fwd+bwd", D, N, mname, dens, n, f"{time_ms(bw[n], it):.4f}"])
                tf.flush()
            log(f"d={D} N={N} done")
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); print("FAILED", flush=True); sys.exit(1)

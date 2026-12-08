"""The report's measurements, from this repo's code only, in one process on one GPU (bench/README_report.md).
usage: python -I bench/report_bench.py <out dir>        (SMOKE=1: one small N, one round)

Sections (all on the same inputs per (N, d); times = median over ROUNDS of the median of `iters` launches):
  dense_fwd   K1-K3 (fwd_v1-v3; K3 at d = 128 with -DBR_ROWS=64, and the 32-row default), v4 (fwd_v4), the K4 -> K5
              ablation builds (fwd_k4_ablate.cu), K5_CuTe (fwd_cute, library default), SDPA, naive (naive.cu), explicit
  dense_bwd   bwd v1-v3, bwd v4 (library default), bwd_cute (tensor cores), SDPA, explicit autograd
              (forward outside the timer, O/lse from K5)
  dense_e2e   forward + backward: K5_CuTe + bwd v4 (= attention()), K5_CuTe + bwd_cute, v4 + bwd v4, SDPA
  sparse_fwd  sparse K5_CuTe, v4 sparse, SDPA + bool mask, dense K5 / v4 references
  sparse_bwd  v4 sparse bwd, bwd_cute sparse, SDPA + mask, explicit masked autograd
  sparse_e2e  sparse K5 + v4 sparse bwd, sparse K5 + bwd_cute, v4 sparse fwd + bwd, SDPA + mask
  order       sparse K5_CuTe, heaviest-first vs natural launch order (causal; random masks as the control)
  bc_sweep    sparse K5_CuTe key-tile size Bc
Accuracy is against a float64 reference computed in row chunks (no N x N fp64 matrix), at N = 4096 and 16384.
Memory is the peak extra allocation of one call on top of what is already allocated (output included).
Block lists / masks are built once outside every timed region.
"""
import csv, math, os, statistics, subprocess, sys, time, traceback
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

OUT = sys.argv[1]
IL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, IL)
from flash_attn import _C as ilc
from flash_attn.masks import block_lists, expand_mask
CSRC = os.path.join(IL, "csrc")

dev = "cuda"
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
DENSE_N = [1024, 2048, 4096, 8192, 16384]  # the proposal names N = 1024, 4096, 8192, 16384
SPARSE_N = [4096, 8192, 16384]
ACC_N = [4096, 16384]
ROUNDS = 3
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:  # quick end-to-end check of the script (builds are cached for the real run)
    DENSE_N, SPARSE_N, ACC_N, ROUNDS = [1024], [1024], [1024], 1
ORDER_N = [1024] if SMOKE else [4096, 8192, 16384]
SWEEP_N = [1024] if SMOKE else [4096, 16384]
CUTE_INC = [CSRC, os.path.join(IL, "third_party", "cutlass", "include")]
K4_BUILDS = [("K4 (CuTe base)", "base", ["NO_PAD", "SYNC_LOAD", "NO_QREG", "NO_SPLITKV"]),
             ("K4 +padding", "pad", ["SYNC_LOAD", "NO_QREG", "NO_SPLITKV"]),
             ("K4 +overlap", "overlap", ["NO_QREG", "NO_SPLITKV"]),
             ("K4 +Q in registers", "qreg", ["NO_SPLITKV"]),
             ("K5_CuTe (ablation build)", "full", []),
             ("K5_CuTe 1 product", "one", ["ONE_PRODUCT"])]


class masks:
    """block masks (T x T bool, T = ceil(N / 64)); random masks use a fixed CPU seed, so every run sees the same mask"""
    @staticmethod
    def all_kept(N, device="cuda"):
        T = (N + 63) // 64
        return torch.ones(T, T, dtype=torch.bool, device=device)

    @staticmethod
    def causal_blocks(N, device="cuda"):
        return masks.all_kept(N, device).tril()

    @staticmethod
    def sliding_window(N, w, device="cuda"):   # query block i keeps key blocks i-w .. i
        i = torch.arange((N + 63) // 64, device=device)
        diff = i[:, None] - i[None, :]
        return (diff >= 0) & (diff <= w)

    @staticmethod
    def random(N, p, seed=0, device="cuda"):   # each block kept with probability p, diagonal always kept
        T = (N + 63) // 64
        bm = torch.rand(T, T, generator=torch.Generator().manual_seed(seed)) < p
        bm.fill_diagonal_(True)
        return bm.to(device)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ builds
def build_v(kind, v, D, flags=()):
    tag = "_".join(f.lstrip("-D").lower().replace("=", "") for f in flags)   # module names: no "="
    return load(name=f"rep_{kind}_v{v}_d{D}{'_' + tag if tag else ''}", sources=[os.path.join(CSRC, f"{kind}_v{v}.cu")],
                extra_cuda_cflags=[f"-DHEAD_DIM={D}", "-O3", *flags], verbose=False)


def build_k4(tag, flags):
    return load(name=f"rep_k4abl_{tag}", sources=[os.path.join(CSRC, "fwd_k4_ablate.cu")], extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"] + [f"-D{f}" for f in flags] + [f"-DK4NS=k4ns_{tag}"],
                extra_include_paths=CUTE_INC, verbose=False)


# ------------------------------------------------------------------ helpers
def make(N, D, seed=0, n=3):
    g = torch.Generator(device=dev).manual_seed(seed)
    return [torch.randn(N, D, device=dev, generator=g).contiguous() for _ in range(n)]


def sdpa(Q, K, V, mask=None):
    return F.scaled_dot_product_attention(Q[None, None], K[None, None], V[None, None], attn_mask=mask)[0, 0]


def explicit(Q, K, V, mask=None):
    s = Q @ K.T / math.sqrt(Q.shape[1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, -1) @ V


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


def peak_mib(fn):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return peak / 2 ** 20


def iters_for(N):
    return 50 if N <= 1024 else 20 if N <= 4096 else 8


def chunk_keep(bm, r0, r1, N):
    """element mask rows r0:r1 x all keys from a (T, T) bool block mask"""
    rows = torch.arange(r0, r1, device=dev) // 64
    cols = torch.arange(N, device=dev) // 64
    return bm[rows][:, cols]


def ref64(Q, K, V, dO=None, bm=None, chunk=1024):
    """float64 O (and dQ, dK, dV for upstream dO), row chunks only; bm = optional (T, T) block mask"""
    q, k, v = Q.double(), K.double(), V.double()
    N, D = q.shape
    sc = 1.0 / math.sqrt(D)
    O = torch.empty_like(q)
    Ls = torch.empty(N, dtype=torch.float64, device=dev)
    for i in range(0, N, chunk):
        s = q[i:i + chunk] @ k.T * sc
        if bm is not None:
            s = s.masked_fill(~chunk_keep(bm, i, min(N, i + chunk), N), float("-inf"))
        Ls[i:i + chunk] = torch.logsumexp(s, -1)
        O[i:i + chunk] = torch.exp(s - Ls[i:i + chunk, None]) @ v
    if dO is None:
        return O, None
    do = dO.double()
    Dv = (do * O).sum(-1)
    dQ, dK, dV = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    for i in range(0, N, chunk):
        s = q[i:i + chunk] @ k.T * sc
        if bm is not None:
            s = s.masked_fill(~chunk_keep(bm, i, min(N, i + chunk), N), float("-inf"))
        p = torch.exp(s - Ls[i:i + chunk, None])
        dp = do[i:i + chunk] @ v.T
        ds = p * (dp - Dv[i:i + chunk, None])
        dQ[i:i + chunk] = ds @ k * sc
        dK += ds.T @ q[i:i + chunk] * sc
        dV += p.T @ do[i:i + chunk]
    return O, (dQ, dK, dV)


def err_row(x, ref):
    x = x.double()
    bad = int((~torch.isfinite(x)).sum().item())
    return [f"{(x - ref).abs().max().item():.3e}", f"{((x - ref).norm() / ref.norm()).item():.3e}",
            f"{((x - ref).abs().max() / ref.abs().max()).item():.3e}", bad]


class Writer:
    def __init__(self, name, header):
        self.f = open(os.path.join(OUT, name), "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(header)

    def row(self, *r):
        self.w.writerow(r); self.f.flush()


# ------------------------------------------------------------------ kernel tables
def fwd_kernels(D, mods, k4mods):
    ks = {"K1 (fwd_v1)": lambda Q, K, V, e=mods[("v1", D)]: e.forward(Q, K, V),
          "K2 (fwd_v2)": lambda Q, K, V, e=mods[("v2", D)]: e.forward(Q, K, V)}
    if D == 64:
        ks["K3 (fwd_v3)"] = lambda Q, K, V, e=mods[("v3", D)]: e.forward(Q, K, V)
    else:
        ks["K3 (fwd_v3, BR_ROWS=64)"] = lambda Q, K, V, e=mods[("v3r64", D)]: e.forward(Q, K, V)
        ks["K3 32 rows (fwd_v3 default)"] = lambda Q, K, V, e=mods[("v3", D)]: e.forward(Q, K, V)
    ks["v4 (fwd_v4)"] = lambda Q, K, V: ilc.fwd(Q, K, V)[0]
    for name, tag, _ in K4_BUILDS:
        if tag == "qreg" and D == 128:
            continue  # Q stays in L1 at d = 128 in every build
        ks[name] = lambda Q, K, V, e=k4mods[tag]: e.forward(Q, K, V)
    ks["K5_CuTe (library fwd_cute)"] = lambda Q, K, V: ilc.fwd_cute(Q, K, V)[0]
    ks["PyTorch SDPA"] = lambda Q, K, V: sdpa(Q, K, V)
    ks["naive (materialized CUDA)"] = lambda Q, K, V, e=mods["naive"]: e.forward(Q, K, V)
    ks["explicit PyTorch"] = lambda Q, K, V: explicit(Q, K, V)
    return ks


def bwd_kernels(D, ilexp, Q, K, V, O, L, dO):
    """closures running only a backward; O, L from K5_CuTe"""
    ks = {}
    for v in (1, 2, 3):
        ks[f"bwd v{v}"] = lambda e=ilexp[("bwd", v, D)]: e.backward(Q, K, V, O, L, dO)
    ks["bwd v4 (library)"] = lambda: ilc.bwd(Q, K, V, O, L, dO)
    ks["bwd_cute (tensor cores)"] = lambda: ilc.bwd_cute(Q, K, V, O, L, dO)
    for name, attn in (("PyTorch SDPA", sdpa), ("explicit autograd", explicit)):
        if name == "explicit autograd" and 4 * Q.shape[0] ** 2 * 6 > 0.7 * torch.cuda.get_device_properties(0).total_memory:
            continue
        qg, kg, vg = (t.clone().requires_grad_() for t in (Q, K, V))
        o = attn(qg, kg, vg)
        ks[name] = lambda o=o, ins=(qg, kg, vg): torch.autograd.grad(o, ins, dO, retain_graph=True)
    return ks


def e2e_kernels(Q, K, V, dO):
    def k5_v4():
        o, L = ilc.fwd_cute(Q, K, V)
        return ilc.bwd(Q, K, V, o, L, dO)

    def k5_cute():
        o, L = ilc.fwd_cute(Q, K, V)
        return ilc.bwd_cute(Q, K, V, o, L, dO)

    def v4_v4():
        o, L = ilc.fwd(Q, K, V)
        return ilc.bwd(Q, K, V, o, L, dO)

    def sd():
        qg, kg, vg = (t.detach().requires_grad_() for t in (Q, K, V))
        return torch.autograd.grad(sdpa(qg, kg, vg), (qg, kg, vg), dO)

    return {"K5_CuTe fwd + bwd v4 (attention())": k5_v4, "K5_CuTe fwd + bwd_cute": k5_cute, "v4 fwd + bwd v4": v4_v4,
            "PyTorch SDPA fwd + bwd": sd}


def sparse_masks(N):
    return [("all blocks", masks.all_kept(N, dev)), ("random 50%", masks.random(N, 0.5, device=dev)),
            ("random 25%", masks.random(N, 0.25, device=dev)), ("random 10%", masks.random(N, 0.1, device=dev)),
            ("causal", masks.causal_blocks(N, dev)), ("sliding window 2", masks.sliding_window(N, 2, dev))]


def sparse_fwd_kernels(N, bm):
    il = block_lists(bm)
    em = expand_mask(bm, N)
    ks = {"sparse K5_CuTe": lambda Q, K, V: ilc.fwd_cute(Q, K, V, il[0], il[1])[0],
          "v4 sparse": lambda Q, K, V: ilc.fwd(Q, K, V, il[0], il[1])[0],
          "PyTorch SDPA + mask": lambda Q, K, V: sdpa(Q, K, V, em)}
    return ks, None, il, em


def sparse_bwd_kernels(Q, K, V, O, L, dO, m, il, em):
    ks = {"v4 sparse bwd": lambda: ilc.bwd(Q, K, V, O, L, dO, *il),
          "bwd_cute sparse": lambda: ilc.bwd_cute(Q, K, V, O, L, dO, *il)}
    for name, attn in (("PyTorch SDPA + mask", sdpa), ("explicit masked autograd", explicit)):
        qg, kg, vg = (t.clone().requires_grad_() for t in (Q, K, V))
        o = attn(qg, kg, vg, em)
        ks[name] = lambda o=o, ins=(qg, kg, vg): torch.autograd.grad(o, ins, dO, retain_graph=True)
    return ks


def sparse_e2e_kernels(Q, K, V, dO, m, il, em):
    def k5_v4():
        o, L = ilc.fwd_cute(Q, K, V, il[0], il[1])
        return ilc.bwd(Q, K, V, o, L, dO, *il)

    def k5_cute():
        o, L = ilc.fwd_cute(Q, K, V, il[0], il[1])
        return ilc.bwd_cute(Q, K, V, o, L, dO, *il)

    def v4_v4():
        o, L = ilc.fwd(Q, K, V, il[0], il[1])
        return ilc.bwd(Q, K, V, o, L, dO, *il)

    def sd():
        qg, kg, vg = (t.detach().requires_grad_() for t in (Q, K, V))
        return torch.autograd.grad(sdpa(qg, kg, vg, em), (qg, kg, vg), dO)

    return {"sparse K5_CuTe fwd + v4 sparse bwd (attention())": k5_v4, "sparse K5_CuTe fwd + bwd_cute": k5_cute,
            "v4 sparse fwd + bwd": v4_v4,
            "PyTorch SDPA + mask fwd + bwd": sd}


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    log(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    mods, k4mods, ilexp = {}, {}, {}
    for D in (64, 128):
        for v in (1, 2, 3):
            mods[(f"v{v}", D)] = build_v("fwd", v, D)
            ilexp[("bwd", v, D)] = build_v("bwd", v, D)
    mods[("v3r64", 128)] = build_v("fwd", 3, 128, ("-DBR_ROWS=64",))
    mods["naive"] = load(name="rep_naive", sources=[os.path.join(CSRC, "naive.cu")], extra_cuda_cflags=["-O3"],
                         extra_include_paths=[CSRC], verbose=False)
    log("built fwd/bwd v1-v3 and naive")
    for name, tag, flags in K4_BUILDS:
        k4mods[tag] = build_k4(tag, flags)
    log("built K4 ablation builds")

    # ---------------- dense forward
    ft = Writer("dense_fwd_time.csv", ["round", "d", "N", "kernel", "ms", "iters"])
    fm = Writer("dense_fwd_mem.csv", ["d", "N", "kernel", "peak_mib"])
    fa_ = Writer("dense_fwd_acc.csv", ["d", "N", "case", "kernel", "max_abs", "rel_l2", "max_rel", "nonfinite"])
    for D in (64, 128):
        ks = fwd_kernels(D, mods, k4mods)
        Q, K, V = make(4096, D)
        log(f"d={D} K5 ablation full build == library fwd_cute bitwise: "
            f"{torch.equal(k4mods['full'].forward(Q, K, V), ilc.fwd_cute(Q, K, V)[0])}")
        for N, case, vs in [(4096, "randn", 1.0), (16384, "randn", 1.0), (4096, "v_x1e6", 1e6)]:
            Q, K, V = make(N, D); V = V * vs
            ref, _ = ref64(Q, K, V)
            for name, fn in ks.items():
                fa_.row(D, N, case, name, *err_row(fn(Q, K, V), ref))
            del ref
        for N in DENSE_N:
            Q, K, V = make(N, D)
            for name, fn in ks.items():
                fm.row(D, N, name, f"{peak_mib(lambda: fn(Q, K, V)):.2f}")
        for rnd in range(ROUNDS):
            for N in DENSE_N:
                Q, K, V = make(N, D)
                for name, fn in ks.items():
                    ft.row(rnd, D, N, name, f"{time_ms(lambda: fn(Q, K, V), iters_for(N)):.4f}", iters_for(N))
            log(f"dense fwd d={D} round {rnd} done")

    # ---------------- dense backward and forward + backward
    bt = Writer("dense_bwd_time.csv", ["round", "d", "N", "kernel", "ms", "iters"])
    bm_ = Writer("dense_bwd_mem.csv", ["d", "N", "kernel", "peak_mib"])
    ba = Writer("dense_bwd_acc.csv", ["d", "N", "kernel", "grad", "max_abs", "rel_l2", "max_rel", "nonfinite"])
    et = Writer("dense_e2e_time.csv", ["round", "d", "N", "kernel", "ms", "iters"])
    em_ = Writer("dense_e2e_mem.csv", ["d", "N", "kernel", "peak_mib"])
    ea = Writer("dense_e2e_acc.csv", ["d", "N", "kernel", "grad", "max_abs", "rel_l2", "max_rel", "nonfinite"])
    for D in (64, 128):
        for N in ACC_N:
            Q, K, V = make(N, D); dO = make(N, D, seed=7, n=1)[0]
            O, L = ilc.fwd_cute(Q, K, V)
            _, grads = ref64(Q, K, V, dO)
            for name, fn in bwd_kernels(D, ilexp, Q, K, V, O, L, dO).items():
                for g, x, r in zip("QKV", fn(), grads):
                    ba.row(D, N, name, "d" + g, *err_row(x, r))
            for name, fn in e2e_kernels(Q, K, V, dO).items():
                for g, x, r in zip("QKV", fn(), grads):
                    ea.row(D, N, name, "d" + g, *err_row(x, r))
            del grads
        for N in DENSE_N:
            Q, K, V = make(N, D); dO = make(N, D, seed=7, n=1)[0]
            O, L = ilc.fwd_cute(Q, K, V)
            for name, fn in bwd_kernels(D, ilexp, Q, K, V, O, L, dO).items():
                bm_.row(D, N, name, f"{peak_mib(fn):.2f}")
            for name, fn in e2e_kernels(Q, K, V, dO).items():
                em_.row(D, N, name, f"{peak_mib(fn):.2f}")
        for rnd in range(ROUNDS):
            for N in DENSE_N:
                Q, K, V = make(N, D); dO = make(N, D, seed=7, n=1)[0]
                O, L = ilc.fwd_cute(Q, K, V)
                for name, fn in bwd_kernels(D, ilexp, Q, K, V, O, L, dO).items():
                    bt.row(rnd, D, N, name, f"{time_ms(fn, iters_for(N)):.4f}", iters_for(N))
                for name, fn in e2e_kernels(Q, K, V, dO).items():
                    et.row(rnd, D, N, name, f"{time_ms(fn, iters_for(N)):.4f}", iters_for(N))
                torch.cuda.empty_cache()
            log(f"dense bwd/e2e d={D} round {rnd} done")

    # ---------------- block-sparse
    hdr = ["round", "d", "N", "mask", "density", "kernel", "ms", "iters"]
    st = Writer("sparse_fwd_time.csv", hdr)
    sbt = Writer("sparse_bwd_time.csv", hdr)
    set_ = Writer("sparse_e2e_time.csv", hdr)
    smem = Writer("sparse_mem.csv", ["pass", "d", "N", "mask", "density", "kernel", "peak_mib"])
    sacc = Writer("sparse_acc.csv", ["pass", "d", "N", "mask", "case", "kernel", "out", "max_abs", "rel_l2", "max_rel", "nonfinite"])
    sbuild = Writer("sparse_list_build.csv", ["N", "mask", "what", "ms"])
    for D in (64, 128):
        for N in SPARSE_N:
            Q, K, V = make(N, D); dO = make(N, D, seed=7, n=1)[0]
            mlist = sparse_masks(N)
            # list-building cost (excluded from all timed regions below)
            for mname, bm in mlist[:4:3]:
                sbuild.row(N, mname, "block_lists", f"{time_ms(lambda: block_lists(bm), 5):.3f}")
            # accuracy
            for mname, bm in mlist:
                ks, m, il, em = sparse_fwd_kernels(N, bm)
                O, grads = ref64(Q, K, V, dO, bm)
                for name, fn in ks.items():
                    sacc.row("fwd", D, N, mname, "randn", name, "O", *err_row(fn(Q, K, V), O))
                Os, Ls = ilc.fwd_cute(Q, K, V, il[0], il[1])
                for name, fn in sparse_bwd_kernels(Q, K, V, Os, Ls, dO, m, il, em).items():
                    for g, x, r in zip("QKV", fn(), grads):
                        sacc.row("bwd", D, N, mname, "randn", name, "d" + g, *err_row(x, r))
                for name, fn in sparse_e2e_kernels(Q, K, V, dO, m, il, em).items():
                    for g, x, r in zip("QKV", fn(), grads):
                        sacc.row("e2e", D, N, mname, "randn", name, "d" + g, *err_row(x, r))
                if N == 4096 and mname == "random 25%":  # input range: V x 1e6
                    V6 = V * 1e6
                    O6, _ = ref64(Q, K, V6, None, bm)
                    for name, fn in ks.items():
                        sacc.row("fwd", D, N, mname, "v_x1e6", name, "O", *err_row(fn(Q, K, V6), O6))
                del O, grads, ks, em
                torch.cuda.empty_cache()
            # memory
            for mname, bm in mlist:
                dens = f"{bm.float().mean().item():.4f}"
                ks, m, il, em = sparse_fwd_kernels(N, bm)
                for name, fn in ks.items():
                    smem.row("fwd", D, N, mname, dens, name, f"{peak_mib(lambda: fn(Q, K, V)):.2f}")
                Os, Ls = ilc.fwd_cute(Q, K, V, il[0], il[1])
                for name, fn in sparse_bwd_kernels(Q, K, V, Os, Ls, dO, m, il, em).items():
                    smem.row("bwd", D, N, mname, dens, name, f"{peak_mib(fn):.2f}")
                for name, fn in sparse_e2e_kernels(Q, K, V, dO, m, il, em).items():
                    smem.row("e2e", D, N, mname, dens, name, f"{peak_mib(fn):.2f}")
                del ks, em
                torch.cuda.empty_cache()
            # time
            for rnd in range(ROUNDS):
                it = iters_for(N)
                st.row(rnd, D, N, "none (dense)", "1.0000", "dense K5_CuTe",
                       f"{time_ms(lambda: ilc.fwd_cute(Q, K, V), it):.4f}", it)
                st.row(rnd, D, N, "none (dense)", "1.0000", "dense v4",
                       f"{time_ms(lambda: ilc.fwd(Q, K, V), it):.4f}", it)
                for mname, bm in mlist:
                    dens = f"{bm.float().mean().item():.4f}"
                    ks, m, il, em = sparse_fwd_kernels(N, bm)
                    for name, fn in ks.items():
                        st.row(rnd, D, N, mname, dens, name, f"{time_ms(lambda: fn(Q, K, V), it):.4f}", it)
                    Os, Ls = ilc.fwd_cute(Q, K, V, il[0], il[1])
                    for name, fn in sparse_bwd_kernels(Q, K, V, Os, Ls, dO, m, il, em).items():
                        sbt.row(rnd, D, N, mname, dens, name, f"{time_ms(fn, it):.4f}", it)
                    for name, fn in sparse_e2e_kernels(Q, K, V, dO, m, il, em).items():
                        set_.row(rnd, D, N, mname, dens, name, f"{time_ms(fn, it):.4f}", it)
                    del ks, em
                    torch.cuda.empty_cache()
                log(f"sparse d={D} N={N} round {rnd} done")
    # ---------------- heaviest-first vs natural launch order (sparse K5_CuTe)
    ow = Writer("order_time.csv", ["round", "d", "N", "mask", "density", "order", "ms", "iters"])
    for D in (64, 128):
        for N in ORDER_N:
            Q, K, V = make(N, D)
            ms_ = {"causal": masks.causal_blocks(N, dev), "random 10%": masks.random(N, 0.1, device=dev),
                   "random 50%": masks.random(N, 0.5, device=dev)}
            lists = {k: block_lists(bm)[:2] for k, bm in ms_.items()}
            for k, (qp, qi) in lists.items():   # the order changes no block's arithmetic
                a, b = ilc.fwd_cute(Q, K, V, qp, qi, 0, True), ilc.fwd_cute(Q, K, V, qp, qi, 0, False)
                assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (D, N, k)
            for rnd in range(ROUNDS):
                for k, (qp, qi) in lists.items():
                    dens = f"{ms_[k].float().mean().item():.4f}"
                    for order, hf in (("heaviest first", True), ("natural", False)):
                        ow.row(rnd, D, N, k, dens, order,
                               f"{time_ms(lambda: ilc.fwd_cute(Q, K, V, qp, qi, 0, hf), iters_for(N)):.4f}", iters_for(N))
            log(f"order d={D} N={N} done")

    # ---------------- sparse key-tile size (Bc) sweep (sparse K5_CuTe)
    sw = Writer("bc_sweep_time.csv", ["round", "d", "N", "mask", "density", "Bc", "ms", "iters"])
    for D, bcs in ((64, (32, 64)), (128, (16, 32))):
        for N in SWEEP_N:
            Q, K, V = make(N, D)
            lists = {k: (bm, block_lists(bm)[:2]) for k, bm in sparse_masks(N)}
            for rnd in range(ROUNDS):
                for k, (bm, (qp, qi)) in lists.items():
                    dens = f"{bm.float().mean().item():.4f}"
                    for bc in bcs:
                        sw.row(rnd, D, N, k, dens, bc,
                               f"{time_ms(lambda: ilc.fwd_cute(Q, K, V, qp, qi, bc), iters_for(N)):.4f}", iters_for(N))
            log(f"Bc sweep d={D} N={N} done")
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
        sys.exit(1)

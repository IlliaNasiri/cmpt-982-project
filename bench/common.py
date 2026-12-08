"""Shared benchmark helpers: timing, memory, experiment loading, SDPA wrappers, reference results, JSON output."""
import glob, json, os, re, statistics, sys
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from flash_attn import reference   # noqa: E402  (the materialized PyTorch attention, used as "explicit")

MiB = 1024 ** 2
SIZES = [256, 1024, 4096, 16384]


# ---------------------------------------------------------------- inputs, timing, memory
def make(N, d, n=3, seed=0):
    """n random (N, d) fp32 CUDA matrices."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(N, d, device="cuda", generator=g) for _ in range(n)]


def iters_for(N):
    return 50 if N <= 1024 else 20 if N <= 4096 else 8


def time_ms(fn, iters):
    """Median CUDA-event time of fn() in ms."""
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
    """Peak extra GPU memory (MiB) of one fn() call, on top of what is already allocated (output included)."""
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return peak / MiB


def fits(N, copies):
    """Would `copies` N x N fp32 matrices fit in 70% of GPU memory? (guards the explicit-attention baseline)"""
    return 4 * N * N * copies < 0.7 * torch.cuda.get_device_properties(0).total_memory


# ---------------------------------------------------------------- csrc/<kind>_v1..v3.cu (v4 is the library)
def experiments(kind):
    """{label: path} of the benchmark-only versions csrc/<kind>_v1..v3.cu, labels from the file names."""
    paths = sorted(glob.glob(os.path.join(ROOT, "csrc", f"{kind}_v[123].cu")))
    return {os.path.basename(p)[:-3]: p for p in paths}


def load_experiment(path, d, *flags):
    name = f"exp_{os.path.basename(path)[:-3]}_d{d}"
    return load(name=name, sources=[path], extra_cuda_cflags=[f"-DHEAD_DIM={d}", "-O3", *flags], verbose=False)


# ---------------------------------------------------------------- PyTorch baselines
def sdpa(q, k, v, backend=None, attn_mask=None):
    """PyTorch scaled_dot_product_attention on (N, d) tensors; backend=None lets PyTorch choose."""
    q, k, v = (t[None, None] for t in (q, k, v))
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)[0, 0]
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)[0, 0]


def backward_fn(out, inputs, dout):
    """Closure running only the backward pass of an already computed `out`."""
    return lambda: torch.autograd.grad(out, inputs, dout, retain_graph=True)


def ground_truth(q, k, v, dout=None):
    """fp64 explicit attention (N <= 4096), else PyTorch SDPA in fp32. Returns (O, [dQ, dK, dV]) in fp32."""
    if q.shape[0] <= 4096:
        qs = [t.double().requires_grad_() for t in (q, k, v)]
        o = reference(*qs)
    else:
        qs = [t.clone().requires_grad_() for t in (q, k, v)]
        o = sdpa(*qs)
    grads = torch.autograd.grad(o, qs, dout.to(o.dtype)) if dout is not None else None
    return o.detach().float(), grads and [g.float() for g in grads]


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


# ---------------------------------------------------------------- results
def gpu_slug():
    return re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name().lower()).strip("_")


def results_dir():
    path = os.path.join(ROOT, "results", gpu_slug())
    os.makedirs(path, exist_ok=True)
    return path


def save_json(name, rows):
    """Write results/<gpu>/<name>.json: {'gpu', 'torch', 'rows': [...]}; each row is one measurement."""
    path = os.path.join(results_dir(), name + ".json")
    with open(path, "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": rows}, f, indent=1)
    print(f"wrote {path}")


def print_table(rows, d, key, fmt, title):
    """One line per N, one column per variant, for head dim d."""
    rows = [r for r in rows if r["d"] == d]
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    print(f"\n== d = {d}: {title} ==")
    print(f"{'N':>6} " + " ".join(f"{v:>16}" for v in variants))
    for N in sorted({r["N"] for r in rows}):
        cell = {r["variant"]: r[key] for r in rows if r["N"] == N}
        print(f"{N:>6} " + " ".join(f"{fmt.format(cell[v]) if cell.get(v) is not None else '-':>16}" for v in variants))

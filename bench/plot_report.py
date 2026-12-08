"""Report plots from a report_bench.py run.
usage: python3 bench/plot_report.py <out dir>  -> PNGs in <out dir>/plots/"""
import csv, os, statistics, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
SUPP = sys.argv[2] if len(sys.argv) > 2 else None
PL = os.path.join(OUT, "plots"); os.makedirs(PL, exist_ok=True)


def rows(d, name):
    p = os.path.join(d, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def med(d, name, keys, val="ms"):
    acc = defaultdict(list)
    for r in rows(d, name):
        acc[tuple(r[k] for k in keys)].append(float(r[val]))
    return {k: statistics.median(v) for k, v in acc.items()}


def resolve(names, present):
    """kernel names may differ between runs (final_bench vs report_bench): match by prefix"""
    out = []
    for n in names:
        hit = [p for p in present if p == n] or [p for p in present if p.startswith(n)]
        if hit and hit[0] not in out:
            out.append(hit[0])
    return out


def lines_vs_n(name, kernels, title, fname, val="ms", ylabel="time (ms)", src=None, keys=("d", "N", "kernel")):
    data = med(src or OUT, name, list(keys), val) if val == "ms" else {
        tuple(r[k] for k in keys): float(r[val]) for r in rows(src or OUT, name)}
    kernels = resolve(kernels, list(dict.fromkeys(k[2] for k in data)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, d in zip(axes, ("64", "128")):
        for k in kernels:
            pts = sorted((int(key[1]), v) for key, v in data.items() if key[0] == d and key[2] == k)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=k,
                        linewidth=2.6 if "K5" in k or "cute" in k else 1.3)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("sequence length N"); ax.set_ylabel(ylabel); ax.set_title(f"{title}, d = {d}")
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(PL, fname), dpi=150); plt.close(fig)
    print("wrote", fname)


FWD = ["K1", "K2", "K3 (", "K3", "K4 (CuTe base)", "K5_CuTe (repo r3tc)", "K5_CuTe (library", "PyTorch SDPA", "naive (materialized CUDA)", "explicit PyTorch"]
lines_vs_n("dense_fwd_time.csv", FWD, "Forward time", "fwd_time.png")
lines_vs_n("dense_fwd_mem.csv", ["K5_CuTe (repo r3tc)", "K5_CuTe (library", "PyTorch SDPA", "naive (materialized CUDA)", "explicit PyTorch"],
           "Forward extra memory", "fwd_memory.png", val="peak_mib", ylabel="extra memory (MiB)")
BWD = ["bwd v1", "bwd v2", "bwd v3", "bwd v4 (library)", "bwd_cute", "PyTorch SDPA", "explicit autograd"]
lines_vs_n("dense_bwd_time.csv", BWD, "Backward time", "bwd_time.png")
lines_vs_n("dense_bwd_mem.csv", ["bwd v4 (library)", "bwd_cute", "PyTorch SDPA", "explicit autograd"],
           "Backward extra memory", "bwd_memory.png", val="peak_mib", ylabel="extra memory (MiB)")
lines_vs_n("dense_e2e_time.csv", ["K5_CuTe fwd + bwd v4", "K5_CuTe fwd + bwd_cute", "Illia v4 fwd + bwd v4", "v4 fwd + bwd v4", "PyTorch SDPA fwd + bwd"],
           "Forward + backward time", "e2e_time.png")

# sparse: time vs fraction of blocks kept, N = 16384
for name, kernels, fname, title in (
        ("sparse_fwd_time.csv", ["sparse K5_CuTe", "Illia v4 sparse", "v4 sparse", "PyTorch SDPA + mask"], "sparse_fwd.png", "Block-sparse forward"),
        ("sparse_bwd_time.csv", ["Illia v4 sparse bwd", "v4 sparse bwd", "bwd_cute sparse", "core A11 (dQ pass)", "PyTorch SDPA + mask"], "sparse_bwd.png", "Block-sparse backward"),
        ("sparse_e2e_time.csv", ["sparse K5_CuTe fwd + v4 sparse bwd", "sparse K5_CuTe fwd + bwd_cute", "PyTorch SDPA + mask fwd + bwd"], "sparse_e2e.png", "Block-sparse forward + backward")):
    data = med(OUT, name, ["d", "N", "mask", "density", "kernel"])
    kernels = resolve(kernels, list(dict.fromkeys(k[4] for k in data)))
    k5name = next((k for k in kernels if k.startswith("sparse K5_CuTe")), None)
    N = str(max(int(k[1]) for k in data))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, d in zip(axes, ("64", "128")):
        for k in kernels:
            pts = sorted((float(key[3]), v, key[2]) for key, v in data.items()
                         if key[0] == d and key[1] == N and key[4] == k and key[2].startswith(("random", "all", "sliding")))
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=k, linewidth=2.6 if "K5" in k else 1.3)
        dense = [v for key, v in data.items() if key[0] == d and key[1] == N and key[4] == k5name and key[2] == "all blocks"]
        if dense:
            xs = [0.012, 1.0]
            ax.plot(xs, [dense[0] * x for x in xs], "k:", label="ideal (time ∝ blocks kept)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("fraction of 64×64 blocks kept"); ax.set_ylabel("time (ms)"); ax.set_title(f"{title}, N = {N}, d = {d}")
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(PL, fname), dpi=150); plt.close(fig)
    print("wrote", fname)

SUPP = SUPP or (OUT if os.path.exists(os.path.join(OUT, "order_time.csv")) else None)
if SUPP:
    data = med(SUPP, "order_time.csv", ["d", "N", "mask", "order"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, d in zip(axes, ("64", "128")):
        for m, c in (("causal", "C0"), ("random 10%", "C1"), ("random 50%", "C2")):
            for order, ls in (("heaviest first", "-"), ("natural", "--")):
                pts = sorted((int(k[1]), v) for k, v in data.items() if k[0] == d and k[2] == m and k[3] == order)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker="o", color=c, label=f"{m}, {order}")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("sequence length N"); ax.set_ylabel("time (ms)")
        ax.set_title(f"Sparse K5_CuTe launch order, d = {d}"); ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "sparse_order.png"), dpi=150); plt.close(fig)
    print("wrote sparse_order.png")

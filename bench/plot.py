"""Plots from results/<gpu>/{fwd,bwd,sparse}.json into PNGs next to them.   python bench/plot.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import results_dir

OUT = results_dir()


def load(name):
    with open(os.path.join(OUT, name + ".json")) as f:
        return json.load(f)["rows"]


def series(rows, d, variant, x, y):
    pts = sorted((r[x], r[y]) for r in rows if r["d"] == d and r["variant"] == variant)
    return [p[0] for p in pts], [p[1] for p in pts]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    print("wrote", os.path.join(OUT, name))


def lines(axes, rows, y, ylabel, x="N"):
    """One panel per head dim, one line per variant (log-log)."""
    for ax, d in zip(axes, (64, 128)):
        for variant in dict.fromkeys(r["variant"] for r in rows):
            xs, ys = series(rows, d, variant, x, y)
            if xs:
                ax.plot(xs, ys, "o-", label=variant, linewidth=2.5 if variant.startswith(("v4", "cute")) else 1.2)
        ax.set(xscale="log", yscale="log", xlabel=x, ylabel=ylabel, title=f"d = {d}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)


fwd, bwd = load("fwd"), load("bwd")
for name, rows in (("fwd", fwd), ("bwd", bwd)):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lines(axes, rows, "ms", f"{name} time (ms)")
    save(fig, f"{name}_time.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for row, (name, rows) in zip(axes, (("fwd", fwd), ("bwd", bwd))):
    lines(row, rows, "mib", f"{name} extra memory (MiB)")
save(fig, "memory.png")

sparse = load("sparse")
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (d, N) in zip(axes.flat, [(d, N) for d in (64, 128) for N in (4096, 16384)]):
    for i, variant in enumerate(("library_fwd", "library_fwd_bwd", "sdpa_fwd", "sdpa_fwd_bwd")):
        for pattern, style in (("random", "o-"), ("window", "s--")):
            pts = sorted((r["density"], r["ms"]) for r in sparse if (r["d"], r["N"], r["variant"]) == (d, N, variant)
                         and r["pattern"] in (pattern, "dense"))
            ax.plot(*zip(*pts), style, label=f"{variant} ({pattern})", color=f"C{i}")
    ax.set(xscale="log", yscale="log", xlabel="block density", ylabel="time (ms)", title=f"d = {d}, N = {N}")
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=6)
save(fig, "sparse.png")

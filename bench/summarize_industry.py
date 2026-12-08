"""Tables and the roofline from an industry_compare.py run.   python3 bench/summarize_industry.py <results dir>
Roofs (measured on an RTX 2000 Ada, roofs_a10.txt): FFMA 13.35, TF32 mma 28.0, FP16/BF16 mma 56.0 TFLOP/s,
DRAM copy 206.5 GB/s, L2-resident copy >= 954 GB/s."""
import csv, os, statistics, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
ROOF = dict(ffma=13.35, tf32=28.0, tf32x3=28.0 / 3, fp16=56.0, dram=206.5, l2=954.0)
OURS = "ours: K5_CuTe (3xTF32 tensor cores)"


def rows(n):
    return list(csv.DictReader(open(os.path.join(R, n))))


def med(n, keys):
    a = defaultdict(list)
    for r in rows(n):
        a[tuple(r[k] for k in keys)].append(float(r["ms"]))
    return {k: statistics.median(v) for k, v in a.items()}


L = []
w = L.append
env = open(os.path.join(R, "env.txt")).read().strip().replace("\n", " · ")
w("# Our kernels against industry FP32-attention options, RTX 2000 Ada\n")
w(f"`{env}` · secb1013-d10, GPU idle at start and end. Times: median of 3 interleaved rounds. Error: worst "
  "relative L2 against float64 (forward: O; forward + backward: worst of dQ, dK, dV). Inputs and outputs are FP32 "
  "for every row; the cast rows include the casts.\n")

# ---- dense
T = med("dense_time.csv", ["pass", "d", "N", "variant"])
A = {(r["pass"], r["d"], r["N"], r["variant"]): r["rel_l2_worst"] for r in rows("dense_acc.csv")}
M = {(r["pass"], r["d"], r["N"], r["variant"]): float(r["peak_mib"]) for r in rows("dense_mem.csv")}
variants = list(dict.fromkeys(r["variant"] for r in rows("dense_acc.csv")))
for pas, title in (("fwd", "Forward"), ("fwd+bwd", "Forward + backward")):
    for N in sorted({r["N"] for r in rows("dense_time.csv")}, key=int):
        w(f"## {title}, N = {N}\n")
        w("| Variant | d=64 ms | our speedup | d=128 ms | our speedup | rel. L2 error (64 / 128) | extra MiB (64 / 128) |")
        w("|---|---|---|---|---|---|---|")
        for v in variants:
            c = []
            for d in ("64", "128"):
                t, o = T.get((pas, d, N, v)), T.get((pas, d, N, OURS))
                c += [f"{t:.2f}" if t else "–", f"{t / o:.2f}×" if t and o else "–"]
            e = " / ".join(A.get((pas, d, N, v), "–") for d in ("64", "128"))
            m = " / ".join(f"{M[(pas, d, N, v)]:.0f}" if (pas, d, N, v) in M else "–" for d in ("64", "128"))
            w(f"| {v} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {e} | {m} |")
        w("\n'our speedup' = this variant's time / ours (above 1 = ours is faster).\n")

# ---- sparse (G6)
S = med("sparse_time.csv", ["pass", "d", "N", "mask", "variant"])
SA = {(r["pass"], r["d"], r["N"], r["mask"], r["variant"]): r["rel_l2_worst"] for r in rows("sparse_acc.csv")}
dens = {(r["N"], r["mask"]): float(r["density"]) for r in rows("sparse_time.csv")}
w("## Block-sparse (G6): ours against FlexAttention with the same 64 × 64 block masks\n")
w("| pass | d | N | mask | kept | ours ms | FlexAttention ms | Flex / ours | error ours / Flex |")
w("|---|---|---|---|---|---|---|---|---|")
for (pas, d, N, m, v), t in sorted(S.items(), key=lambda x: (x[0][0], int(x[0][1]), x[0][3])):
    if not v.startswith("ours"):
        continue
    fv = "FlexAttention FP32, same block mask"
    tf = S.get((pas, d, N, m, fv))
    w(f"| {pas} | {d} | {N} | {m} | {100 * dens[(N, m)]:.1f}% | {t:.3f} | {tf:.3f} | {tf / t:.2f}× | "
      f"{SA.get((pas, d, N, m, v), '–')} / {SA.get((pas, d, N, m, fv), '–')} |")
w("")

# ---- G2
G = defaultdict(list)
for r in rows("g2_time.csv"):
    G[(r["d"], int(r["N"]), r["kernel"])].append(float(r["ms"]))
G = {k: statistics.median(v) for k, v in G.items()}
w("## G2: throughput as K and V outgrow the 24 MB L2\n")
w("Useful TFLOP/s = 4·N²·d / time (the same count for every kernel). Roof = the kernel's tensor-core peak "
  f"(3xTF32 {ROOF['tf32x3']:.2f}, 1xTF32 {ROOF['tf32']:.1f} TFLOP/s).\n")
w("| d | N | K and V (MiB) | in L2? | K5 (3xTF32) TFLOP/s | % of roof | 1-product (1xTF32) TFLOP/s | % of roof | worst-case DRAM GB/s for 1-product |")
w("|---|---|---|---|---|---|---|---|---|")
for d in ("64", "128"):
    for N in sorted({k[1] for k in G}):
        a, b = G.get((d, N, "K5_CuTe (3xTF32)")), G.get((d, N, "K5 1-product (1xTF32)"))
        if not a:
            continue
        fl = 4 * N * N * int(d)
        kv = 2 * N * int(d) * 4 / 2 ** 20
        up = (N // 128) * N * int(d) * 8
        w(f"| {d} | {N} | {kv:.0f} | {'yes' if kv < 24 else 'no'} | {fl / a / 1e9:.2f} | {100 * fl / a / 1e9 / ROOF['tf32x3']:.0f}% | "
          f"{fl / b / 1e9:.2f} | {100 * fl / b / 1e9 / ROOF['tf32']:.0f}% | {up / (b * 1e-3) / 1e9:.0f} |")
w("\nThe last column assumes no L2 reuse at all (every 128-row block re-reads K and V from DRAM); real traffic is "
  "lower, so it is an upper bound on the bandwidth the 1-product build would need.\n")

# ---- roofline plot
INK, MUTED, GRID, SURF = "#0b0b0b", "#6b6a64", "#e4e3de", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
xs = [1, 1e5]
for ax, d in zip(axes, ("64", "128")):
    xx = [10 ** (i / 40) for i in range(0, 201)]
    for name, peak, ls in (("FP16/BF16 mma 56.0", ROOF["fp16"], "-"), ("TF32 mma 28.0", ROOF["tf32"], "-"),
                           ("FFMA 13.35", ROOF["ffma"], ":"), ("3xTF32 useful 9.33", ROOF["tf32x3"], "-")):
        ax.plot(xx, [min(peak, x * ROOF["dram"] / 1e3) for x in xx], color=MUTED, lw=1, ls=ls)   # min(peak, AI x BW)
        ax.text(9e4, peak * 1.04, name, ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.plot(xx, [x * ROOF["dram"] / 1e3 for x in xx], color=INK, lw=1.2)
    ax.plot(xx, [x * ROOF["l2"] / 1e3 for x in xx], color=INK, lw=1, ls="--")
    ax.text(1.3, 1.3 * ROOF["dram"] / 1e3 * 1.15, "DRAM 206.5 GB/s", rotation=36, fontsize=8, color=INK)
    ax.text(1.3, 1.3 * ROOF["l2"] / 1e3 * 1.15, "L2 copy ≥ 954 GB/s", rotation=36, fontsize=8, color=INK)
    pts = [("K5_CuTe (3xTF32)", "#e87ba4", 128), ("K5 1-product (1xTF32)", "#2a78d6", 128)]
    for kern, col, rows_cta in pts:
        for N, mk in ((16384, "o"), (65536, "s")):
            t = G.get((d, N, kern))
            if not t:
                continue
            fl = 4 * N * N * int(d)
            lo_b, hi_b = 16 * N * int(d), (N // rows_cta) * N * int(d) * 8
            y = fl / t / 1e9
            ax.plot([fl / hi_b, fl / lo_b], [y, y], color=col, lw=2.2, solid_capstyle="round")
            ax.plot([fl / hi_b], [y], marker=mk, color=col, ms=7, mec=SURF, mew=1.2)
            if N == 16384:
                ax.annotate(kern, (fl / lo_b, y), textcoords="offset points", xytext=(-4, 6), ha="right", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 1e5); ax.set_ylim(0.2, 90)
    ax.set_xlabel("arithmetic intensity (useful FLOP per DRAM byte)")
    ax.set_title(f"Roofline, forward, d = {d}", loc="left", color=INK)
    ax.grid(True, which="major", color=GRID, lw=0.8)
axes[0].set_ylabel("useful TFLOP/s (4·N²·d / time)")
fig.text(0.01, 0.01, "Bars: intensity from the worst case (marker: every 128-row block re-reads K and V from DRAM) to "
         "compulsory traffic only (Q, K, V, O once); circle N = 16384 (K, V in the 24 MB L2), square N = 65536 (not).\n"
         "DRAM bytes are bounded, not measured (Nsight Compute is admin-only on the lab PCs). Roofs measured on the "
         "same card: FFMA, TF32 and FP16 mma peaks, DRAM copy bandwidth, L2-resident copy.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(R, "roofline.png"), dpi=150)
open(os.path.join(R, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
print(os.path.join(R, "SUMMARY.md"))

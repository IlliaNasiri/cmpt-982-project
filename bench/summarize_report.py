"""Report tables from a report_bench.py run.   python3 bench/summarize_report.py <out dir>  -> <out dir>/SUMMARY.md"""
import csv, os, statistics, sys
from collections import defaultdict

OUT = sys.argv[1]


def rows(name):
    p = os.path.join(OUT, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def med_time(name, keys):
    """median over rounds of ms, keyed by the given columns"""
    acc = defaultdict(list)
    for r in rows(name):
        acc[tuple(r[k] for k in keys)].append(float(r["ms"]))
    return {k: statistics.median(v) for k, v in acc.items()}


def spread(name, keys):
    acc = defaultdict(list)
    for r in rows(name):
        acc[tuple(r[k] for k in keys)].append(float(r["ms"]))
    return {k: (max(v) - min(v)) / statistics.median(v) for k, v in acc.items()}


def mem(name, keys):
    return {tuple(r[k] for k in keys): float(r["peak_mib"]) for r in rows(name)}


def order(name, col="kernel"):
    return list(dict.fromkeys(r[col] for r in rows(name)))


def pick(d, *names):
    """the first of several kernel names present in a dict keyed by (..., kernel)"""
    for n in names:
        for k in d:
            if k[-1] == n:
                return n
    return names[0]


def f(x, nd=2):
    if x is None:
        return "–"
    return f"{x:.{nd}f}" if x < 100 else f"{x:.1f}"


L = []
w = L.append
w(f"# Report tables ({os.path.basename(os.path.normpath(OUT))})\n")
for fn in ("env_start.txt", "env_end.txt"):
    p = os.path.join(OUT, fn)
    if os.path.exists(p):
        w(f"`{fn}`: " + " · ".join(x.strip() for x in open(p) if x.strip()) + "\n")
w("Times: median over 3 rounds of the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024) launches, "
  "after 3 warm-up launches. Memory: peak extra allocation of one call. Error: against a float64 reference "
  "(row chunks). Masks and block lists are built outside every timed region.\n")

# ---------------- dense forward
T = med_time("dense_fwd_time.csv", ["d", "N", "kernel"])
SP = spread("dense_fwd_time.csv", ["d", "N", "kernel"])
M = mem("dense_fwd_mem.csv", ["d", "N", "kernel"])
A = {(r["d"], r["N"], r["case"], r["kernel"]): r for r in rows("dense_fwd_acc.csv")}
K = order("dense_fwd_time.csv")
NS = sorted({int(r["N"]) for r in rows("dense_fwd_time.csv")})
NB = str(max(NS)) if NS else "16384"
w(f"## 1. Dense forward, N = {NB}\n")
w("| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | rel. L2 err (64 / 128) | max abs err (64 / 128) | V×1e6 rel. L2 (64 / 128) | extra MiB (64 / 128) | round spread (64 / 128) |")
w("|---|---|---|---|---|---|---|---|---|---|")
for k in K:
    c = []
    for d in ("64", "128"):
        t = T.get((d, NB, k)); s = T.get((d, NB, "PyTorch SDPA"))
        c += [f(t), f"{s / t:.2f}×" if t and s else "–"]
    acc = lambda d, case, col: A.get((d, NB if case == "randn" else "4096", case, k), {}).get(col, "–")
    e = " / ".join(acc(d, "randn", "rel_l2") for d in ("64", "128"))
    ma = " / ".join(acc(d, "randn", "max_abs") for d in ("64", "128"))
    big = " / ".join(acc(d, "v_x1e6", "rel_l2") + ("" if acc(d, "v_x1e6", "nonfinite") in ("0", "–") else " (non-finite!)")
                     for d in ("64", "128"))
    m = " / ".join(f(M.get((d, NB, k)), 1) for d in ("64", "128"))
    sp = " / ".join(f"{100 * SP[(d, NB, k)]:.1f}%" if (d, NB, k) in SP else "–" for d in ("64", "128"))
    w(f"| {k} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {e} | {ma} | {big} | {m} | {sp} |")
w("")
for d in ("64", "128"):
    w(f"**Dense forward vs N, d = {d}** (ms)\n")
    w("| Kernel | " + " | ".join(str(n) for n in NS) + " |")
    w("|---|" + "---|" * len(NS))
    for k in K:
        w(f"| {k} | " + " | ".join(f(T.get((d, str(n), k)), 3) for n in NS) + " |")
    w("")


def grad_table(title, tname, mname, aname):
    T = med_time(tname, ["d", "N", "kernel"])
    M = mem(mname, ["d", "N", "kernel"])
    errs = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows(aname):
        e = errs[(r["d"], r["N"], r["kernel"])]
        e[0] = max(e[0], float(r["rel_l2"])); e[1] = max(e[1], float(r["max_rel"])); e[2] += int(r["nonfinite"])
    K = order(tname)
    NS = sorted({int(r["N"]) for r in rows(tname)})
    if not NS:
        return
    NB = str(max(NS))
    base = "PyTorch SDPA" if "PyTorch SDPA" in K else "PyTorch SDPA fwd + bwd"
    w(f"## {title}, N = {NB}\n")
    w("| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |")
    w("|---|---|---|---|---|---|---|---|")
    for k in K:
        c = []
        for d in ("64", "128"):
            t = T.get((d, NB, k)); s = T.get((d, NB, base))
            c += [f(t), f"{s / t:.2f}×" if t and s else "–"]
        e = " / ".join(f"{errs[(d, NB, k)][0]:.1e}" + (" NONFINITE" if errs[(d, NB, k)][2] else "") if (d, NB, k) in errs else "–" for d in ("64", "128"))
        mr = " / ".join(f"{errs[(d, NB, k)][1]:.1e}" if (d, NB, k) in errs else "–" for d in ("64", "128"))
        m = " / ".join(f(M.get((d, NB, k)), 1) for d in ("64", "128"))
        w(f"| {k} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {e} | {mr} | {m} |")
    w("")
    for d in ("64", "128"):
        w(f"**{title} vs N, d = {d}** (ms)\n")
        w("| Kernel | " + " | ".join(str(n) for n in NS) + " |")
        w("|---|" + "---|" * len(NS))
        for k in K:
            w(f"| {k} | " + " | ".join(f(T.get((d, str(n), k)), 3) for n in NS) + " |")
        w("")


grad_table("2. Dense backward (forward outside the timer; O, L from K5_CuTe)", "dense_bwd_time.csv", "dense_bwd_mem.csv", "dense_bwd_acc.csv")
grad_table("3. Dense forward + backward", "dense_e2e_time.csv", "dense_e2e_mem.csv", "dense_e2e_acc.csv")

# ---------------- sparse
SM = {(r["pass"], r["d"], r["N"], r["mask"], r["kernel"]): float(r["peak_mib"]) for r in rows("sparse_mem.csv")}
SA = defaultdict(lambda: [0.0, 0])
for r in rows("sparse_acc.csv"):
    e = SA[(r["pass"], r["d"], r["N"], r["mask"], r["case"], r["kernel"])]
    e[0] = max(e[0], float(r["rel_l2"])); e[1] += int(r["nonfinite"])
NSs = sorted({int(r["N"]) for r in rows("sparse_fwd_time.csv")})
for sec, (tname, pas) in enumerate((("sparse_fwd_time.csv", "fwd"), ("sparse_bwd_time.csv", "bwd"),
                                    ("sparse_e2e_time.csv", "e2e")), start=4):
    T = med_time(tname, ["d", "N", "mask", "kernel"])
    dens = {(r["N"], r["mask"]): float(r["density"]) for r in rows(tname)}
    K = [k for k in order(tname) if not k.startswith("dense ")]
    masks_ = [m for m in order(tname, "mask") if m != "none (dense)"]
    for N in map(str, NSs):
        for d in ("64", "128"):
            w(f"## {sec}. Block-sparse {pas}, N = {N}, d = {d}\n")
            hdr = "| Mask | kept | ideal × | " + " | ".join(f"{k} ms" for k in K)
            if pas == "fwd":
                n5, n4 = pick(T, "sparse K5_CuTe (new)", "sparse K5_CuTe"), pick(T, "Illia v4 sparse", "v4 sparse")
                # dense references from the dense-forward section: its rounds agree to ~1%, while the dense calls
                # timed inside the sparse section follow the masked-SDPA calls and drift by up to ~15%
                DF = med_time("dense_fwd_time.csv", ["d", "N", "kernel"])
                dk5 = DF.get((d, N, pick(DF, "K5_CuTe (repo r3tc)", "K5_CuTe (library fwd_cute)")))
                dv4 = DF.get((d, N, pick(DF, "Illia v4 (library)", "v4 (fwd_v4)")))
                a5 = T.get((d, N, "all blocks", n5))
                hdr += " | sparse K5 × dense K5 | v4 sparse × dense v4"
                w(f"Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe "
                  f"{f(dk5, 3)} ms, v4 {f(dv4, 3)} ms. Speedups within ~5% of the ideal are at the ideal within "
                  "measurement noise.\n")
            w(hdr + " | rel. L2 err (worst) | extra MiB |")
            w("|---|---|---|" + "---|" * len(K) + ("---|---|" if pas == "fwd" else "") + "---|---|")
            for m in masks_:
                de = dens.get((N, m), 0)
                cells = [f(T.get((d, N, m, k)), 3) for k in K]
                extra = ""
                if pas == "fwd":
                    s5 = T.get((d, N, m, n5)); s4 = T.get((d, N, m, n4))
                    extra = f" | {dk5 / s5:.2f}×" if dk5 and s5 else " | –"
                    extra += f" | {dv4 / s4:.2f}×" if dv4 and s4 else " | –"
                errs = "; ".join(f"{k.split(' (')[0]}: {SA[(pas, d, N, m, 'randn', k)][0]:.1e}"
                                 + (" NONFINITE" if SA[(pas, d, N, m, 'randn', k)][1] else "")
                                 for k in K if (pas, d, N, m, "randn", k) in SA)
                mm = "; ".join(f"{k.split(' (')[0]}: {f(SM[(pas, d, N, m, k)], 0)}" for k in K if (pas, d, N, m, k) in SM)
                w(f"| {m} | {100 * de:.1f}% | {1 / de:.1f}× | " + " | ".join(cells) + extra + f" | {errs} | {mm} |")
            w("")
# ---------------- block-sparse baseline: FlexAttention with the same 64 x 64 block masks (industry_compare run)
FX = os.path.join(os.path.dirname(os.path.normpath(OUT)), "sparse_flex")   # bench/sparse_flex_sweep.py: every mask
if not os.path.exists(os.path.join(FX, "sparse_time.csv")):
    FX = os.path.join(os.path.dirname(os.path.normpath(OUT)), "industry_compare")
if os.path.exists(os.path.join(FX, "sparse_time.csv")):
    ft = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(FX, "sparse_time.csv"))):
        ft[(r["pass"], r["d"], r["N"], r["mask"], r["variant"])].append(float(r["ms"]))
    ft = {k: statistics.median(v) for k, v in ft.items()}
    fa = {}   # error per (pass, d, mask, variant), from whichever N the run checked (N = 4096 in sparse_flex)
    for r in csv.DictReader(open(os.path.join(FX, "sparse_acc.csv"))):
        fa[(r["pass"], r["d"], r["mask"], r["variant"])] = (r["rel_l2_worst"], r["N"])
    fd = {(r["N"], r["mask"]): float(r["density"]) for r in csv.DictReader(open(os.path.join(FX, "sparse_time.csv")))}
    ours, fl = "ours: sparse K5_CuTe (+ bwd_cute)", "FlexAttention FP32, same block mask"
    w("## Block-sparse baseline: FlexAttention with the same 64 × 64 block masks\n")
    w("FlexAttention (`torch.compile(flex_attention)`, FP32, default compile mode) skips masked blocks too, so it is the "
      f"block-sparse baseline. Ours = sparse K5_CuTe forward, + bwd_cute backward, timed in the same paired run "
      f"(`../{os.path.basename(FX)}/`, same machine and evening; compare ratios, not absolute times across sections). "
      "Error = worst relative L2 against float64, checked at the N given.\n")
    w("| pass | d | N | mask | kept | ours ms | FlexAttention ms | FlexAttention / ours | rel. L2 error, ours / Flex (at N) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for (pas, d, N, m, v), t in sorted(ft.items(), key=lambda x: (x[0][0], int(x[0][1]), int(x[0][2]), -fd[(x[0][2], x[0][3])])):
        if v != ours:
            continue
        tf = ft.get((pas, d, N, m, fl))
        eo, ef = fa.get((pas, d, m, ours), ("–", "")), fa.get((pas, d, m, fl), ("–", ""))
        w(f"| {pas} | {d} | {N} | {m} | {100 * fd[(N, m)]:.1f}% | {t:.3f} | {tf:.3f} | {tf / t:.2f}× | "
          f"{eo[0]} / {ef[0]} ({eo[1]}) |")
    w("")
rr = [r for r in rows("sparse_acc.csv") if r["case"] == "v_x1e6"]
if rr:
    w("**Input range, sparse forward, V × 1e6 (N = 4096, random 25%)**\n")
    w("| d | Kernel | rel. L2 | non-finite |")
    w("|---|---|---|---|")
    for r in rr:
        w(f"| {r['d']} | {r['kernel']} | {r['rel_l2']} | {r['nonfinite']} |")
    w("")
lb = rows("sparse_list_build.csv")
if lb:
    w("**Block-list build time (excluded above)**: " + "; ".join(f"N={r['N']} {r['mask']} {r['what']} {r['ms']} ms" for r in lb) + "\n")
# ---------------- launch order and Bc sweep (report_bench.py / supp_bench.py)
SUPP = sys.argv[2] if len(sys.argv) > 2 else OUT
O = med_time(os.path.join(os.path.relpath(SUPP, OUT), "order_time.csv"), ["d", "N", "mask", "order"]) if os.path.exists(os.path.join(SUPP, "order_time.csv")) else {}
if O:
    w("## 7. Sparse K5_CuTe launch order: heaviest first vs natural\n")
    w("Same kernel, same blocks; only the order the query blocks are launched in changes (outputs bit-identical).\n")
    w("| d | N | mask | heaviest first ms | natural ms | natural / heaviest first |")
    w("|---|---|---|---|---|---|")
    for (d, N, m, o), v in sorted(O.items(), key=lambda x: (int(x[0][0]), x[0][2], int(x[0][1]))):
        if o == "heaviest first":
            n = O[(d, N, m, "natural")]
            w(f"| {d} | {N} | {m} | {v:.3f} | {n:.3f} | {n / v:.3f}× |")
    w("")
B = med_time(os.path.join(os.path.relpath(SUPP, OUT), "bc_sweep_time.csv"), ["d", "N", "mask", "Bc"]) if os.path.exists(os.path.join(SUPP, "bc_sweep_time.csv")) else {}
if B:
    w("## 8. Sparse K5_CuTe key-tile size (Bc) sweep\n")
    w("| d | N | mask | " + "Bc a ms | Bc b ms | b / a |")
    w("|---|---|---|---|---|---|")
    for d, (a, b) in (("64", ("32", "64")), ("128", ("16", "32"))):
        for (dd, N, m, bc), v in sorted(B.items(), key=lambda x: (int(x[0][1]), x[0][2])):
            if dd == d and bc == a and (dd, N, m, b) in B:
                vb = B[(dd, N, m, b)]
                w(f"| {d} | {N} | {m} | Bc={a}: {v:.3f} | Bc={b}: {vb:.3f} | {vb / v:.3f}× |")
    w("")
open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L))
print(os.path.join(OUT, "SUMMARY.md"))

"""Which kernel does PyTorch's FP32 scaled_dot_product_attention (SDPA) run, and does it use tensor cores?
Our baseline is "PyTorch SDPA in FP32"; this script shows what that baseline is on the GPU it runs on.

    python -I bench/sdpa_backend_check.py [out_dir]          (needs a CUDA GPU; cuobjdump from the CUDA toolkit)

It checks five things and writes them to <out_dir>/sdpa_backend_check.md (default results/<gpu>/):
  1. PyTorch's TF32 switches for FP32 matmuls (they are off by default, so any TF32 below is SDPA's own choice).
  2. Which SDPA backends accept FP32 inputs: the FlashAttention backend accepts only FP16/BF16.
  3. The CUDA kernels SDPA launches for FP32 forward and backward (torch.profiler).
  4. Tensor-core instructions in those kernels (cuobjdump SASS of libtorch_cuda.so): HMMA.1688.F32.TF32 is the
     sm_80+ TF32 tensor-core MMA; FFMA is a plain FP32 fused multiply-add. Our kernels are counted the same way.
  5. An accuracy fingerprint against float64: one TF32 product per multiply (cuBLAS with TF32 on) gives ~1e-3
     relative error; three TF32 products (3xTF32, as CUTLASS's OpMultiplyAddFastF32 does) give ~1e-6, the same as
     FP32. SDPA lands at the 3xTF32 level.
The PyTorch source line behind it (aten/src/ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h,
DefaultGemmType for float on Sm80+) is quoted in bench/README_report.md.
"""
import glob, math, os, re, shutil, subprocess, sys
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
lines = []


def out(s=""):
    print(s, flush=True)
    lines.append(s)


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]


def rel_l2(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


def ref64(q, k, v):
    q, k, v = q.double(), k.double(), v.double()
    return torch.softmax(q @ k.T / math.sqrt(q.shape[1]), -1) @ v


gpu = torch.cuda.get_device_name()
slug = re.sub(r"[^a-z0-9]+", "_", gpu.lower()).strip("_")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", slug)
os.makedirs(OUT, exist_ok=True)
cap = torch.cuda.get_device_capability()
out(f"# PyTorch FP32 SDPA backend check\n")
out(f"GPU {gpu} (sm_{cap[0]}{cap[1]}), torch {torch.__version__}, CUDA {torch.version.cuda}\n")

# ---- 1. TF32 switches
out("## 1. PyTorch TF32 switches for FP32 matmuls\n")
out(f"- `torch.backends.cuda.matmul.allow_tf32` = {torch.backends.cuda.matmul.allow_tf32}")
out(f"- `torch.get_float32_matmul_precision()` = {torch.get_float32_matmul_precision()!r}")
out(f"- `torch.backends.cudnn.allow_tf32` = {torch.backends.cudnn.allow_tf32} (convolutions only)\n")

# ---- 2. backends that accept FP32
out("## 2. SDPA backends that accept the inputs (N = 1024, d = 64, batch 1, one head)\n")
out("| backend | float32 | float16 |")
out("|---|---|---|")
names = [("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION), ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
         ("CUDNN_ATTENTION", getattr(SDPBackend, "CUDNN_ATTENTION", None)), ("MATH", SDPBackend.MATH)]
import warnings
for name, be in names:
    if be is None:
        continue
    row = []
    for dt in (torch.float32, torch.float16):
        q, k, v = (torch.randn(1024, 64, device="cuda", dtype=dt) for _ in range(3))
        try:
            with warnings.catch_warnings(), sdpa_kernel(be):
                warnings.simplefilter("ignore")
                sdpa(q, k, v); torch.cuda.synchronize()
            row.append("runs")
        except RuntimeError as e:
            row.append("refused")
    out(f"| {name} | {row[0]} | {row[1]} |")
out("")

# ---- 3. kernels launched by default FP32 SDPA
out("## 3. CUDA kernels launched by default FP32 SDPA (torch.profiler)\n")
launched = {}
for d in (64, 128):
    q, k, v, do = (torch.randn(4096, d, device="cuda") for _ in range(4))
    for pas in ("forward", "backward"):
        qg, kg, vg = (t.clone().requires_grad_() for t in (q, k, v))
        o = sdpa(qg, kg, vg)
        run = (lambda: sdpa(q, k, v)) if pas == "forward" else (lambda: torch.autograd.grad(o, (qg, kg, vg), do, retain_graph=True))
        run(); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            run(); torch.cuda.synchronize()
        ks = sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})
        main = [n for n in ks if "fmha" in n or "attention" in n.lower() or "flash" in n.lower()]
        launched[(d, pas)] = main
        out(f"- d = {d}, {pas}: " + ", ".join(f"`{n[:110]}`" for n in (main or ks)))
out("")

# ---- 4. SASS instruction counts
out("## 4. Tensor-core instructions in the SASS (cuobjdump)\n")
cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
libdir = os.path.join(os.path.dirname(torch.__file__), "lib")
libtorch = os.path.join(libdir, "libtorch_cuda.so")


def sass_counts(lib, fun, archs):
    """SASS opcode counts of one kernel, from the first arch in `archs` whose code contains it"""
    for arch in archs:
        r = subprocess.run([cuobjdump, "-sass", "-arch", arch, "-fun", fun, lib], capture_output=True, text=True)
        if "Function :" not in r.stdout:   # (cuobjdump also warns "not found" for every other code segment)
            continue
        t = r.stdout
        return dict(tf32_hmma=len(re.findall(r"HMMA\.1688\.F32\.TF32", t)), any_hmma=len(re.findall(r"\bHMMA\.", t)),
                    ffma=len(re.findall(r"\bFFMA\b", t)), arch=arch)
    return None


def mangled_names(lib, *patterns):
    """mangled names in a shared library's string table that contain every pattern (host-side stubs and guard
    variables excluded; cuobjdump resolves only the kernels themselves)"""
    r = subprocess.run(["strings", "-n", "10", lib], capture_output=True, text=True)
    return sorted({s for s in r.stdout.split() if s.startswith("_Z") and not s.startswith(("_ZGV", "_ZZ"))
                   and "__device_stub__" not in s and all(p in s for p in patterns)})


def archs_in(lib):
    r = subprocess.run([cuobjdump, "-lelf", lib], capture_output=True, text=True)
    return sorted(set(re.findall(r"sm_(\d+)", r.stdout)), key=int)


if not os.path.exists(cuobjdump):
    out("cuobjdump not found: add the CUDA toolkit's bin directory to PATH to run this section.\n")
else:
    archs = archs_in(libtorch)
    mine = cap[0] * 10 + cap[1]
    # the GPU runs its own arch's SASS, else the newest same-major arch below it (sm_89 runs sm_86 code); PyTorch
    # builds some kernels only for a few archs, so look in that order
    order = [f"sm_{mine}"] + [f"sm_{a}" for a in sorted((int(a) for a in archs), reverse=True)
                              if int(a) < mine and int(a) // 10 == cap[0]]
    out(f"libtorch_cuda.so embeds SASS for sm_{', sm_'.join(archs)}. This GPU runs, in order of preference: "
        f"{', '.join(order)}.\n")
    out("| kernel | SASS arch it runs | HMMA.1688.F32.TF32 | all HMMA | FFMA |")
    out("|---|---|---|---|---|")
    seen = set()
    for key, names_ in launched.items():
        for demangled in names_:
            short = re.sub(r"\(.*", "", demangled).split("::")[-1].split("<")[0]
            if short in seen:
                continue
            seen.add(short)
            c = next(filter(None, (sass_counts(libtorch, m, order) for m in mangled_names(libtorch, short))), None)
            if c:
                out(f"| PyTorch `{short}` | {c['arch']} | {c['tf32_hmma']} | {c['any_hmma']} | {c['ffma']} |")
            else:
                out(f"| PyTorch `{short}` | not found in {', '.join(order)} | – | – | – |")
    ours = glob.glob(os.path.join(ROOT, "flash_attn", "_C*.so"))
    if ours:
        for pats, label in ((("fwd_r3tc_kernel",), "ours: K5_CuTe forward (fwd_cute)"), (("r3tcb",), "ours: bwd_cute"),
                            (("fwd_v4_cu", "fwd_kernel"), "ours: fwd v4"), (("bwd_v4_cu", "bwd_kernel"), "ours: bwd v4")):
            tot, n = dict(tf32_hmma=0, any_hmma=0, ffma=0), 0
            for m in mangled_names(ours[0], *pats):
                c = sass_counts(ours[0], m, order)
                if c:   # skips host-side names that are not kernels
                    n += 1
                    for kk in tot:
                        tot[kk] += c[kk]
            if n:
                out(f"| {label} ({n} kernel instantiations, summed) | sm_{mine} | {tot['tf32_hmma']} | "
                    f"{tot['any_hmma']} | {tot['ffma']} |")
    out("")

# ---- 5. accuracy fingerprint
out("## 5. Accuracy fingerprint (relative L2 error against float64, N = 4096, randn inputs)\n")
out("| implementation | d = 64 | d = 128 |")
out("|---|---|---|")
rows = {}
for d in (64, 128):
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(4096, d, device="cuda", generator=g) for _ in range(3))
    ref = ref64(q, k, v)
    with sdpa_kernel(SDPBackend.MATH):
        rows.setdefault("SDPA, MATH backend (plain FP32)", []).append(rel_l2(sdpa(q, k, v), ref))
    rows.setdefault("SDPA, default backend (FP32)", []).append(rel_l2(sdpa(q, k, v), ref))
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True   # explicit attention with 1xTF32 cuBLAS matmuls
    rows.setdefault("explicit softmax(QKᵀ)V, cuBLAS 1xTF32", []).append(rel_l2(torch.softmax(q @ k.T / math.sqrt(d), -1) @ v, ref))
    torch.backends.cuda.matmul.allow_tf32 = old
    rows.setdefault("explicit softmax(QKᵀ)V, cuBLAS FP32", []).append(rel_l2(torch.softmax(q @ k.T / math.sqrt(d), -1) @ v, ref))
    try:
        from flash_attn import _C
        rows.setdefault("ours: K5_CuTe (3xTF32)", []).append(rel_l2(_C.fwd_cute(q, k, v)[0], ref))
        rows.setdefault("ours: fwd v4 (FP32 CUDA cores)", []).append(rel_l2(_C.fwd(q, k, v)[0], ref))
    except ImportError:
        pass
for name, (a, b) in rows.items():
    out(f"| {name} | {a:.1e} | {b:.1e} |")
out("\nReading: 1xTF32 is ~1e-3 to 1e-4; FP32 and 3xTF32 are ~1e-6. Default SDPA sits with FP32/3xTF32, and its")
out("kernel is full of TF32 tensor-core MMAs (section 4), so it is 3xTF32 on tensor cores, not plain FP32 CUDA cores.")

path = os.path.join(OUT, "sdpa_backend_check.md")
open(path, "w").write("\n".join(lines) + "\n")
print("wrote", path)

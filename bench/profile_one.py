"""One launch of one kernel, for Nsight Compute.
    python bench/profile_one.py lib_fwd|lib_bwd|experiments/<variant>.cu  [d=64]  [N=4096]
    ncu --set full -o profile python bench/profile_one.py lib_fwd 64 4096
Backward targets first run the library forward (to get O and lse); select the kernel with ncu -k or --launch-skip."""
import sys
import torch
from common import ROOT, load_experiment, make
from flash_attn import _C

target = sys.argv[1]
d = int(sys.argv[2]) if len(sys.argv) > 2 else 64
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
q, k, v = make(N, d)
if target == "lib_fwd":
    launch = lambda: _C.fwd(q, k, v)
else:
    do = make(N, d, 1, seed=7)[0]
    o, lse = _C.fwd(q, k, v)
    if target == "lib_bwd":
        launch = lambda: _C.bwd(q, k, v, o, lse, do)
    else:
        ext = load_experiment(f"{ROOT}/{target}", d, "-lineinfo")
        launch = (lambda: ext.backward(q, k, v, o, lse, do)) if "bwd_" in target else (lambda: ext.forward(q, k, v))
torch.cuda.synchronize()
launch()
torch.cuda.synchronize()
print("done")

"""Runs ONE launch of the kernel so Nsight Compute (ncu) can profile it.
Usage: python profile_one.py [D] [N] [source]   e.g.  python profile_one.py 64 4096 flash_ext2.cu
"""
import os, sys, torch
from torch.utils.cpp_extension import load

D = int(sys.argv[1]) if len(sys.argv) > 1 else 64
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
src = sys.argv[3] if len(sys.argv) > 3 else "flash_ext.cu"
here = os.path.dirname(os.path.abspath(__file__))
ext = load(name=f"prof_{src.split('.')[0]}_d{D}", sources=[os.path.join(here, src)],
           extra_cuda_cflags=[f"-DHEAD_DIM={D}", "-O3", "-lineinfo"], verbose=False)
Q, K, V = (torch.randn(N, D, device="cuda") for _ in range(3))
torch.cuda.synchronize()
ext.forward(Q, K, V)          # the one launch ncu will capture
torch.cuda.synchronize()
print("done")

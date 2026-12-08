"""Builds the CUDA extension flash_attn._C.   pip install -e . --no-build-isolation
Set TORCH_CUDA_ARCH_LIST (e.g. 8.9) to compile for one architecture only.
fwd_cute.cu and bwd_cute.cu need the CUTLASS headers: git submodule update --init third_party/cutlass"""
import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

CUTLASS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "cutlass", "include")
if not os.path.isdir(os.path.join(CUTLASS, "cute")):
    raise SystemExit("CUTLASS headers missing: run  git submodule update --init third_party/cutlass")

setup(
    name="flash_attn",
    packages=["flash_attn"],
    ext_modules=[CUDAExtension(
        "flash_attn._C",
        ["csrc/fwd_v4.cu", "csrc/fwd_cute.cu", "csrc/bwd_v4.cu", "csrc/bwd_cute.cu", "csrc/bindings.cpp"],
        include_dirs=[CUTLASS],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--expt-relaxed-constexpr"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)

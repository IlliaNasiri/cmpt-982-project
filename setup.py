"""Builds the CUDA extension flash_attn._C.   pip install -e . --no-build-isolation
Set TORCH_CUDA_ARCH_LIST (e.g. 8.9) to compile for one architecture only."""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="flash_attn",
    packages=["flash_attn"],
    ext_modules=[CUDAExtension(
        "flash_attn._C",
        ["csrc/fwd_v4.cu", "csrc/bwd_v4.cu", "csrc/bindings.cpp"],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)

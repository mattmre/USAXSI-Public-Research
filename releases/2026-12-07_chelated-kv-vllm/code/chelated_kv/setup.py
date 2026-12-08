"""Build script for the three zero-spill paged CUDA extensions in chelated_kv."""
from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup

SKIP_CUDA = os.environ.get("CHELATED_KV_SKIP_CUDA", "0") == "1"


def _get_extensions():
    if SKIP_CUDA:
        return [], {}
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0;8.6;8.9;9.0;10.0;12.0+PTX"

    nvcc_flags = ["-O3", "--use_fast_math", "-lineinfo", "-Xptxas=-v"]
    cxx_flags = ["-O3", "-std=c++17"]

    exts = [
        CUDAExtension(
            name="chelated_kv._inv4_v2_cuda",
            sources=["csrc/inv4_v2_cuda.cu"],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        ),
        CUDAExtension(
            name="chelated_kv._e8_paged_cuda",
            sources=["csrc/e8_paged_attention.cu"],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        ),
        CUDAExtension(
            name="chelated_kv._d4_q16_smem_lut_cuda",
            sources=["csrc/d4_q16_smem_lut.cu"],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        ),
    ]
    return exts, {"build_ext": BuildExtension}


ext_modules, cmdclass = _get_extensions()

setup(
    name="chelated-kv",
    version="1.0.0",
    description="Zero-metadata pre-RoPE key-phase correction and 2.69-bit E8 lattice PagedAttention for vLLM 0.34.0",
    long_description=(Path(__file__).parent / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=["chelated_kv", "chelated_kv.vllm_plugin"],
    package_dir={"chelated_kv": ".", "chelated_kv.vllm_plugin": "vllm_plugin"},
    package_data={"chelated_kv": ["csrc/*.cu"]},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)

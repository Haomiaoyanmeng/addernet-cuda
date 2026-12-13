import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def _set_default_arch():
    """Pick a sensible TORCH_CUDA_ARCH_LIST when the user did not set one.

    CUDA 11.7 (and older) does not know sm_89, so a device-arch build fails; fall
    back to sm_86 + forward-compatible PTX (the driver JITs it for newer GPUs).
    """
    if os.environ.get("TORCH_CUDA_ARCH_LIST"):
        return
    try:
        if not torch.cuda.is_available():
            raise RuntimeError
        cap = torch.cuda.get_device_capability(0)
        arch = f"{cap[0]}.{cap[1]}"
        cuda_ver = tuple(int(v) for v in (torch.version.cuda or "0.0").split(".")[:2])
        if cap[0] == 8 and cap[1] == 9 and cuda_ver <= (11, 7):
            arch = "8.6+PTX"
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    except Exception:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")


_set_default_arch()

setup(
    name="addernet-cuda",
    version="0.1.0",
    description="Fast CUDA kernels for AdderNet (L1-distance convolution)",
    packages=["adder2d"],
    ext_modules=[
        CUDAExtension(
            "adder2d_cuda",
            ["csrc/adder_bindings.cpp", "csrc/adder_forward.cu", "csrc/adder_backward.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.8",
)

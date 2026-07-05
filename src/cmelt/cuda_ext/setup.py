from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

import sys
import warnings

if CUDA_HOME is None:
    warnings.warn(
        "CUDA_HOME is not set. The CUDA extension will not be built. "
        "Install CUDA Toolkit and set CUDA_HOME to enable GPU acceleration."
    )
    # Create a dummy extension that won't compile
    ext_modules = []
else:
    # Check for nvcc
    import subprocess
    try:
        result = subprocess.run(
            [CUDA_HOME + "/bin/nvcc", "--version"],
            capture_output=True, text=True, timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        warnings.warn("nvcc not found. CUDA extension will not be built.")
        ext_modules = []
    else:
        ext_modules = [
            CUDAExtension(
                name="cmelt.cuda_ext._C",
                sources=[
                    "bindings.cpp",
                    "groupwise_int8_linear.cu",
                    "groupwise_int4_linear.cu",
                    "groupwise_int6_linear.cu",
                ],
                # Enable fast math for better performance
                extra_compile_args={
                    "cxx": ["/O2", "/std:c++17"],
                    "nvcc": [
                        "-O3",
                        "--use_fast_math",
                        "-arch=sm_75",
                        "--expt-extended-lambda",
                        "-allow-unsupported-compiler",
                    ],
                },
            ),
        ]

setup(
    name="cmelt-cuda-ext",
    version="0.1.0",
    description="Custom CUDA kernels for C-MELT-QG group-wise int8 packing",
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)

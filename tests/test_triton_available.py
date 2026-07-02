"""
Quick test to verify Triton is available and works.

On Windows, Triton compilation fails due to MinGW `\\?\` long-path bug.
This test is marked xfail on Windows (detected via sys.platform).
"""
import sys
import torch
import pytest


@pytest.mark.xfail(
    sys.platform == "win32",
    reason="MinGW gcc cannot handle Windows \\?\ long-path prefix",
    strict=False,
)
def test_triton_basic():
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)

    n = 1024
    x = torch.randn(n, device="cuda", dtype=torch.float16)
    y = torch.randn(n, device="cuda", dtype=torch.float16)
    output = torch.zeros(n, device="cuda", dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(n, 1024),)
    add_kernel[grid](x, y, output, n, BLOCK_SIZE=1024)
    assert torch.allclose(x + y, output, atol=1e-6), f"Max diff: {(x+y-output).abs().max().item()}"
    print(f"Triton {triton.__version__}: basic kernel OK")

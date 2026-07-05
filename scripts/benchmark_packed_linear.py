"""
Benchmark PackedIntLinear backends on synthetic Qwen3-4B-sized shapes.

Measures:
    - Latency (mean of 100 iters after 10 warmup)
    - Peak CUDA memory
    - Output error vs FP16 reference
    - Checkpoint tensor size (packed weights)

Shapes (Qwen3-4B):
    - q_proj/k_proj/v_proj/o_proj: (2560, 2560)
    - gate_proj/up_proj/down_proj: (9728, 2560)
    - lm_head: (151936, 2560)

Configs tested per bit width (8, 6, 4):
    1. torch reference: F.linear with FP16 weight
    2. PackedIntLinear (backend=torch_dequant, use_dequant_cache=False)
    3. PackedIntLinear (backend=cuda_groupwise_int8) if available
"""
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.quant import PackedIntLinear, pack_weight, unpack_weight


_GS = 32  # group size for all benchmarks


def make_linear(out_f, in_f, bias=True, device="cuda"):
    """Create a random FP16 Linear module."""
    m = nn.Linear(in_f, out_f, bias=bias, device=device, dtype=torch.float16)
    return m


def make_packed(base, bits=8, backend="torch_dequant", use_dequant_cache=False):
    """Create a PackedIntLinear from a base linear module."""
    gs = _GS
    return PackedIntLinear(
        base, bits=bits, group_size=gs, symmetric=False,
        backend=backend, use_dequant_cache=use_dequant_cache,
    )


def benchmark_linear(linear_fn, x, name, num_warmup=10, num_iters=100):
    """Benchmark a linear function."""
    # Warmup
    for _ in range(num_warmup):
        _ = linear_fn(x)
    torch.cuda.synchronize()

    # Measure
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(num_iters):
        y = linear_fn(x)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 1024**2

    avg_ms = elapsed / num_iters * 1000
    return avg_ms, peak, y


def compute_error(ref, test):
    """Compute max absolute error and relative error."""
    if ref.shape != test.shape:
        test = test.reshape(ref.shape)
    max_abs = (ref - test).abs().max().item()
    rel = max_abs / (ref.abs().max().item() + 1e-12)
    return max_abs, rel


def run_benchmark_shape(out_f, in_f, batch_tokens, desc, bits, num_warmup=10, num_iters=100):
    """Run benchmark for a specific shape and bit width."""
    label = f"{desc} bits={bits}"
    print(f"\n  --- {label} ---")

    base = make_linear(out_f, in_f)
    x = torch.randn(batch_tokens, in_f, device="cuda", dtype=torch.float16)

    # 1. FP16 reference
    def ref_fn(x):
        return F.linear(x, base.weight, base.bias)
    ref_ms, ref_peak, ref_y = benchmark_linear(ref_fn, x, "FP16", num_warmup, num_iters)

    # 2. torch_dequant no cache
    p_nocache = make_packed(base, bits=bits, backend="torch_dequant", use_dequant_cache=False)
    def nocache_fn(x):
        return p_nocache(x)
    nc_ms, nc_peak, nc_y = benchmark_linear(nocache_fn, x, "Torch+NoCache", num_warmup, num_iters)

    # 3. cuda_groupwise_int8 (works for bits 4,6,8)
    has_cuda_ext = False
    cu_ms = cu_peak = cu_y = None
    try:
        p_cuda = make_packed(base, bits=bits, backend="cuda_groupwise_int8", use_dequant_cache=False)
        has_cuda_ext = p_cuda._backend_resolved == "cuda_groupwise_int8"
    except Exception:
        pass
    if has_cuda_ext:
        def cuda_fn(x):
            return p_cuda(x)
        cu_ms, cu_peak, cu_y = benchmark_linear(cuda_fn, x, "CUDA_GW", num_warmup, num_iters)

    # Compute errors
    e2_max, e2_rel = compute_error(ref_y, nc_y)
    cu_err_max = cu_err_rel = None
    if has_cuda_ext and cu_y is not None:
        cu_err_max, cu_err_rel = compute_error(ref_y, cu_y)

    # Print results
    print(f"    {'Backend':<22} {'Latency(ms)':<14} {'Peak(MB)':<12} {'Err(abs)':<12} {'Err(rel)':<12}")
    print(f"    {'FP16 ref':<22} {ref_ms:<14.3f} {ref_peak:<12.1f} {'N/A':<12} {'N/A':<12}")
    print(f"    {'Torch+NoCache':<22} {nc_ms:<14.3f} {nc_peak:<12.1f} {e2_max:<12.6f} {e2_rel:<12.6f}")
    if has_cuda_ext:
        print(f"    {'CUDA_GW':<22} {cu_ms:<14.3f} {cu_peak:<12.1f} {cu_err_max:<12.6f} {cu_err_rel:<12.6f}")

    # Record weight sizes
    n_groups = (in_f + _GS - 1) // _GS
    if bits == 4:
        weight_bytes = p_nocache.weight_packed.numel()  # uint8
        weight_shape = str(tuple(p_nocache.weight_packed.shape))
    else:
        weight_bytes = p_nocache.weight_packed.numel()  # uint8 (or int8)
        weight_shape = str(tuple(p_nocache.weight_packed.shape))
    scale_bytes = p_nocache.scale.numel() * 2
    zp_bytes = (p_nocache.zero_point.numel() * p_nocache.zero_point.element_size()
                if p_nocache.zero_point is not None else 0)
    checkpoint_bytes = weight_bytes + scale_bytes + zp_bytes
    original_fp16_bytes = out_f * in_f * 2

    result = {
        "desc": desc,
        "bits": bits,
        "out_f": out_f, "in_f": in_f, "batch_tokens": batch_tokens,
        "weight_shape": weight_shape,
        "checkpoint_bytes": checkpoint_bytes,
        "original_fp16_bytes": original_fp16_bytes,
        "compression_ratio": original_fp16_bytes / checkpoint_bytes if checkpoint_bytes > 0 else 0,
        "backends": {
            "fp16": {"latency_ms": ref_ms, "peak_mb": ref_peak},
            "torch_nocache": {"latency_ms": nc_ms, "peak_mb": nc_peak, "err_max": e2_max, "err_rel": e2_rel},
        },
    }
    if has_cuda_ext:
        result["backends"]["cuda_gw"] = {"latency_ms": cu_ms, "peak_mb": cu_peak, "err_max": cu_err_max, "err_rel": cu_err_rel}

    del base, p_nocache, x
    torch.cuda.empty_cache()
    return result


def run_benchmark(out_f, in_f, batch_tokens, desc, num_warmup=10, num_iters=100):
    """Run benchmark across all bit widths."""
    print(f"\n{'='*70}")
    print(f"Shape: {desc} ({out_f}, {in_f}), batch_tokens={batch_tokens}")
    print(f"{'='*70}")
    results = {}
    for bits in [8, 6, 4]:
        r = run_benchmark_shape(out_f, in_f, batch_tokens, desc, bits, num_warmup, num_iters)
        results[bits] = r
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_warmup", type=int, default=10)
    parser.add_argument("--num_iters", type=int, default=100)
    parser.add_argument("--small", action="store_true", help="Run only small shapes")
    args = parser.parse_args()

    print(f"PackedIntLinear Backend Benchmark")
    print(f"  Warmup: {args.num_warmup}, Iters: {args.num_iters}")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    print(f"  Triton: {torch.__version__}")

    # Qwen3-4B relevant shapes
    shapes = [
        (2560, 2560, "qkv_proj (2560x2560)"),
        (9728, 2560, "gate/up_proj (9728x2560)"),
        (2560, 9728, "down_proj (2560x9728)"),
    ]
    if not args.small:
        shapes += [
            (151936, 2560, "lm_head (151936x2560)"),
        ]

    batch_sizes = [1, 8]
    all_results = []

    for out_f, in_f, desc in shapes:
        for bs in batch_sizes:
            r = run_benchmark(out_f, in_f, bs, f"{desc} bs={bs}",
                              args.num_warmup, args.num_iters)
            all_results.append(r)

    # Print latency comparison table
    print(f"\n{'='*100}")
    print("LATENCY (ms) — torch_nocache vs cuda_gw across bits")
    print(f"{'='*100}")
    print(f"  {'Shape':<30} {'BS':<5} {'FP16':<10} {'8t_NoC':<10} {'8_CUDA':<10} {'6t_NoC':<10} {'6_CUDA':<10} {'4t_NoC':<10} {'4_CUDA':<10}")
    for r_group in all_results:
        r8 = r_group[8]
        r6 = r_group[6]
        r4 = r_group[4]
        b = r8["batch_tokens"]
        s = r8["desc"]
        fp16 = f"{r8['backends']['fp16']['latency_ms']:<10.3f}"
        t8 = f"{r8['backends']['torch_nocache']['latency_ms']:<10.3f}"
        t6 = f"{r6['backends']['torch_nocache']['latency_ms']:<10.3f}"
        t4 = f"{r4['backends']['torch_nocache']['latency_ms']:<10.3f}"
        cu8 = f"{r8['backends']['cuda_gw']['latency_ms']:<10.3f}" if "cuda_gw" in r8["backends"] else "N/A       "
        cu6 = f"{r6['backends']['cuda_gw']['latency_ms']:<10.3f}" if "cuda_gw" in r6["backends"] else "N/A       "
        cu4 = f"{r4['backends']['cuda_gw']['latency_ms']:<10.3f}" if "cuda_gw" in r4["backends"] else "N/A       "
        print(f"  {s:<30} {b:<5} {fp16} {t8} {cu8} {t6} {cu6} {t4} {cu4}")

    # Print error comparison table
    print(f"\n{'='*100}")
    print("MAX ERROR (vs FP16)")
    print(f"{'='*100}")
    print(f"  {'Shape':<30} {'BS':<5} {'8t_NoC':<10} {'8_CUDA':<10} {'6t_NoC':<10} {'6_CUDA':<10} {'4t_NoC':<10} {'4_CUDA':<10}")
    for r_group in all_results:
        r8 = r_group[8]; r6 = r_group[6]; r4 = r_group[4]
        b = r8["batch_tokens"]; s = r8["desc"]
        def _err(r, bk):
            if bk in r["backends"]:
                return f"{r['backends'][bk]['err_max']:<10.6f}"
            return "N/A       "
        print(f"  {s:<30} {b:<5} {_err(r8,'torch_nocache')} {_err(r8,'cuda_gw')} {_err(r6,'torch_nocache')} {_err(r6,'cuda_gw')} {_err(r4,'torch_nocache')} {_err(r4,'cuda_gw')}")

    # Print peak memory table
    print(f"\n{'='*100}")
    print("PEAK MEMORY (MB)")
    print(f"{'='*100}")
    print(f"  {'Shape':<30} {'BS':<5} {'FP16':<10} {'8t_NoC':<10} {'8_CUDA':<10} {'6t_NoC':<10} {'6_CUDA':<10} {'4t_NoC':<10} {'4_CUDA':<10}")
    for r_group in all_results:
        r8 = r_group[8]; r6 = r_group[6]; r4 = r_group[4]
        b = r8["batch_tokens"]; s = r8["desc"]
        def _peak(r, bk):
            if bk in r["backends"]:
                return f"{r['backends'][bk]['peak_mb']:<10.0f}"
            return "N/A       "
        print(f"  {s:<30} {b:<5} {_peak(r8,'fp16')} {_peak(r8,'torch_nocache')} {_peak(r8,'cuda_gw')} {_peak(r6,'torch_nocache')} {_peak(r6,'cuda_gw')} {_peak(r4,'torch_nocache')} {_peak(r4,'cuda_gw')}")

    # Print checkpoint size comparison
    print(f"\n{'='*100}")
    print("CHECKPOINT SIZE (bytes) & COMPRESSION RATIO")
    print(f"{'='*100}")
    print(f"  {'Shape':<30} {'FP16':<12} {'8bit_chk':<12} {'6bit_chk':<12} {'4bit_chk':<12} {'8x':<10} {'6x':<10} {'4x':<10}")
    for r_group in all_results:
        r8 = r_group[8]; r6 = r_group[6]; r4 = r_group[4]
        s = r8["desc"]
        fp16_b = r8["original_fp16_bytes"]
        print(f"  {s:<30} {fp16_b:<12} {r8['checkpoint_bytes']:<12} {r6['checkpoint_bytes']:<12} {r4['checkpoint_bytes']:<12} {r8['compression_ratio']:<10.2f} {r6['compression_ratio']:<10.2f} {r4['compression_ratio']:<10.2f}")
    print(f"\n  NOTE: 6-bit now uses true bit-packing (4 values in 3 bytes), so checkpoint size is ~75% of 8-bit.")
    print(f"  4-bit packs 2 values per byte, so checkpoint size is ~half of 8-bit.")


if __name__ == "__main__":
    main()

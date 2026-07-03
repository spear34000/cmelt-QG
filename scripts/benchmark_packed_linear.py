"""
Benchmark PackedIntLinear backends on synthetic Qwen3-4B-sized shapes.

Measures:
    - Latency (mean of 100 iters after 10 warmup)
    - Peak CUDA memory
    - Output error vs FP16 reference

Shapes (Qwen3-4B):
    - q_proj/k_proj/v_proj/o_proj: (2560, 2560)
    - gate_proj/up_proj/down_proj: (9728, 2560)  (or similar for Qwen)
    - lm_head: (151936, 2560)

Configs tested:
    1. torch reference: F.linear with FP16 weight
    2. PackedIntLinear (backend=torch_dequant, use_dequant_cache=True)
    3. PackedIntLinear (backend=torch_dequant, use_dequant_cache=False)
    4. PackedIntLinear (backend=torch_int8pack) if available
    5. PackedIntLinear (backend=triton_groupwise_int8) if available
    6. PackedIntLinear (backend=cuda_groupwise_int8) if available
"""
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmelt.quant import PackedIntLinear, pack_weight, unpack_weight


def make_linear(out_f, in_f, bias=True, device="cuda"):
    """Create a random FP16 Linear module."""
    m = nn.Linear(in_f, out_f, bias=bias, device=device, dtype=torch.float16)
    return m


def make_packed(base, backend="torch_dequant", use_dequant_cache=False):
    """Create a PackedIntLinear from a base linear module."""
    return PackedIntLinear(
        base, bits=8, group_size=32, symmetric=False,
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


def run_benchmark(out_f, in_f, batch_tokens, desc, num_warmup=10, num_iters=100):
    """Run full benchmark for a given shape."""
    print(f"\n{'='*70}")
    print(f"Shape: {desc} ({out_f}, {in_f}), batch_tokens={batch_tokens}")
    print(f"{'='*70}")

    base = make_linear(out_f, in_f)
    x = torch.randn(batch_tokens, in_f, device="cuda", dtype=torch.float16)

    # 1. FP16 reference
    def ref_fn(x):
        return F.linear(x, base.weight, base.bias)
    ref_ms, ref_peak, ref_y = benchmark_linear(ref_fn, x, "FP16", num_warmup, num_iters)

    # 2. torch_dequant with cache
    p_cached = make_packed(base, backend="torch_dequant", use_dequant_cache=True)
    def cached_fn(x):
        p_cached.invalidate_cache()
        return p_cached(x)
    # Warm the cache
    _ = cached_fn(x)
    c_ms, c_peak, c_y = benchmark_linear(cached_fn, x, "Torch+Cache", num_warmup, num_iters)

    # 3. torch_dequant no cache
    p_nocache = make_packed(base, backend="torch_dequant", use_dequant_cache=False)
    def nocache_fn(x):
        return p_nocache(x)
    nc_ms, nc_peak, nc_y = benchmark_linear(nocache_fn, x, "Torch+NoCache", num_warmup, num_iters)

    # 4. torch_int8pack (fused via _weight_int8pack_mm, no dequant cache)
    try:
        p_int8p = make_packed(base, backend="torch_int8pack", use_dequant_cache=False)
        has_int8pack = p_int8p._backend_resolved == "torch_int8pack"
    except Exception:
        has_int8pack = False
    if has_int8pack:
        def int8p_fn(x):
            return p_int8p(x)
        i8p_ms, i8p_peak, i8p_y = benchmark_linear(int8p_fn, x, "Int8PackedMM", num_warmup, num_iters)
        e4_max, e4_rel = compute_error(ref_y, i8p_y)

    # 5. triton_groupwise_int8 if available
    has_triton = False
    tr_ms = tr_peak = tr_y = None
    try:
        p_triton = make_packed(base, backend="triton_groupwise_int8", use_dequant_cache=False)
        if p_triton._backend_resolved in ("triton_groupwise_int8", "triton_int8"):
            def triton_fn(x):
                return p_triton(x)
            tr_ms, tr_peak, tr_y = benchmark_linear(triton_fn, x, "TritonGW", num_warmup, num_iters)
            has_triton = True
    except Exception as e:
        print(f"  Triton unavailable: {e}")

    # 6. cuda_groupwise_int8 if available
    has_cuda_ext = False
    cu_ms = cu_peak = cu_y = None
    try:
        p_cuda = make_packed(base, backend="cuda_groupwise_int8", use_dequant_cache=False)
        has_cuda_ext = p_cuda._backend_resolved == "cuda_groupwise_int8"
    except Exception:
        pass
    if has_cuda_ext:
        def cuda_fn(x):
            return p_cuda(x)
        cu_ms, cu_peak, cu_y = benchmark_linear(cuda_fn, x, "CUDA_GW", num_warmup, num_iters)

    # Compute errors
    e1_max, e1_rel = compute_error(ref_y, c_y)
    e2_max, e2_rel = compute_error(ref_y, nc_y)
    if has_triton and tr_y is not None:
        e3_max, e3_rel = compute_error(ref_y, tr_y)
    if has_cuda_ext and cu_y is not None:
        e5_max, e5_rel = compute_error(ref_y, cu_y)

    # Results table
    print(f"\n  {'Backend':<20} {'Latency(ms)':<14} {'Peak(MB)':<12} {'Err(abs)':<12} {'Err(rel)':<12}")
    print(f"  {'-'*20} {'-'*14} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'FP16 ref':<20} {ref_ms:<14.3f} {ref_peak:<12.1f} {'N/A':<12} {'N/A':<12}")
    print(f"  {'Torch+Cache':<20} {c_ms:<14.3f} {c_peak:<12.1f} {e1_max:<12.6f} {e1_rel:<12.6f}")
    print(f"  {'Torch+NoCache':<20} {nc_ms:<14.3f} {nc_peak:<12.1f} {e2_max:<12.6f} {e2_rel:<12.6f}")
    if has_int8pack:
        print(f"  {'Int8PackedMM':<20} {i8p_ms:<14.3f} {i8p_peak:<12.1f} {e4_max:<12.6f} {e4_rel:<12.6f}")
    if has_triton:
        print(f"  {'TritonGW':<20} {tr_ms:<14.3f} {tr_peak:<12.1f} {e3_max:<12.6f} {e3_rel:<12.6f}")
    if has_cuda_ext:
        print(f"  {'CUDA_GW':<20} {cu_ms:<14.3f} {cu_peak:<12.1f} {e5_max:<12.6f} {e5_rel:<12.6f}")

    # Summary
    result = {
        "desc": desc,
        "out_f": out_f, "in_f": in_f, "batch_tokens": batch_tokens,
        "backends": {
            "fp16": {"latency_ms": ref_ms, "peak_mb": ref_peak},
            "torch_cache": {"latency_ms": c_ms, "peak_mb": c_peak, "err_max": e1_max, "err_rel": e1_rel},
            "torch_nocache": {"latency_ms": nc_ms, "peak_mb": nc_peak, "err_max": e2_max, "err_rel": e2_rel},
        },
    }
    if has_int8pack:
        result["backends"]["int8pack"] = {"latency_ms": i8p_ms, "peak_mb": i8p_peak, "err_max": e4_max, "err_rel": e4_rel}
    if has_triton:
        result["backends"]["triton"] = {"latency_ms": tr_ms, "peak_mb": tr_peak, "err_max": e3_max, "err_rel": e3_rel}
    if has_cuda_ext:
        result["backends"]["cuda_gw"] = {"latency_ms": cu_ms, "peak_mb": cu_peak, "err_max": e5_max, "err_rel": e5_rel}

    del base, p_cached, p_nocache, x
    torch.cuda.empty_cache()
    return result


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

    batch_sizes = [1, 8, 32, 128]
    all_results = []

    for out_f, in_f, desc in shapes:
        for bs in batch_sizes:
            r = run_benchmark(out_f, in_f, bs, f"{desc} bs={bs}",
                              args.num_warmup, args.num_iters)
            all_results.append(r)

    # Print overall speedup table
    print(f"\n{'='*70}")
    print("OVERALL SPEEDUP (vs FP16)")
    print(f"{'='*70}")
    print(f"  {'Shape':<30} {'BS':<5} {'NoCache/FP16':<16} {'Cache/FP16':<16} {'Int8Pack/FP16':<16} {'TritonGW/FP16':<16} {'CUDA_GW/FP16':<16}")
    for r in all_results:
        nc_ratio = r["backends"]["torch_nocache"]["latency_ms"] / r["backends"]["fp16"]["latency_ms"]
        c_ratio = r["backends"]["torch_cache"]["latency_ms"] / r["backends"]["fp16"]["latency_ms"]
        i8p_line = ""
        if "int8pack" in r["backends"]:
            i8p_ratio = r["backends"]["int8pack"]["latency_ms"] / r["backends"]["fp16"]["latency_ms"]
            i8p_line = f" {i8p_ratio:<16.3f}"
        tr_line = ""
        if "triton" in r["backends"]:
            tr_ratio = r["backends"]["triton"]["latency_ms"] / r["backends"]["fp16"]["latency_ms"]
            tr_line = f" {tr_ratio:<16.3f}"
        cu_line = ""
        if "cuda_gw" in r["backends"]:
            cu_ratio = r["backends"]["cuda_gw"]["latency_ms"] / r["backends"]["fp16"]["latency_ms"]
            cu_line = f" {cu_ratio:<16.3f}"
        print(f"  {r['desc']:<30} {r['batch_tokens']:<5} {nc_ratio:<16.3f} {c_ratio:<16.3f}{i8p_line}{tr_line}{cu_line}")

    # Print peak memory comparison
    print(f"\n{'='*70}")
    print("PEAK MEMORY (MB)")
    print(f"{'='*70}")
    print(f"  {'Shape':<30} {'BS':<5} {'FP16':<10} {'NoCache':<10} {'Cache':<10} {'Int8Pack':<10} {'TritonGW':<10} {'CUDA_GW':<10}")
    for r in all_results:
        fp16_m = r["backends"]["fp16"]["peak_mb"]
        nc_m = r["backends"]["torch_nocache"]["peak_mb"]
        c_m = r["backends"]["torch_cache"]["peak_mb"]
        i8p_str = ""
        if "int8pack" in r["backends"]:
            i8p_m = r["backends"]["int8pack"]["peak_mb"]
            i8p_str = f"{i8p_m:<10.0f}"
        tr_str = ""
        if "triton" in r["backends"]:
            tr_m = r["backends"]["triton"]["peak_mb"]
            tr_str = f"{tr_m:<10.0f}"
        cu_str = ""
        if "cuda_gw" in r["backends"]:
            cu_m = r["backends"]["cuda_gw"]["peak_mb"]
            cu_str = f"{cu_m:<10.0f}"
        print(f"  {r['desc']:<30} {r['batch_tokens']:<5} {fp16_m:<10.0f} {nc_m:<10.0f} {c_m:<10.0f} {i8p_str}{tr_str}{cu_str}")


if __name__ == "__main__":
    main()

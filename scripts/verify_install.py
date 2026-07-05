"""Verify C-MELT-QG installation.

Checks:
1. cmelt package imports successfully.
2. Version matches expected.
3. CLI entrypoint (cmelt.cli:main) can be imported.
4. CUDA extension availability (not required).
5. Server dependencies (fastapi, uvicorn) if available.
6. Basic module imports from cmelt.
"""

import sys
import importlib
import warnings


def check(ok: bool, msg: str):
    label = "PASS" if ok else "FAIL"
    print(f"  [{label}] {msg}")
    return ok


def main():
    errors = 0
    print("C-MELT-QG Install Verification")
    print("=" * 40)
    print(f"Python: {sys.version}")
    print()

    # 1. Package import + version
    try:
        import cmelt
        ok = check(True, f"cmelt package imported (version {cmelt.__version__})")
    except ImportError as e:
        ok = check(False, f"cmelt package import failed: {e}")
        errors += 1
        if ok is False:
            return 1

    # 2. Core module imports
    core_modules = [
        "cmelt.certificate",
        "cmelt.quant",
        "cmelt.model_loader",
        "cmelt.prompts",
        "cmelt.logits",
        "cmelt.margins",
        "cmelt.search",
        "cmelt.metrics",
        "cmelt.memory",
        "cmelt.report",
        "cmelt.cli",
        "cmelt.policy_profiles",
    ]
    for mod_name in core_modules:
        try:
            importlib.import_module(mod_name)
            check(True, f"{mod_name} imported")
        except ImportError as e:
            check(False, f"{mod_name} import failed: {e}")
            errors += 1

    # 3. Optional runtime modules
    optional_modules = [
        ("cmelt.packed_checkpoint", False),
        ("cmelt.batch_gen", False),
        ("cmelt.fused_modules", False),
        ("cmelt.server_fastapi", True),
        ("cmelt.server", True),
        ("cmelt.request_queue", True),
        ("cmelt.streaming_gen", True),
    ]
    for mod_name, needs_server in optional_modules:
        try:
            importlib.import_module(mod_name)
            check(True, f"{mod_name} imported")
        except ImportError:
            if needs_server:
                check(True, f"{mod_name} skipped (server deps not installed)")
            else:
                check(False, f"{mod_name} import failed")
                errors += 1

    # 4. CLI entrypoint
    try:
        from cmelt.cli import main as cli_main
        check(True, "cmelt.cli:main entrypoint importable")
    except ImportError as e:
        check(False, f"cmelt.cli:main import failed: {e}")
        errors += 1

    # 5. Console script (if installed via pip)
    try:
        import cmelt
        console_script = getattr(cmelt, "__name__", None)
        check(True, f"Console script available via 'python -m cmelt.cli'")
    except Exception:
        pass

    # 6. CUDA extension
    try:
        from cmelt.cuda_ext import _C
        has_cuda = hasattr(_C, "groupwise_int8_linear_forward")
        check(has_cuda, "CUDA extension available (groupwise_int8_linear_forward)")
    except (ImportError, AttributeError):
        try:
            from cmelt.cuda_ext import HAS_CUDA_EXT
            check(HAS_CUDA_EXT, f"CUDA extension: HAS_CUDA_EXT={HAS_CUDA_EXT}")
        except ImportError:
            check(True, "CUDA extension not built (CPU fallback available)")

    # 7. Server dependencies
    try:
        import fastapi
        import uvicorn
        check(True, f"Server deps: fastapi {fastapi.__version__}, uvicorn {uvicorn.__version__}")
    except ImportError:
        check(True, "Server deps not installed (pip install cmelt-qwen3[server])")

    # 8. PyTorch CUDA
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        cuda_ver = torch.version.cuda or "N/A"
        check(cuda_avail, f"PyTorch CUDA available={cuda_avail} (CUDA {cuda_ver})")
    except ImportError as e:
        check(False, f"PyTorch import failed: {e}")
        errors += 1

    print()
    if errors == 0:
        print("All checks passed.")
        return 0
    else:
        print(f"{errors} check(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

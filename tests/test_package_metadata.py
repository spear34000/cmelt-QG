"""Tests for package metadata in pyproject.toml and module __init__.py."""

import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_pyproject() -> dict:
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


def test_project_name():
    pyproject = _load_pyproject()
    name = pyproject["project"]["name"]
    assert name == "cmelt-qwen3", f"Expected cmelt-qwen3, got {name}"


def test_version_consistency():
    """Package version must match between pyproject.toml and cmelt.__init__."""
    pyproject = _load_pyproject()
    pyproject_ver = pyproject["project"]["version"]

    sys.path.insert(0, str(ROOT / "src"))
    try:
        import cmelt
        assert cmelt.__version__ == pyproject_ver, (
            f"Version mismatch: pyproject.toml={pyproject_ver}, "
            f"cmelt.__init__={cmelt.__version__}"
        )
    finally:
        sys.path.pop(0)


def test_console_script_entrypoint():
    pyproject = _load_pyproject()
    scripts = pyproject["project"].get("scripts", {})
    assert "cmelt" in scripts, "Console script 'cmelt' not defined in pyproject.toml"
    assert scripts["cmelt"] == "cmelt.cli:main", (
        f"Expected 'cmelt.cli:main', got '{scripts['cmelt']}'"
    )


def test_required_deps_present():
    pyproject = _load_pyproject()
    deps = pyproject["project"]["dependencies"]
    dep_names = [d.split(">=")[0].split(">")[0].strip() for d in deps]
    for required in ("torch", "transformers", "numpy", "pyyaml", "tqdm", "datasets"):
        assert required in dep_names, f"Required dependency '{required}' missing"


def test_optional_deps_server():
    pyproject = _load_pyproject()
    optional = pyproject["project"].get("optional-dependencies", {})
    assert "server" in optional, "Optional deps 'server' not defined"
    server_deps = [d.split(">=")[0].strip() for d in optional["server"]]
    for dep in ("fastapi", "uvicorn", "pydantic"):
        assert dep in server_deps, f"Server dep '{dep}' missing"


def test_optional_deps_dev():
    pyproject = _load_pyproject()
    optional = pyproject["project"].get("optional-dependencies", {})
    assert "dev" in optional, "Optional deps 'dev' not defined"
    dev_deps = [d.split(">=")[0].strip() for d in optional["dev"]]
    for dep in ("build", "pytest"):
        assert dep in dev_deps, f"Dev dep '{dep}' missing"


def test_python_version_requirement():
    pyproject = _load_pyproject()
    req = pyproject["project"]["requires-python"]
    assert req.startswith(">="), f"Expected >= constraint, got {req}"
    min_ver = tuple(int(x) for x in req.lstrip(">=").strip('"').split("."))
    assert min_ver >= (3, 10), f"Minimum Python version should be >= 3.10, got {min_ver}"


def test_package_find_excludes():
    """Verify tool.setuptools.packages.find includes correct packages."""
    pyproject = _load_pyproject()
    find = pyproject["tool"]["setuptools"]["packages"]["find"]
    assert "where" in find
    assert find["where"] == ["src"]
    include = find.get("include", [])
    assert "cmelt" in include
    assert "cmelt.*" in include


def test_package_data_present():
    pyproject = _load_pyproject()
    pkg_data = pyproject["tool"]["setuptools"].get("package-data", {})
    assert "cmelt.cuda_ext" in pkg_data
    patterns = pkg_data["cmelt.cuda_ext"]
    assert "*.cu" in patterns
    assert "*.cpp" in patterns
    assert "*.h" in patterns
    assert "setup.py" in patterns


def test_license():
    pyproject = _load_pyproject()
    license_info = pyproject["project"]["license"]
    # SPDX expression (newer setuptools) or dict {text: ...} (older)
    if isinstance(license_info, str):
        assert license_info == "MIT"
    else:
        assert license_info.get("text") == "MIT"


def test_classifiers():
    pyproject = _load_pyproject()
    classifiers = pyproject["project"].get("classifiers", [])
    assert any("Beta" in c for c in classifiers)
    assert any("Science/Research" in c for c in classifiers)

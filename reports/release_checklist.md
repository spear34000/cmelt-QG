# C-MELT-QG Release Checklist

## Pre-release

- [ ] All unit tests pass: `python -m pytest tests -v --tb=short`
- [ ] `scripts/verify_install.py` passes with all checks green
- [ ] Version is bumped in:
  - `src/cmelt/__init__.py`
  - `pyproject.toml`
- [ ] `pyproject.toml` has correct metadata (name, version, deps, entrypoint)
- [ ] Console script `cmelt` points to `cmelt.cli:main`
- [ ] Optional dependency groups (`server`, `dev`) are defined
- [ ] `README.md` quickstart is up to date
- [ ] `reports/latest.md` includes current phase timeline
- [ ] `summary.md` is current

## Build

- [ ] Build succeeds: `python -m build`
- [ ] Wheel and sdist are in `dist/`
- [ ] Wheel filename matches version
- [ ] sdist filename matches version

## Dist Verification

- [ ] Wheel does NOT contain:
  - `outputs/`, `data/`, `configs/` (experiment artifacts)
  - `.pytest_cache/`, `__pycache__/`, `*.pyc`
  - Checkpoint binaries or model weights
  - `.git/`, `.gitignore`, `.gitattributes`
- [ ] sdist does NOT contain experiment outputs
- [ ] CUDA extension source files (*.cu, *.cpp, *.h, setup.py) ARE included in package data

## Install Test (clean environment)

- [ ] `pip install dist/cmelt_qwen3-*.whl` succeeds
- [ ] `python -m cmelt.cli --help` works
- [ ] `cmelt --help` (console script) works
- [ ] `python scripts/verify_install.py` passes (CUDA ext may be skipped)
- [ ] Core imports work: `from cmelt import certificate, quant, model_loader, cli`
- [ ] Optional: `pip install cmelt-qwen3[server]` installs FastAPI deps
- [ ] Optional: Build CUDA extension via `cd src/cmelt/cuda_ext && python setup.py build_ext --inplace`

## GPU Smoke Tests

- [ ] `python -m cmelt.cli chat --packed <packed_dir> --prompt "Hello"` works
- [ ] `python -m cmelt.cli interactive --packed <packed_dir>` works (manual /exit)
- [ ] `python -m cmelt.cli serve --packed <packed_dir>` starts and responds to /health
- [ ] CTF/Lab Mode: `--policy ctf-lab` produces helpful CTF guidance
- [ ] CTF/Lab Mode: Refuses real-world abuse requests
- [ ] CTF/Lab Mode: `/ctf on|off|status` interactive commands work

## Release Artifacts

- [ ] Git tag created: `git tag -a v<version> -m "v<version>: <summary>"`
- [ ] GitHub/GitLab release created with wheel + sdist attached
- [ ] Release notes written covering all changes since previous tag

## Post-release

- [ ] Bump version to next dev version (e.g., 0.10-dev)
- [ ] Update AGENTS.md and summary.md if needed

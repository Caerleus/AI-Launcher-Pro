#!/usr/bin/env python3
"""Build dist/ai-launcher-pro-windows-<version>.zip: everything a Windows 10/11 machine needs, installed by scripts/install.ps1.

The zip holds the source, the example config, the docs, the installer and the Python wheels for Windows (win_amd64, CPython 3.12),
so the installation needs no internet connection on the Windows machine. The wheels are downloaded here, at build time, and
are not committed to git (they are binaries).

    python scripts/build_windows_zip.py [--out dist/...zip] [--no-wheels]   (--no-wheels: a zip without wheels, for tests)
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON_TAG = "3.12"
PLATFORM = "win_amd64"
# Everything the package needs at run time (kept in step with pyproject.toml's dependencies).
RUNTIME_DEPENDENCIES = ("mcp>=1.25,<2", "pyyaml>=6.0", "starlette>=0.40", "uvicorn>=0.30", "pydantic>=2.7",
                        "pywin32>=310")                  # mcp needs it on Windows only; pip download for win_amd64 does not evaluate that marker
BUILD_DEPENDENCIES = ("setuptools>=68", "wheel")       # the installer builds the package from src/ offline: its build tools come in the zip too
COPY_FILES = ("pyproject.toml", "README.md", "README-WINDOWS.md", "LICENSE", "install.bat", "config.example.yaml", "scripts/install.ps1", "scripts/ainode_service.py", "docs/portability.md")
COPY_DIRS = ("src", "examples", "clients")
FIXED_DATE = (2026, 1, 1, 0, 0, 0)          # same input, same bytes (zip timestamps are fixed)


class BuildError(Exception):
    pass


def version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise BuildError("no version in pyproject.toml")
    return m.group(1)


def download_wheels(dest: Path) -> None:
    """pip download for Windows: only binary wheels, so nothing is compiled on the Windows machine."""
    dest.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "pip", "download", "--quiet", "--dest", str(dest),
            "--platform", PLATFORM, "--python-version", PYTHON_TAG, "--implementation", "cp",
            "--only-binary=:all:", *RUNTIME_DEPENDENCIES, *BUILD_DEPENDENCIES]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise BuildError(f"pip could not download the Windows wheels: {r.stderr.strip()[-600:]}")
    if not any(dest.glob("*.whl")):
        raise BuildError("no wheels were downloaded")


def stage(staging: Path, with_wheels: bool) -> None:
    for name in COPY_FILES:
        src = ROOT / name
        if not src.is_file():
            raise BuildError(f"{name} is missing")
        (staging / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, staging / name)
    for name in COPY_DIRS:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, staging / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    if with_wheels:
        download_wheels(staging / "wheels")


def pack(staging: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    files = sorted(p for p in staging.rglob("*") if p.is_file())
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(staging).as_posix(), date_time=FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return out


def build(out: Path, with_wheels: bool = True) -> Path:
    with tempfile.TemporaryDirectory(prefix="ainode-win-") as tmp:
        staging = Path(tmp) / f"ai-launcher-pro-{version()}"
        staging.mkdir()
        stage(staging, with_wheels)
        return pack(staging, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the Windows install zip")
    ap.add_argument("--out", default=str(ROOT / "dist" / f"ai-launcher-pro-windows-{version()}.zip"))
    ap.add_argument("--no-wheels", action="store_true", help="leave the wheels out (for tests; the zip will not install without internet)")
    a = ap.parse_args(argv)
    try:
        out = build(Path(a.out), with_wheels=not a.no_wheels)
    except BuildError as e:
        print(f"build_windows_zip: {e}", file=sys.stderr)
        return 1
    print(f"{out}  ({out.stat().st_size} bytes, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

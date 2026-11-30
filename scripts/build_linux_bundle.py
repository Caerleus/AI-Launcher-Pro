#!/usr/bin/env python3
"""Build dist/ai-launcher-pro-linux-<version>-py<NN>.tar.gz: the node for a Linux x86_64 machine WITHOUT internet.

The archive holds the source, install.sh and the Python wheels for one Python version (compiled packages such as pydantic-core
depend on it, so there is one archive per version: 3.11 for Debian 12, 3.12 for Ubuntu 24.04). install.sh finds the `wheels` folder and installs
from it with no network. The wheels are downloaded here, at build time, and are not committed to git.

    python scripts/build_linux_bundle.py --python 3.12 [--out dist/...tar.gz] [--no-wheels]

On the Linux machine:  tar xzf ai-launcher-pro-linux-*.tar.gz && cd ai-launcher-pro-* && sudo ./install.sh
(Docker, GPU drivers and model images are not part of it, as with any install.)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_windows_zip as common                      # noqa: E402  the dependency lists and the version live there

ROOT = common.ROOT
PLATFORMS = ("manylinux2014_x86_64", "manylinux_2_17_x86_64", "manylinux_2_28_x86_64", "linux_x86_64")
RUNTIME = tuple(d for d in common.RUNTIME_DEPENDENCIES if not d.startswith("pywin32"))      # pywin32 is for Windows only
COPY_FILES = ("pyproject.toml", "README.md", "LICENSE", "install.sh", "config.example.yaml")
COPY_DIRS = ("src", "docs", "helper", "presets", "profiles", "examples", "clients")
FIXED_TIME = 1767225600                                   # 2026-01-01: same input, same bytes
EXECUTABLE = {"install.sh"}


def download_wheels(dest: Path, python: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "pip", "download", "--quiet", "--dest", str(dest), "--python-version", python, "--implementation", "cp",
            "--only-binary=:all:", *[a for p in PLATFORMS for a in ("--platform", p)], *RUNTIME, *common.BUILD_DEPENDENCIES]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise common.BuildError(f"pip could not download the Linux wheels for Python {python}: {r.stderr.strip()[-600:]}")
    if not any(dest.glob("*.whl")):
        raise common.BuildError("no wheels were downloaded")


def stage(staging: Path, python: str, with_wheels: bool) -> None:
    for name in COPY_FILES:
        src = ROOT / name
        if not src.is_file():
            raise common.BuildError(f"{name} is missing")
        shutil.copy2(src, staging / name)
    for name in COPY_DIRS:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, staging / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    if with_wheels:
        download_wheels(staging / "wheels", python)


def pack(staging: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    top = staging.name
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(p for p in staging.rglob("*") if p.is_file()):
            rel = path.relative_to(staging).as_posix()
            info = tarfile.TarInfo(f"{top}/{rel}")
            data = path.read_bytes()
            info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), FIXED_TIME, 0, 0, "", ""
            info.mode = 0o755 if rel in EXECUTABLE else 0o644
            tar.addfile(info, io.BytesIO(data))
    import gzip
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:       # no name or date inside the gzip header
        gz.write(buffer.getvalue())
    return out


def build(out: Path, python: str, with_wheels: bool = True) -> Path:
    with tempfile.TemporaryDirectory(prefix="ainode-linux-") as tmp:
        staging = Path(tmp) / f"ai-launcher-pro-{common.version()}"
        staging.mkdir()
        stage(staging, python, with_wheels)
        return pack(staging, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the offline Linux bundle")
    ap.add_argument("--python", default="3.12", help="Python version of the target machine (3.11 or 3.12)")
    ap.add_argument("--out")
    ap.add_argument("--no-wheels", action="store_true", help="leave the wheels out (for tests; the bundle then needs internet)")
    a = ap.parse_args(argv)
    if a.python not in ("3.11", "3.12", "3.13"):
        print("build_linux_bundle: --python must be 3.11, 3.12 or 3.13", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else ROOT / "dist" / f"ai-launcher-pro-linux-{common.version()}-py{a.python.replace('.', '')}.tar.gz"
    try:
        build(out, a.python, with_wheels=not a.no_wheels)
    except common.BuildError as e:
        print(f"build_linux_bundle: {e}", file=sys.stderr)
        return 1
    print(f"{out}  ({out.stat().st_size} bytes, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

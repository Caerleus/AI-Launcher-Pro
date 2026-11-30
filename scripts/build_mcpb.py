#!/usr/bin/env python3
"""Build dist/ai-node.mcpb, the Claude Desktop extension, from clients/claude-desktop/.

An .mcpb file is a zip. This one holds exactly two files, manifest.json and bridge.js (a placeholder: the real MCP server is started by
the manifest's mcp_config through `npx mcp-remote`). The zip is reproducible: same input, same bytes.

    python scripts/build_mcpb.py [--out dist/ai-node.mcpb]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "clients" / "claude-desktop"
FILES = ("manifest.json", "bridge.js")
_REQUIRED = ("manifest_version", "name", "version", "server")


class BuildError(Exception):
    pass


def check_manifest(source: Path) -> dict:
    try:
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BuildError(f"manifest.json is missing or is not valid JSON: {e}") from None
    missing = [k for k in _REQUIRED if k not in manifest]
    if missing or "mcp_config" not in manifest.get("server", {}):
        raise BuildError(f"manifest.json lacks: {', '.join(missing + ([] if 'mcp_config' in manifest.get('server', {}) else ['server.mcp_config']))}")
    return manifest


def build(source: Path = SOURCE, out: Path = ROOT / "dist" / "ai-node.mcpb") -> Path:
    check_manifest(source)
    for name in FILES:
        if not (source / name).is_file():
            raise BuildError(f"{source / name} is missing")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))      # fixed date: reproducible archive
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, (source / name).read_bytes())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the Claude Desktop extension (.mcpb)")
    ap.add_argument("--out", default=str(ROOT / "dist" / "ai-node.mcpb"))
    a = ap.parse_args(argv)
    try:
        out = build(SOURCE, Path(a.out))
    except BuildError as e:
        print(f"build_mcpb: {e}", file=sys.stderr)
        return 1
    print(f"{out}  ({out.stat().st_size} bytes, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

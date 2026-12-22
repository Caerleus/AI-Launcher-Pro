"""Disk space for node_disks and the warnings of node_status: volumes with a yellow and a red threshold, and what takes the most room.

Readers only: nothing here deletes or moves anything. The text parsers are kept apart from the service so they are easy to test.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from .alerts import warning

DF_ARGV = ["df", "-P", "-B1", "-x", "tmpfs", "-x", "devtmpfs", "-x", "squashfs", "-x", "overlay", "-x", "efivarfs", "-x", "ramfs"]
_UNITS = {"B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}
_SIZE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([A-Za-z]+)\s*$")


def level_of(used_pct: float, warn: int, crit: int) -> str:
    return "crit" if used_pct >= crit else "warn" if used_pct >= warn else "ok"


def volume(mount: str, total: int, used: int, free: int, warn: int, crit: int, **extra) -> dict:
    pct = round(100.0 * used / total, 1) if total > 0 else 0.0
    return {"mount": mount, **extra, "total_bytes": total, "used_bytes": used, "free_bytes": free, "used_pct": pct, "level": level_of(pct, warn, crit)}


def parse_df(text: str, warn: int, crit: int) -> list[dict]:
    """`df -P -B1` -> one entry per filesystem (a device mounted twice, as a bind mount is, appears once, under its shortest mount point)."""
    best: dict[str, tuple[str, int, int, int]] = {}
    for line in text.splitlines()[1:]:
        parts = line.split(None, 5)
        if len(parts) < 6 or not (parts[1].isdigit() and parts[2].isdigit() and parts[3].isdigit()):
            continue
        device, total, used, free, mount = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), parts[5].strip()
        if total == 0:
            continue
        if device not in best or len(mount) < len(best[device][0]):
            best[device] = (mount, total, used, free)
    return sorted((volume(m, t, u, f, warn, crit, device=d) for d, (m, t, u, f) in best.items()), key=lambda v: v["mount"])


def windows_volumes(system: dict | None, warn: int, crit: int) -> list[dict]:
    rows = (system or {}).get("disks") or []
    rows = [rows] if isinstance(rows, dict) else rows
    out = []
    for d in rows:
        size, free = int(d.get("size") or 0), int(d.get("free") or 0)
        if size > 0:
            out.append(volume(str(d.get("name") or "?"), size, size - free, free, warn, crit, label=d.get("label") or ""))
    return sorted(out, key=lambda v: v["mount"])


def parse_size(text: str) -> int | None:
    """Docker prints sizes such as 30.5GB or 412MB (decimal units)."""
    m = _SIZE.match(str(text or ""))
    unit = _UNITS.get(m.group(2).upper()) if m else None
    return int(float(m.group(1)) * unit) if m and unit else None


def folder_size(path: Path, max_entries: int = 200_000) -> tuple[int, bool]:
    """(bytes, complete). Adds up the regular files below `path` without following links; stops after `max_entries` entries (complete=False)."""
    total, seen = 0, 0
    stack = [str(path)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    seen += 1
                    if seen > max_entries:
                        return total, False
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total, True


class SizeCache:
    """Walking a big folder takes time, so a result is reused for `seconds` (the page polls)."""

    def __init__(self, seconds: float = 120.0, clock=time.monotonic):
        self.seconds, self._clock = seconds, clock
        self._items: dict[str, tuple[float, tuple[int, bool]]] = {}

    def size(self, path: Path) -> tuple[int, bool]:
        key, now = str(path), self._clock()
        hit = self._items.get(key)
        if hit and now - hit[0] < self.seconds:
            return hit[1]
        result = folder_size(path)
        self._items[key] = (now, result)
        return result


def warnings_for(volumes: list[dict], warn: int, crit: int) -> list[str]:
    return [warning(f"disk {v['mount']} is {v['used_pct']:.0f} % full ({v['free_bytes'] // 2**30} GiB free)" + (" - critical" if v["level"] == "crit" else ""), v["level"])
            for v in volumes if v["level"] != "ok"]

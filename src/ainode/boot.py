"""How the machine boots, read only: failed units, how long the start took and what was slow, whether model containers would restart by themselves,
the size of each GPU's PCI window (BAR) and the IOMMU state. Everything comes from commands that change nothing (`systemctl --failed`,
`systemd-analyze`, `docker inspect`, `lspci -vv -s <one address>`) and from /proc and /sys. A tool that is missing leaves its part `null`, never an error.
"""
from __future__ import annotations

import re
from pathlib import Path

SLOW_UNIT_SECONDS = 20.0                 # a unit that takes longer than this to start is listed as slow
IOMMU_WORDS = re.compile(r"^(?:amd_iommu|intel_iommu|iommu|pci|amdgpu\.\w+|pcie_\w+)(?:=\S*)?$")
_STAGES = ("firmware", "loader", "kernel", "initrd", "userspace")


def _seconds(text: str) -> float:
    """'1min 2.345s' -> 62.345, '729ms' -> 0.729, '15.616s' -> 15.616."""
    total = 0.0
    for number, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(min|ms|us|s|h)\b", text):
        total += float(number) * {"h": 3600, "min": 60, "s": 1, "ms": 0.001, "us": 0.000001}[unit]
    return round(total, 3)


def parse_failed(text: str) -> list[dict]:
    """`systemctl --failed --no-legend --plain`: UNIT LOAD ACTIVE SUB DESCRIPTION..."""
    out = []
    for line in text.splitlines():
        parts = line.lstrip("●* \t").split(None, 4)                  # without --plain systemctl puts a bullet before a failed unit
        if len(parts) >= 4 and re.search(r"\.\w+$", parts[0]):
            out.append({"unit": parts[0], "active": parts[2], "sub": parts[3], "description": parts[4].strip() if len(parts) > 4 else ""})
    return out


def parse_analyze(text: str) -> dict | None:
    """`systemd-analyze`: 'Startup finished in 15.6s (firmware) + 2.3s (loader) + ... = 31.0s'. None when the boot is not finished or the line is not there."""
    m = re.search(r"Startup finished in (.+?)=\s*(.+)$", text, re.M)
    if not m:
        return None
    out: dict = {"total_s": _seconds(m.group(2))}
    for number, stage in re.findall(r"([\d.a-z ]+?)\s*\((\w+)\)", m.group(1)):
        if stage in _STAGES:
            out[f"{stage}_s"] = _seconds(number)
    return out


def parse_blame(text: str, limit: int = 5) -> list[dict]:
    """`systemd-analyze blame`: the slowest services and mounts (a `.device` line only says how long the kernel took to show hardware: not a fault)."""
    rows = []
    for line in text.splitlines():
        m = re.match(r"\s*(\S.*?)\s+(\S+\.(?:service|mount|socket|timer|target|path))\s*$", line)
        if m:
            rows.append({"unit": m.group(2), "seconds": _seconds(m.group(1))})
    return sorted(rows, key=lambda r: -r["seconds"])[:limit]


def parse_restart(text: str) -> list[dict]:
    """`docker inspect --format '{{.Name}}|{{.HostConfig.RestartPolicy.Name}}|{{.State.Status}}'`: name | policy ('' means no) | state."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3 and parts[0]:
            rows.append({"name": parts[0].lstrip("/"), "restart_policy": parts[1] or "no", "state": parts[2]})
    return rows


def parse_bars(text: str) -> dict:
    """`lspci -vv -s <address>`: the memory windows of the card. `largest_prefetchable_gb` is the biggest 64-bit prefetchable region;
    a card with a window as large as its video memory has a large BAR (Resizable BAR on), one with 256M has not.
    `above_4g`: true when a window sits at an address from 4 GiB up, which the firmware only does with Above 4G Decoding on; false when all of them sit below."""
    sizes = []
    above = []
    for m in re.finditer(r"Region \d+: Memory at (\S+) \(64-bit, prefetchable\)(?: \[[^\]]*\])? \[size=(\d+)([KMGT])\]", text):
        sizes.append(int(m.group(2)) * {"K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1, "T": 1024}[m.group(3)])
        above.append(int(m.group(1), 16) >= 2 ** 32 if re.fullmatch(r"[0-9a-fA-F]+", m.group(1)) else None)
    resizable = bool(re.search(r"Resizable BAR", text))
    return {"largest_prefetchable_gb": round(max(sizes), 3) if sizes else None, "large_bar": (max(sizes) >= 4) if sizes else None,
            "above_4g": (True if any(a for a in above) else (False if all(a is False for a in above) else None)) if above else None,
            **({"resizable_bar_capability": True} if resizable else {})}


def iommu_state(proc: Path, sys: Path) -> dict:
    groups = None
    try:
        groups = sum(1 for p in (Path(sys) / "kernel" / "iommu_groups").iterdir() if p.is_dir())
    except OSError:
        pass
    flags: list[str] = []
    try:
        flags = [w for w in (Path(proc) / "cmdline").read_text(encoding="utf-8", errors="replace").split() if IOMMU_WORDS.match(w)]
    except OSError:
        pass
    return {"groups": groups, "enabled": None if groups is None else groups > 0, "kernel_flags": flags}


def warnings(report: dict) -> list[str]:
    out = []
    failed = report.get("failed_units") or []
    if failed:
        out.append(f"{len(failed)} unit(s) failed at boot: " + ", ".join(u["unit"] for u in failed))
    for row in report.get("slowest_units") or []:
        if row["seconds"] >= SLOW_UNIT_SECONDS:
            out.append(f"{row['unit']} took {row['seconds']:g} s to start" + (" (a network that is not there is waited for: check which interface it expects)" if "wait-online" in row["unit"] else ""))
    auto = [c["name"] for c in report.get("containers") or [] if c["restart_policy"] != "no"]
    if auto:
        out.append("model container(s) that start again by themselves after a boot: " + ", ".join(auto) + " (restart policy is not 'no')")
    return out

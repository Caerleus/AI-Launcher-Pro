"""What the node reports about its machine. Reads /proc and /sys only (no commands), so it is cheap and testable."""
from __future__ import annotations

import platform
import re
import socket
from pathlib import Path


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


# The instruction sets a llama.cpp image may have been built for, lowest to highest. The node reads them from the flags the kernel lists in
# /proc/cpuinfo; it never runs probe code (an unsupported instruction would crash the probe, which is exactly the failure being avoided).
LEVELS = ("baseline", "avx", "avx2", "avx512", "amx")
FEATURES = ("sse4_2", "avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_vnni", "avx512_bf16",
            "avx_vnni", "amx_tile", "amx_int8", "amx_bf16")


def cpu_features(flags: set[str]) -> dict[str, bool]:
    """The booleans the node reports, from the CPU flags. `avx10` is true when the kernel lists any avx10* flag."""
    out = {name: name in flags for name in FEATURES}
    out["avx10"] = any(f.startswith("avx10") for f in flags)
    return out


def cpu_level(features: dict[str, bool]) -> str:
    """baseline < avx < avx2 < avx512 < amx; each level needs everything the one below needs.
    avx2 needs avx2 + fma + f16c + bmi2; avx512 needs avx512f + bw + dq + vl; amx needs amx_tile + amx_int8 + amx_bf16."""
    f = features
    level = "baseline"
    if f.get("avx"):
        level = "avx"
        if f.get("avx2") and f.get("fma") and f.get("f16c") and f.get("bmi2"):
            level = "avx2"
            if f.get("avx512f") and f.get("avx512bw") and f.get("avx512dq") and f.get("avx512vl"):
                level = "avx512"
                if f.get("amx_tile") and f.get("amx_int8") and f.get("amx_bf16"):
                    level = "amx"
    return level


def parse_cpuinfo(text: str) -> dict:
    """model, logical and physical cores, and the flags that EVERY logical CPU has (a hybrid chip must run the model on any of its cores)."""
    blocks = [b for b in re.split(r"\n\s*\n", text) if re.search(r"^processor\s*:", b, re.M)]
    model = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
    flag_sets = []
    cores, packages = set(), set()
    for b in blocks:
        m = re.search(r"^flags\s*:\s*(.+)$", b, re.M)
        if m:
            flag_sets.append(set(m.group(1).split()))
        pid, cid = re.search(r"^physical id\s*:\s*(\d+)", b, re.M), re.search(r"^core id\s*:\s*(\d+)", b, re.M)
        if pid:
            packages.add(pid.group(1))
        if pid and cid:
            cores.add((pid.group(1), cid.group(1)))
    per_package = re.search(r"^cpu cores\s*:\s*(\d+)", text, re.M)
    physical = len(cores) or (int(per_package.group(1)) * max(1, len(packages)) if per_package else None)
    return {"model": model.group(1).strip() if model else None, "logical_cores": len(blocks) or None, "physical_cores": physical,
            "packages": len(packages) or (1 if blocks else None), "x86": bool(flag_sets),
            "flags": set.intersection(*flag_sets) if flag_sets else set()}


def cpu_info(proc: Path = Path("/proc")) -> dict:
    p = parse_cpuinfo(_read(proc / "cpuinfo") or "")
    features = cpu_features(p["flags"])
    return {"model": p["model"], "logical_cores": p["logical_cores"], "physical_cores": p["physical_cores"], "packages": p["packages"],
            "avx_flags": sorted(f for f in p["flags"] if f.startswith("avx")),
            "x86": p["x86"], "features": features, "level": cpu_level(features)}


def _cpu(proc: Path) -> dict:
    return cpu_info(proc)


# ── integrated accelerators (NPUs): reported, never used ──────────────────────────────────────────
_NPU_DRIVERS = {"intel_vpu": "Intel NPU", "ivpu": "Intel NPU", "amdxdna": "AMD XDNA NPU", "habanalabs": "Habana accelerator"}


def accelerators(proc: Path = Path("/proc"), sys: Path = Path("/sys"), dev: Path = Path("/dev")) -> list[dict]:
    """What the kernel shows as an accelerator besides the GPUs: /dev/accel*, /sys/class/accel and the NPU drivers in /proc/modules.
    Every entry says `usable_by_node: false`: llama.cpp in the node's images does not use NPUs, so the node reports them and does not claim to run models on them.
    The integrated GPU is not listed here: it is a GPU, and `gpus` (backend vulkan or intel) is how the node uses it."""
    found: dict[str, dict] = {}

    def add(key: str, driver: str | None, source: str):
        name = _NPU_DRIVERS.get(driver or "", f"accelerator ({driver})" if driver else "accelerator")
        found.setdefault(key, {"name": name, "source": source, "driver": driver, "usable_by_node": False})

    accel_dir = sys / "class" / "accel"
    for p in sorted(accel_dir.iterdir()) if accel_dir.is_dir() else []:
        driver_link = p / "device" / "driver"
        driver = driver_link.resolve().name if driver_link.exists() else None
        add(p.name, driver, f"/sys/class/accel/{p.name}")
    nodes = [*(dev.glob("accel*") if dev.is_dir() else []), *((dev / "accel").glob("accel*") if (dev / "accel").is_dir() else [])]
    for p in sorted(nodes):
        if p.is_dir() or p.name in found:
            continue                                              # /dev/accel itself is a directory; /dev/accel/accel0 is the node
        add(p.name, None, str(p).replace(str(dev), "/dev", 1))
    modules = _read(proc / "modules") or ""
    for line in modules.splitlines():
        mod = line.split(" ", 1)[0]
        if mod in _NPU_DRIVERS and not any(e["driver"] == mod for e in found.values()):
            add(f"module:{mod}", mod, f"kernel module {mod} is loaded (no device node found)")
    return list(found.values())


def _memory(proc: Path) -> dict:
    text = _read(proc / "meminfo") or ""

    def mb(key: str) -> int | None:
        m = re.search(rf"^{key}:\s*(\d+) kB", text, re.M)
        return int(m.group(1)) // 1024 if m else None
    return {"total_mb": mb("MemTotal"), "available_mb": mb("MemAvailable")}


def _interfaces(proc: Path, sys: Path) -> list[dict]:
    out = []
    base = sys / "class" / "net"
    names = sorted(p.name for p in base.iterdir()) if base.is_dir() else []
    for name in names:
        if name == "lo":
            continue
        speed = _read(base / name / "speed")
        v6 = _read(proc / "sys" / "net" / "ipv6" / "conf" / name / "disable_ipv6")
        out.append({"name": name, "mac": _read(base / name / "address"), "state": _read(base / name / "operstate"),
                    "speed_mbps": int(speed) if speed and speed.lstrip("-").isdigit() and int(speed) > 0 else None,
                    # IPv6 should be off on the node's interface: True here is reported as a warning
                    "ipv6_enabled": None if v6 is None else v6 == "0"})
    return out


def collect(proc: Path = Path("/proc"), sys: Path = Path("/sys"), dev: Path = Path("/dev")) -> dict:
    uptime = _read(proc / "uptime")
    return {"hostname": socket.gethostname(), "os": platform.platform(), "kernel": platform.release(),
            "cpu": _cpu(proc), "accelerators": accelerators(proc, sys, dev), "memory": _memory(proc), "interfaces": _interfaces(proc, sys),
            "uptime_seconds": int(float(uptime.split()[0])) if uptime else None}

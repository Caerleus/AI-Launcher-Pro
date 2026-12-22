"""CPU monitoring for node_status: temperature, load, frequency, memory and swap, throttling, power and battery, from /proc and /sys only.

Nothing is run and nothing needs root. A file that is missing or not readable gives None for that field only; the call never fails because of it.
Memory, swap and load are for the whole machine; temperature and frequency are per CPU package (socket).
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Callable

from .alerts import Critical


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _int(path: Path) -> int | None:
    text = _read(path)
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _cpu_dirs(sys: Path) -> list[Path]:
    base = sys / "devices" / "system" / "cpu"
    try:
        return sorted((p for p in base.iterdir() if re.fullmatch(r"cpu\d+", p.name)), key=lambda p: int(p.name[3:]))
    except OSError:
        return []


def _package_of(cpu_dir: Path) -> int:
    value = _int(cpu_dir / "topology" / "physical_package_id")
    return value if value is not None and value >= 0 else 0


def load_average(proc: Path) -> dict | None:
    parts = (_read(proc / "loadavg") or "").split()
    try:
        return {"1m": float(parts[0]), "5m": float(parts[1]), "15m": float(parts[2])}
    except (IndexError, ValueError):
        return None


def memory_and_swap(proc: Path) -> tuple[dict | None, dict | None]:
    text = _read(proc / "meminfo")
    if text is None:
        return None, None

    def mb(key: str) -> int | None:
        m = re.search(rf"^{key}:\s*(\d+) kB", text, re.M)
        return int(m.group(1)) // 1024 if m else None
    total, avail, swap_total, swap_free = mb("MemTotal"), mb("MemAvailable"), mb("SwapTotal"), mb("SwapFree")
    mem = {"total_mb": total, "available_mb": avail, "used_mb": total - avail if total is not None and avail is not None else None}
    swap = {"total_mb": swap_total, "free_mb": swap_free, "used_mb": swap_total - swap_free if swap_total is not None and swap_free is not None else None}
    return mem, swap


def frequencies(sys: Path) -> dict[int, dict]:
    """{package: {min, max, avg} of the CPUs' current frequency in MHz, hardware limits}. Empty when cpufreq is not exposed (many VMs)."""
    per: dict[int, list[int]] = {}
    limits: dict[int, list[int]] = {}
    for d in _cpu_dirs(sys):
        cur = _int(d / "cpufreq" / "scaling_cur_freq")
        if cur is not None:
            per.setdefault(_package_of(d), []).append(cur // 1000)
        lo, hi = _int(d / "cpufreq" / "cpuinfo_min_freq"), _int(d / "cpufreq" / "cpuinfo_max_freq")
        if lo is not None and hi is not None:
            limits.setdefault(_package_of(d), []).extend([lo // 1000, hi // 1000])
    out = {}
    for pkg, values in per.items():
        out[pkg] = {"min_mhz": min(values), "max_mhz": max(values), "avg_mhz": round(sum(values) / len(values)),
                    "limit_mhz": {"min": min(limits[pkg]), "max": max(limits[pkg])} if pkg in limits else None}
    return out


_CPU_CHIPS = {"coretemp": "Intel", "k10temp": "AMD", "zenpower": "AMD", "cpu_thermal": "ARM"}


def temperatures(sys: Path) -> dict[int, dict]:
    """{package: {chip, temperature_c, sensors: [{chip, label, celsius}]}} from the CPU's hwmon chips (coretemp, k10temp), labelled by chip like the GPU sensors.
    The package temperature is `Package id N` (coretemp) or `Tctl` / `Tdie` (k10temp); without a package sensor it is the hottest reading."""
    out: dict[int, dict] = {}
    base = sys / "class" / "hwmon"
    try:
        chips = sorted(base.iterdir())
    except OSError:
        return out
    for chip_dir in chips:
        name = _read(chip_dir / "name")
        if name not in _CPU_CHIPS:
            continue
        sensors, pkg_temp, pkg_index = [], None, None
        for temp in sorted(chip_dir.glob("temp*_input"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0)):
            milli = _int(temp)
            if milli is None:
                continue
            label = _read(chip_dir / temp.name.replace("_input", "_label")) or temp.name.replace("_input", "")
            celsius = round(milli / 1000, 1)
            sensors.append({"chip": f"{name}-{chip_dir.name}", "label": label, "celsius": celsius})
            m = re.fullmatch(r"Package id (\d+)", label)
            if m:
                pkg_temp, pkg_index = celsius, int(m.group(1))
            elif label in ("Tctl", "Tdie") and (pkg_temp is None or label == "Tdie"):
                pkg_temp, pkg_index = celsius, pkg_index if pkg_index is not None else 0
        if not sensors:
            continue
        index = pkg_index if pkg_index is not None else (max(out) + 1 if out else 0)
        out[index] = {"chip": f"{name}-{chip_dir.name}", "temperature_c": pkg_temp if pkg_temp is not None else max(s["celsius"] for s in sensors), "sensors": sensors}
    return out


def throttle_counts(sys: Path) -> dict | None:
    """The kernel's counters of how many times a core or a whole package was throttled (thermal_throttle/{core,package}_throttle_count).
    Core counts are summed over the CPUs; the package count is one number per package (every CPU of it shows the same), so the largest is kept."""
    core_total = 0
    package_by: dict[int, int] = {}
    seen = False
    for d in _cpu_dirs(sys):
        core = _int(d / "thermal_throttle" / "core_throttle_count")
        pkg = _int(d / "thermal_throttle" / "package_throttle_count")
        if core is not None:
            core_total += core
            seen = True
        if pkg is not None:
            package_by[_package_of(d)] = max(package_by.get(_package_of(d), 0), pkg)
            seen = True
    return {"core": core_total, "package": sum(package_by.values())} if seen else None


def rapl_energy(sys: Path) -> dict[int, tuple[int, int]] | None:
    """{package: (energy_uj, max_energy_range_uj)} from intel-rapl; None when it is not exposed or not readable (it often is root-only)."""
    base = sys / "class" / "powercap"
    out = {}
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return None
    for e in entries:
        m = re.fullmatch(r"intel-rapl:(\d+)", e.name)
        if not m:
            continue
        energy, rng = _int(e / "energy_uj"), _int(e / "max_energy_range_uj")
        if energy is not None and rng:
            out[int(m.group(1))] = (energy, rng)
    return out or None


def battery(sys: Path) -> dict | None:
    """Laptops: every /sys/class/power_supply/BAT*: status and capacity, and whether the machine runs on battery. None on a machine without a battery."""
    base = sys / "class" / "power_supply"
    try:
        supplies = sorted(base.iterdir())
    except OSError:
        return None
    batteries, mains = [], []
    for s in supplies:
        kind = _read(s / "type")
        if kind == "Battery" or s.name.startswith("BAT"):
            cap = _int(s / "capacity")
            batteries.append({"name": s.name, "status": _read(s / "status"), "capacity_pct": cap})
        elif kind == "Mains":
            mains.append(_int(s / "online"))
    if not batteries:
        return None
    if any(m == 1 for m in mains):
        on_battery = False
    elif mains and all(m == 0 for m in mains):
        on_battery = True
    else:
        on_battery = True if any(b["status"] == "Discharging" for b in batteries) else None
    return {"batteries": batteries, "ac_online": (any(m == 1 for m in mains) if mains else None), "on_battery": on_battery}


class CpuMonitor:
    """Reads the CPU's state. Remembers the throttle counters from when the node started and from the previous call, and the last RAPL sample."""

    def __init__(self, proc: Path = Path("/proc"), sys: Path = Path("/sys"), clock: Callable[[], float] = time.monotonic):
        self.proc, self.sys, self._clock = Path(proc), Path(sys), clock
        self._lock = threading.Lock()
        self._start = throttle_counts(self.sys)
        self._last = self._start
        self._rapl: tuple[float, dict] | None = None

    def read(self) -> dict:
        from . import inventory                                      # the CPU model and cores
        info = inventory.cpu_info(self.proc)
        temps, freqs = temperatures(self.sys), frequencies(self.sys)
        mem, swap = memory_and_swap(self.proc)
        indexes = sorted(set(temps) | set(freqs) | set(range(info["packages"] or 1)))
        packages = [{"package": i, "temperature_c": temps.get(i, {}).get("temperature_c"), "temperature_chip": temps.get(i, {}).get("chip"),
                     "sensors": temps.get(i, {}).get("sensors", []), "frequency": freqs.get(i)} for i in indexes]
        throttling, warnings = self._throttling()
        power = self._power(indexes)
        for pkg in packages:
            pkg["power_w"] = power.get(pkg["package"])
        return {"model": info["model"], "level": info["level"], "logical_cores": info["logical_cores"], "physical_cores": info["physical_cores"],
                "packages": packages, "load": load_average(self.proc), "memory": mem, "swap": swap, "throttling": throttling,
                "battery": battery(self.sys), "warnings": warnings}

    def _throttling(self) -> tuple[dict | None, list[str]]:
        now = throttle_counts(self.sys)
        with self._lock:
            start, last, self._last = self._start, self._last, now
        if now is None:
            return None, []

        def delta(a: dict | None, b: dict) -> dict:
            return {k: max(0, b[k] - (a[k] if a else b[k])) for k in ("core", "package")}
        since_start, since_last = delta(start, now), delta(last, now)
        warnings = []
        if since_last["core"] or since_last["package"]:
            warnings.append(Critical(f"the CPU was throttled since the last call (core +{since_last['core']}, package +{since_last['package']}): it is too hot or out of power budget"))
        elif since_start["core"] or since_start["package"]:
            warnings.append(f"the CPU has been throttled since the node started (core {since_start['core']}, package {since_start['package']} times)")
        return ({"core_count": now["core"], "package_count": now["package"], "since_start": since_start, "since_last_call": since_last,
                 "increased_since_start": any(since_start.values()), "increased_since_last_call": any(since_last.values())}, warnings)

    def _power(self, indexes: list[int]) -> dict[int, float | None]:
        """Watts per package from two intel-rapl energy readings; None the first time, and None where the counters cannot be read."""
        sample, t = rapl_energy(self.sys), self._clock()
        with self._lock:
            before, self._rapl = self._rapl, ((t, sample) if sample else None)
        out: dict[int, float | None] = {i: None for i in indexes}
        if not sample or not before:
            return out
        t0, old = before
        if t <= t0:
            return out
        for pkg, (energy, rng) in sample.items():
            if pkg in old and pkg in out:
                diff = energy - old[pkg][0]
                if diff < 0:
                    diff += rng                                       # the counter wrapped
                out[pkg] = round(diff / 1e6 / (t - t0), 1)
        return out

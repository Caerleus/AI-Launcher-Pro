"""Parsers for the text printed by rocm-smi and sensors (kept apart from the service so they are easy to test)."""
from __future__ import annotations

import fnmatch
import re

from .gpuid import normalise


def parse_vram(text: str) -> dict[str, dict]:
    """`rocm-smi --showmeminfo vram` -> {"0": {"total_mb": ..., "used_mb": ...}}"""
    out: dict[str, dict] = {}
    for m in re.finditer(r"GPU\[(\d+)\]\s*:\s*VRAM Total( Used)? Memory \(B\):\s*(\d+)", text):
        out.setdefault(m.group(1), {})["used_mb" if m.group(2) else "total_mb"] = int(m.group(3)) // (1024 * 1024)
    return out


_GPU_LINE = re.compile(r"^GPU\[(\d+)\]\s*:\s*(.*)$")
_TEMP = re.compile(r"^Temperature \(Sensor (\w+)\) \(C\):\s*(\S+)")
_POWER = re.compile(r"^(?:Average|Current Socket) Graphics Package Power \(W\):\s*(\S+)")
_BUS = re.compile(r"^PCI Bus:\s*(\S+)")
_USE = re.compile(r"^GPU use \(%\):\s*(\S+)")


def _number(text: str, integer: bool = False):
    return (int(float(text)) if integer else float(text)) if re.fullmatch(r"\d+(\.\d+)?", text) else None      # "N/A" and anything else -> None


def parse_rocm_smi(text: str) -> dict[str, dict]:
    """`rocm-smi --showuse --showmeminfo vram --showtemp --showpower` (stdout and stderr together) -> {"1": {...}} for every GPU it reports.
    Each entry: total_mb, used_mb, utilization_pct, power_w, temperatures_c ({"edge": 33.0, "junction": 36.0, "memory": 32.0}, or None when the
    GPU prints no temperature at all) and temperature_c (the hottest of them, or None). Values printed as N/A, and lines of noise such as
    `Expected integer value from monitor, but got ""` or `GPU[0] : get_power_avg, Unexpected data received`, give None / are ignored: nothing is invented."""
    gpus: dict[str, dict] = {}

    def gpu(i: str) -> dict:
        return gpus.setdefault(i, {"total_mb": None, "used_mb": None, "utilization_pct": None, "power_w": None, "temperatures_c": None, "temperature_c": None})

    for raw in text.splitlines():
        m = _GPU_LINE.match(raw.strip())
        if not m:
            continue
        i, rest = m.groups()
        if t := _TEMP.match(rest):
            g = gpu(i)
            value = _number(t.group(2))
            if value is not None:
                g["temperatures_c"] = {**(g["temperatures_c"] or {}), t.group(1): value}
                g["temperature_c"] = max(g["temperatures_c"].values())
        elif p := _POWER.match(rest):
            gpu(i)["power_w"] = _number(p.group(1))
        elif u := _USE.match(rest):
            gpu(i)["utilization_pct"] = _number(u.group(1), integer=True)
        elif v := re.match(r"^VRAM Total( Used)? Memory \(B\):\s*(\d+)", rest):
            gpu(i)["used_mb" if v.group(1) else "total_mb"] = int(v.group(2)) // (1024 * 1024)
    return gpus


def parse_rocm_bus(text: str) -> dict[str, str]:
    """`rocm-smi --showbus` -> {"0000:0b:00.0": "0"}: which of rocm-smi's own numbers is the card at a PCI address. Empty when it does not say."""
    out = {}
    for raw in text.splitlines():
        if (m := _GPU_LINE.match(raw.strip())) and (b := _BUS.match(m.group(2))) and (address := normalise(b.group(1))):
            out[address] = m.group(1)
    return out


def _ignored(chip: str, label: str, patterns) -> bool:
    """A pattern matches the sensor's own name (`fan4`, every chip) or `chip:name` (`nct6779-isa-0290:fan4`); shell-style `*` and `?`, case counts."""
    return any(fnmatch.fnmatchcase(label, p) or fnmatch.fnmatchcase(f"{chip}:{label}", p) for p in patterns)


_READING_PRIORITY = ("edge", "Tctl", "Package", "junction")        # the temperature that says whether a stopped fan is a problem: the card's edge first (a hot junction is normal)
_READING = re.compile(r"^(edge|junction|Tctl|Package[^:]*):\s+\+?(-?\d+(?:\.\d+)?)")


def _block_temperature(entries: list[str]) -> float | None:
    found: dict[str, float] = {}
    for ln in entries:
        if m := _READING.match(ln):
            found.setdefault(next((k for k in _READING_PRIORITY if m.group(1).startswith(k)), m.group(1)), float(m.group(2)))
    return next((found[k] for k in _READING_PRIORITY if k in found), None)


def parse_sensors(text: str, ignore=(), stop_ok_below_c: float = 0) -> dict:
    """Temperatures and fans, each line prefixed with its chip (the header line `sensors` prints above a block, for example
    `amdgpu-pci-4300`), so that `fan1 0 RPM` can be traced to a device. A fan at 0 RPM is reported in `alarms` (with its chip), unless the owner
    listed it in `sensors_ignore`: then its line stays (marked) and `ignored` names it, but there is no alarm.

    `stop_ok_below_c` (config `fan_stop_ok_below_c`): a card stops its fan on purpose while it is cool (the kind-A card does). When the same chip shows a temperature
    (edge, else Tctl, Package, junction) below this value, a 0 RPM fan is normal: its line is marked, there is no alarm. At or above it, or with no
    temperature to judge by (a motherboard header), the alarm stays. 0 turns this off."""
    blocks: list[tuple[str, list[str]]] = []             # (chip, the lines of its block that matter)
    chip = ""
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            chip = ""                                   # a blank line ends a block
        elif not raw[:1].isspace() and ":" not in ln:
            chip = ln                                   # "amdgpu-pci-4300": the header of the next block
            blocks.append((chip, []))
        elif re.search(r"edge|junction|Tctl|Package|fan\d", ln):
            if not blocks or blocks[-1][0] != chip or not chip:
                blocks.append((chip, []))
            blocks[-1][1].append(ln)
    lines, alarms, ignored = [], [], []
    for chip, entries in blocks:
        label = f"{chip}: " if chip else ""
        temp = _block_temperature(entries) if stop_ok_below_c else None
        for ln in entries:
            m = re.match(r"(fan\d+):\s+0 RPM", ln)
            skip = bool(m) and _ignored(chip, m.group(1), ignore)
            cool = bool(m) and not skip and temp is not None and temp < stop_ok_below_c
            lines.append(label + ln + ("  (ignored: sensors_ignore)" if skip else f"  (stopped on purpose: the card is at {temp:g} °C)" if cool else ""))
            if m and skip:
                ignored.append(f"{chip}:{m.group(1)}" if chip else m.group(1))
            elif m and not cool:
                alarms.append(f"{m.group(1)} is at 0 RPM" + (f" ({chip})" if chip else "") + (f" while the card is at {temp:g} °C" if temp is not None else ""))
    return {"lines": lines, "alarms": alarms, **({"ignored": ignored} if ignored else {})}

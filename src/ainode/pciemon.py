"""PCIe error counters (AER) for node_pcie and the warnings of node_status: every PCI device that reports them, found by looking, never by address.

Readers only, from /sys, no root and no command run. The kernel keeps cumulative counters per device in `aer_dev_correctable`, `aer_dev_nonfatal` and
`aer_dev_fatal` (one `Name count` line each, ending with a TOTAL_ERR_* line); a device or a kernel without them is simply not listed. A counter that
goes DOWN means the machine restarted (or the device was reset): that sample counts from zero, never as a negative number.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

from .alerts import warning
from . import gpuid
from .statefile import READABLE, append_line, write_text

KINDS = ("correctable", "nonfatal", "fatal")
# PCI class (the high 16 bits of /sys/.../class) -> what the page shows. Anything not listed is "other".
CLASSES = {0x0300: "gpu", 0x0302: "gpu", 0x0380: "gpu", 0x0108: "nvme", 0x0106: "sata", 0x0200: "network", 0x0280: "network",
           0x0604: "bridge", 0x0600: "bridge", 0x0c03: "usb"}


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def parse_counters(text: str | None) -> dict[str, int]:
    """`BadTLP 96` lines -> {"BadTLP": 96, ...}; the TOTAL_ERR_* line is kept as "total". A line that is not `name number` is skipped."""
    out: dict[str, int] = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        out["total" if parts[0].startswith("TOTAL_ERR") else parts[0]] = int(parts[1])
    return out


def kind_of(class_text: str | None) -> str:
    try:
        return CLASSES.get(int((class_text or "").strip(), 16) >> 8, "other")
    except ValueError:
        return "other"


def read_devices(sys: Path = Path("/sys"), unread: frozenset[str] = frozenset()) -> dict[str, dict]:
    """address -> {"kind", "vendor", "device", "correctable": {...}, "nonfatal": {...}, "fatal": {...}} for every device that has at least one AER file."""
    out: dict[str, dict] = {}
    try:
        folders = sorted((sys / "bus" / "pci" / "devices").iterdir())
    except OSError:
        return out
    for d in folders:
        if d.name in unread:
            continue
        counters = {k: parse_counters(_read(d / f"aer_dev_{k}")) for k in KINDS}
        if not any(counters.values()):
            continue
        out[d.name] = {"kind": kind_of(_read(d / "class")), "vendor": (_read(d / "vendor") or "").strip(), "device": (_read(d / "device") or "").strip(), **counters}
    return out


def totals(entry: dict) -> dict[str, int]:
    return {k: entry[k].get("total", sum(v for n, v in entry[k].items() if n != "total")) for k in KINDS}


class AerTracker:
    """Keeps one sample of the totals per `interval` seconds (default one hour) and says how many errors came in the last hour and the last `window` hours.

    `warn_per_hour`: correctable errors in the last hour from which a device is "warn" (a few isolated ones are normal). Any non-fatal or fatal error is "crit".
    """

    def __init__(self, sys: Path = Path("/sys"), interval: int = 3600, window_hours: int = 24, warn_per_hour: int = 20, clock=time.time,
                 path: Path | str | None = None, no_read: tuple[str, ...] = ()):
        self.no_read = tuple(no_read)                    # gpu_no_read: cards that are never read
        self.sys, self.interval, self.warn_per_hour, self._clock = sys, max(1, interval), warn_per_hour, clock
        self._keep = max(2, window_hours * 3600 // self.interval + 1)
        self._samples: deque[tuple[float, dict[str, dict[str, int]]]] = deque(maxlen=self._keep)
        self._lock = threading.Lock()
        self._devices: dict[str, dict] = {}
        self.path = Path(path) if path else None
        if self.path:
            self._load()

    def _load(self) -> None:
        """Read the samples back (a restart of the node must not forget the last hours); a line that cannot be read is skipped, then the file is rewritten without the old ones."""
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        for line in lines[-self._keep:]:
            try:
                row = json.loads(line)
                self._samples.append((float(row["t"]), {str(a): {k: int(v) for k, v in t.items() if k in KINDS} for a, t in row["totals"].items()}))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        self._write_all()

    def _write_all(self) -> None:
        try:
            write_text(self.path, "".join(json.dumps({"t": t, "totals": tot}) + "\n" for t, tot in self._samples), READABLE)
        except OSError:
            pass   # the record is a convenience: a failing write never stops the node

    def _append(self, t: float, tot: dict) -> None:
        try:
            append_line(self.path, json.dumps({"t": t, "totals": tot}))
        except OSError:
            pass

    def poll(self, force: bool = False) -> bool:
        """Takes a sample when the interval has passed since the last one (or `force`). Returns True when one was taken."""
        now = self._clock()
        with self._lock:
            if self._samples and self._samples[-1][0] > now:                 # the clock went back: a later sample would keep the next ones out until its time comes
                self._samples = deque((s for s in self._samples if s[0] <= now), maxlen=self._keep)
                force = True
                if self.path:
                    self._write_all()
            if self._samples and not force and now - self._samples[-1][0] < self.interval:
                return False
            self._devices = read_devices(self.sys, gpuid.unread_addresses(self.sys, self.no_read))
            tot = {a: totals(e) for a, e in self._devices.items()}
            self._samples.append((now, tot))
            if self.path:
                self._append(now, tot)
            return True

    @staticmethod
    def _delta(older: dict[str, int] | None, newer: dict[str, int], kind: str) -> int:
        new = newer.get(kind, 0)
        old = (older or {}).get(kind)
        return new if old is None or new < old else new - old   # a counter that went down: the machine restarted, count from zero

    def _added(self, addr: str, seconds: float) -> dict[str, int]:
        """Errors that arrived in the last `seconds`, summed over the samples inside that span (each step against the one before it)."""
        added = dict.fromkeys(KINDS, 0)
        samples = list(self._samples)
        if not samples:
            return added
        limit = samples[-1][0] - seconds
        for before, after in zip(samples, samples[1:]):
            if after[0] <= limit or addr not in after[1]:
                continue
            for k in KINDS:
                added[k] += self._delta(before[1].get(addr), after[1][addr], k)
        return added

    def report(self) -> dict:
        self.poll()
        with self._lock:
            if not self._devices:                  # after a restart the samples come back from the file but the list does not: read it now (no new sample)
                self._devices = read_devices(self.sys, gpuid.unread_addresses(self.sys, self.no_read))
            devices = []
            for addr, e in self._devices.items():
                now_totals = totals(e)
                hour, day = self._added(addr, 3600), self._added(addr, self._keep * self.interval)
                level = "crit" if now_totals["nonfatal"] or now_totals["fatal"] else "warn" if hour["correctable"] >= self.warn_per_hour else "ok"
                devices.append({"address": addr, "kind": e["kind"], "vendor": e["vendor"], "device": e["device"], "since_boot": now_totals,
                                "last_hour": hour, "window": day, "types": dict(e["correctable"]), "level": level})
            devices.sort(key=lambda d: ({"crit": 0, "warn": 1, "ok": 2}[d["level"]], -sum(d["since_boot"].values()), d["address"]))
            samples = len(self._samples)
        worst = devices[0]["level"] if devices else "ok"
        return {"available": bool(devices), "devices": devices, "level": worst, "samples": samples, "interval_seconds": self.interval,
                "note": None if devices else "no PCI device reports AER counters here (the kernel may not have AER, or this is not Linux)"}

    def warnings(self) -> list[str]:
        """One line per device that is not "ok", for node_status."""
        out = []
        for d in self.report()["devices"]:
            if d["level"] == "ok":
                continue
            what = "non-fatal/fatal PCIe errors" if d["level"] == "crit" else f"{d['last_hour']['correctable']} correctable PCIe errors in the last hour"
            out.append(warning(f"{d['kind']} {d['address']}: {what}", d["level"]))
        return out

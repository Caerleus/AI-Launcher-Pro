"""GPU health for node_gpu_health, node_status warnings and `ainode gpu-health`: a card that works at half speed is reported, never silently.

Readers only, from /sys: no root, no command run, nothing set. The cards are found by looking at the PCI devices (class display), and named by PCI address
(`0000:43:00.0`): sysfs `cardN`, the HIP index and rocm-smi's index do not coincide on a machine with mixed cards, so no index is ever used as an identity.

What is checked (every number that decides is in `gpu_health:` of config.yaml, see GpuHealthSettings):
- clocks under load: a card that is busy (`gpu_busy_percent`) for `confirm_samples` readings in a row while its core or memory clock sits under a share of the
  top state is `crit` ("stuck": the incident of 15/12, sclk 859 / mclk 350 MHz at 99 % load, half the speed, no alert), and so is a loaded card far under its siblings;
- power cap, performance level, PCIe link: compared with what the owner declared in `expected:` (a lowered cap or a forced level that nobody declared is a `warn`,
  a link at Gen2 that the owner declared is not); the link speed is judged only while the card is busy (an idle card lowers it by itself);
- PCIe AER errors that arrived since the node started, next to the card.
Idle cards are never judged on their clocks: with no load the lowest state is the right one. That is what the load test is for (`gpu_health.load_test`, see gpucanary.py): a short
job the node runs on each idle card when it starts, which shows the clocks under load and a canary speed; its verdict stays in the report until the next run.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import pciemon
from .gpucanary import Baseline, LoadTestSettings, compare_siblings, judge_samples, parse_bench, parse_load_test

PERF_LEVELS = ("auto", "low", "high", "manual", "profile_standard", "profile_min_sclk", "profile_min_mclk", "profile_peak")
_ADDRESS = re.compile(r"(?:[0-9a-f]{4}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
_SETTING_KEYS = {"enabled", "clock_min_pct", "mem_clock_min_pct", "busy_min_pct", "confirm_samples", "sibling_pct", "probe_interval_seconds",
                 "history", "aer_warn", "expected", "load_test"}
_EXPECTED_KEYS = {"power_cap_w", "perf_level", "link_speed", "link_width"}


@dataclass(frozen=True)
class Expected:
    """What the owner says one card should be: any field left out is not checked."""
    power_cap_w: int | None = None
    perf_level: str | None = None
    link_speed: float | None = None          # GT/s (2.5, 5.0, 8.0, 16.0)
    link_width: int | None = None


@dataclass(frozen=True)
class GpuHealthSettings:
    enabled: bool = True
    clock_min_pct: int = 60                  # a loaded card whose core clock is under this % of its top state is stuck
    mem_clock_min_pct: int = 60              # the same for the memory clock
    busy_min_pct: int = 90                   # a card counts as loaded from this gpu_busy_percent
    confirm_samples: int = 3                 # readings in a row, all loaded and all low, before a card is called stuck
    sibling_pct: int = 60                    # a loaded card under this % of the core clock of its loaded same-model siblings is slow
    probe_interval_seconds: float = 1.0      # node_gpu_health takes `confirm_samples` readings this far apart before it answers (node_status never waits)
    history: int = 12                        # readings kept per card
    aer_warn: int = 20                       # correctable PCIe errors since the node started, from which a card is "warn"
    expected: dict[str, Expected] = field(default_factory=dict)      # PCI address -> what it should be
    load_test: LoadTestSettings | None = None                       # the short job that loads each idle card (gpucanary.py); None = no load test


def normalise_address(text: str) -> str:
    """`43:00.0` and `0000:43:00.0` are the same card."""
    t = str(text).strip().lower()
    if not _ADDRESS.fullmatch(t):
        raise ValueError(f"'{text}' is not a PCI address (use 43:00.0 or 0000:43:00.0)")
    return t if t.count(":") == 2 else f"0000:{t}"


def _gt(value) -> float:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(value))
    if not m:
        raise ValueError(f"link_speed '{value}' is not a speed in GT/s (2.5, 5.0, 8.0, 16.0)")
    return float(m.group(1))


def parse_settings(raw) -> GpuHealthSettings:
    """The `gpu_health:` block of config.yaml -> settings; ValueError says what to fix. None = every default."""
    if raw is None:
        return GpuHealthSettings()
    if not isinstance(raw, dict):
        raise ValueError("gpu_health must be a mapping (clock_min_pct, busy_min_pct, expected, ...)")
    if unknown := sorted(set(raw) - _SETTING_KEYS):
        raise ValueError(f"gpu_health: unknown key(s) {', '.join(unknown)}")
    values: dict = {}
    if "enabled" in raw:
        if not isinstance(raw["enabled"], bool):
            raise ValueError("gpu_health.enabled must be true or false")
        values["enabled"] = raw["enabled"]
    for key, low, high in (("clock_min_pct", 1, 100), ("mem_clock_min_pct", 1, 100), ("busy_min_pct", 1, 100), ("confirm_samples", 1, 20),
                           ("sibling_pct", 1, 100), ("history", 2, 600), ("aer_warn", 1, 100000)):
        if key in raw:
            v = raw[key]
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
                raise ValueError(f"gpu_health.{key} must be a whole number between {low} and {high}")
            values[key] = v
    if "probe_interval_seconds" in raw:
        v = raw["probe_interval_seconds"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 30:
            raise ValueError("gpu_health.probe_interval_seconds must be a number of seconds between 0 and 30")
        values["probe_interval_seconds"] = float(v)
    if (history := values.get("history")) is not None and history < values.get("confirm_samples", GpuHealthSettings.confirm_samples):
        raise ValueError("gpu_health.history must keep at least confirm_samples readings")
    expected: dict[str, Expected] = {}
    for addr, spec in (raw.get("expected") or {}).items():
        if not isinstance(spec, dict) or (bad := sorted(set(spec) - _EXPECTED_KEYS)):
            raise ValueError(f"gpu_health.expected.{addr} must be a mapping with only {', '.join(sorted(_EXPECTED_KEYS))}")
        cap, level, speed, width = spec.get("power_cap_w"), spec.get("perf_level"), spec.get("link_speed"), spec.get("link_width")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 1000):
            raise ValueError(f"gpu_health.expected.{addr}.power_cap_w must be a whole number of watts between 1 and 1000")
        if level is not None and level not in PERF_LEVELS:
            raise ValueError(f"gpu_health.expected.{addr}.perf_level must be one of {', '.join(PERF_LEVELS)}")
        if width is not None and (isinstance(width, bool) or not isinstance(width, int) or width not in (1, 2, 4, 8, 16)):
            raise ValueError(f"gpu_health.expected.{addr}.link_width must be 1, 2, 4, 8 or 16")
        expected[normalise_address(addr)] = Expected(cap, level, _gt(speed) if speed is not None else None, width)
    return GpuHealthSettings(**values, expected=expected, load_test=parse_load_test(raw.get("load_test")))


# ── readers ──────────────────────────────────────────────────────────────────────────────────────
def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _int(path: Path) -> int | None:
    t = _read(path)
    try:
        return int(t) if t is not None else None
    except ValueError:
        return None


def parse_dpm(text: str | None) -> tuple[int | None, int | None]:
    """`pp_dpm_sclk` -> (the state in use, the highest state), in MHz. Lines are `1: 1000Mhz *`; the one with the star is the one in use."""
    cur = top = None
    for line in (text or "").splitlines():
        m = re.match(r"\s*\d+:\s*(\d+)\s*mhz(\s*\*)?", line, re.I)
        if m:
            mhz = int(m.group(1))
            top = mhz if top is None else max(top, mhz)
            if m.group(2):
                cur = mhz
    return cur, top


def parse_profile(text: str | None) -> str | None:
    """`pp_power_profile_mode` -> the name of the profile with the star (`3D_FULL_SCREEN`), or None."""
    for line in (text or "").splitlines():
        m = re.match(r"\s*\d+\s+(\S+)\s*\*", line)
        if m:
            return m.group(1)
    return None


def _clock(base: Path, name: str) -> dict | None:
    text = _read(base / f"pp_dpm_{name}")
    if text is None:
        return None
    cur, top = parse_dpm(text)
    return {"mhz": cur, "max_mhz": top, "pct": round(100 * cur / top) if cur is not None and top else None}


def _watts(path: Path) -> float | None:
    v = _int(path)
    return round(v / 1_000_000, 1) if v is not None else None


def read_card(base: Path) -> dict:
    """One display device from /sys/bus/pci/devices/<address>: everything below is read, a file the driver does not give is None."""
    hwmon = sorted(base.glob("hwmon/hwmon*"))
    cap = next((w for h in hwmon if (w := _watts(h / "power1_cap")) is not None), None)
    default = next((w for h in hwmon if (w := _watts(h / "power1_cap_default")) is not None), None)
    cards = sorted(p.name for p in base.glob("drm/card[0-9]*"))
    clocks = {n: c for n in ("sclk", "mclk", "fclk") if (c := _clock(base, n)) is not None}
    return {"address": base.name, "card": cards[0] if cards else None, "vendor": _read(base / "vendor"), "device": _read(base / "device"),
            "busy_pct": _int(base / "gpu_busy_percent"), "clocks": clocks or None,
            "power": {"cap_w": cap, "default_w": default}, "perf_level": _read(base / "power_dpm_force_performance_level"),
            "profile": parse_profile(_read(base / "pp_power_profile_mode")),
            "link": {"speed_gt": _gt_or_none(_read(base / "current_link_speed")), "max_speed_gt": _gt_or_none(_read(base / "max_link_speed")),
                     "width": _int(base / "current_link_width"), "max_width": _int(base / "max_link_width")}}


def _gt_or_none(text: str | None) -> float | None:
    try:
        return _gt(text) if text else None
    except ValueError:
        return None


def read_cards(sys: Path) -> list[dict]:
    out = []
    try:
        folders = sorted((sys / "bus" / "pci" / "devices").iterdir())
    except OSError:
        return out
    for d in folders:
        if pciemon.kind_of(_read(d / "class")) == "gpu":
            out.append(read_card(d))
    return out


def address_of(sys: Path, devices) -> str | None:
    """The PCI address behind the device files a configured card hands to a container (`/dev/dri/card1` -> `0000:0b:00.0`), or None. The render node is read first: it keeps its number
    when the kernel renumbers the `cardN` nodes, which an old entry of config.yaml would then point at another card or at none."""
    for name in sorted((Path(dev).name for dev in devices), key=lambda n: not n.startswith("renderD")):
        if name.startswith(("card", "renderD")):
            try:
                found = (Path(sys) / "class" / "drm" / name / "device").resolve().name
            except OSError:
                continue
            if _ADDRESS.fullmatch(found):
                return found if found.count(":") == 2 else f"0000:{found}"
    return None


# ── the judge ────────────────────────────────────────────────────────────────────────────────────
class GpuHealth:
    """Keeps the last `history` readings of every card (from node_status and node_gpu_health calls) and judges them against the settings."""

    def __init__(self, sys: Path, settings: GpuHealthSettings, clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep, base_dir: Path | None = None):
        self.sys, self.settings, self._clock, self._sleep = Path(sys), settings, clock, sleep
        lt = settings.load_test
        self.baseline = Baseline(Path(base_dir) / lt.baseline_file if base_dir and lt else None)
        self.load_results: dict[str, dict] = {}          # PCI address -> the last load test of that card (kept until the next one)
        self.untested: dict[str, str] = {}               # entry of `gpus` in config.yaml -> why the last pass skipped it (its device files match no GPU of this machine)
        self._tap: tuple[str, list] | None = None         # (address, rows): every reading of that card while a load test runs, however long it takes
        self._hist: dict[str, deque] = {}
        self._lock = threading.Lock()
        self.started = clock()
        self._aer0 = {a: pciemon.totals(e) for a, e in pciemon.read_devices(self.sys).items()}     # what the counters said when the node started
        self.sample()                                                                              # the reading at start-up: the first thing the node knows about its cards

    # readings
    def sample(self) -> list[dict]:
        cards = read_cards(self.sys) if self.settings.enabled else []
        now = self._clock()
        with self._lock:
            for c in cards:
                row = self._row(c, now)
                self._hist.setdefault(c["address"], deque(maxlen=self.settings.history)).append(row)
                if self._tap and self._tap[0] == c["address"]:
                    self._tap[1].append(row)
        return cards

    @staticmethod
    def _row(card: dict, now: float) -> dict:
        clocks = card["clocks"] or {}
        return {"t": now, "busy_pct": card["busy_pct"], "sclk_pct": clocks.get("sclk", {}).get("pct"), "mclk_pct": clocks.get("mclk", {}).get("pct"),
                "sclk_mhz": clocks.get("sclk", {}).get("mhz")}

    # the load test: the node starts the job (service.py), this keeps the clocks it saw and the verdict
    def run_load_test(self, address: str, execute: Callable[[], tuple[bool, str]], settle: bool = True) -> dict:
        """Runs `execute` (it starts the job and returns (ok, its output or the error)) while reading the cards every `probe_interval_seconds`, then judges the readings of `address`.
        With `settle` (the default) the speed is also compared with the saved best and kept at once; a pass over several cards passes False and calls `settle_load_tests` after the last one,
        so the cards of one model are compared with each other before any speed becomes a reference."""
        s, own, stop = self.settings, [], threading.Event()
        self._tap = (address, own)

        def watch():
            while not stop.wait(max(0.2, s.probe_interval_seconds)):
                self.sample()
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            ok, text = execute()
        finally:
            stop.set()
            watcher.join(5)
            self.sample()
            self._tap = None
        verdict = judge_samples(own, s.busy_min_pct, s.clock_min_pct, s.mem_clock_min_pct, s.confirm_samples)
        measured = parse_bench(text) if ok else {}
        base = self.sys / "bus" / "pci" / "devices" / address
        result = {"at": self._clock(), "ok": ok, "model": f"{_read(base / 'vendor')}:{_read(base / 'device')}", **verdict, **measured,
                  "error": None if ok else (text or "the job failed")[-300:]}
        if ok and verdict["stuck"] is False and measured and (versus := self.baseline.compare(address, measured)):      # against the best before this run (nothing to compare with on the first run)
            result["vs_best_pct"] = versus
        self.load_results[address] = result
        if settle:
            self.settle_load_tests([address])
        return result

    def settle_load_tests(self, addresses: list[str]) -> None:
        """After a pass of load tests: each card's speed against the best card of its model in the same pass (`vs_siblings_pct`), then the saved best speeds are raised by the cards
        that ran fine, are not stuck and are not far under their siblings: a slow card never becomes the reference, not even on the first run."""
        lt = self.settings.load_test
        runs = {a: self.load_results[a] for a in addresses if a in self.load_results and self.load_results[a]["ok"]}
        versus = compare_siblings(runs)
        for a, r in runs.items():
            if a in versus:
                r["vs_siblings_pct"] = versus[a]
            slow = bool(lt) and min(versus.get(a, {"x": 100}).values()) < lt.sibling_speed_warn_pct
            if r["stuck"] is False and not slow and any(k in r for k in ("pp_tps", "tg_tps")):
                self.baseline.remember(a, {k: r[k] for k in ("pp_tps", "tg_tps") if k in r})

    def set_untested(self, untested: dict[str, str]) -> None:
        """After a pass: the configured cards it could not test, with the reason. They stay reported until a later pass tests them."""
        self.untested = dict(untested)

    def _untested_findings(self) -> list[dict]:
        return [{"address": "", "card": f"gpus[{key}]", "level": "warn", "check": "load_test_not_run", "message": why} for key, why in self.untested.items()]

    def _aer_since_start(self, address: str) -> dict[str, int] | None:
        entry = pciemon.read_devices(self.sys).get(address)
        if entry is None:
            return None
        now, before = pciemon.totals(entry), self._aer0.get(address, {})
        return {k: (now[k] if k not in before or now[k] < before[k] else now[k] - before[k]) for k in pciemon.KINDS}

    def _loaded(self, sample: dict) -> bool:
        return sample["busy_pct"] is not None and sample["busy_pct"] >= self.settings.busy_min_pct

    # judgement
    def _findings(self, cards: list[dict]) -> dict[str, list[dict]]:
        s = self.settings
        found: dict[str, list[dict]] = {c["address"]: [] for c in cards}

        def add(address, level, check, message):
            found[address].append({"level": level, "check": check, "message": message})

        for c in cards:
            a = c["address"]
            with self._lock:
                recent = list(self._hist.get(a, ()))[-s.confirm_samples:]
            if len(recent) >= s.confirm_samples and all(self._loaded(r) for r in recent):
                low = [n for n, floor in (("core", s.clock_min_pct), ("memory", s.mem_clock_min_pct))
                       if all(r["sclk_pct" if n == "core" else "mclk_pct"] is not None and r["sclk_pct" if n == "core" else "mclk_pct"] < floor for r in recent)]
                if low:
                    clocks = c["clocks"] or {}
                    add(a, "crit", "clocks_stuck", f"busy ({recent[-1]['busy_pct']}%) but the {' and '.join(low)} clock stays low: "
                        f"sclk {clocks.get('sclk', {}).get('mhz')} / mclk {clocks.get('mclk', {}).get('mhz')} MHz "
                        f"(top {clocks.get('sclk', {}).get('max_mhz')} / {clocks.get('mclk', {}).get('max_mhz')}); the card runs at a fraction of its speed. "
                        "Setting the level or the cap again does not free it: power the machine off completely (power cable out) and start it again")
            exp, power, link = s.expected.get(a), c["power"], c["link"]
            if power["cap_w"] is not None:
                if exp and exp.power_cap_w is not None and abs(power["cap_w"] - exp.power_cap_w) > 1:
                    add(a, "warn", "power_cap", f"power cap {power['cap_w']:g} W, declared {exp.power_cap_w} W (a cap set by hand is lost at reboot: apply it again)")
                elif not (exp and exp.power_cap_w is not None) and power["default_w"] is not None and power["cap_w"] < power["default_w"] - 1:
                    add(a, "warn", "power_cap", f"power cap {power['cap_w']:g} W is under the card's default {power['default_w']:g} W and gpu_health.expected does not declare it")
            if c["perf_level"] is not None:
                want = exp.perf_level if exp and exp.perf_level else "auto"
                if c["perf_level"] != want:
                    add(a, "warn", "perf_level", f"performance level '{c['perf_level']}', {'declared' if exp and exp.perf_level else 'default'} '{want}'")
            want_width = exp.link_width if exp and exp.link_width else link["max_width"]
            if link["width"] is not None and want_width and link["width"] < want_width:
                add(a, "warn", "link_width", f"PCIe link x{link['width']}, expected x{want_width}")
            last = self._hist.get(a)
            if last and self._loaded(last[-1]):                       # an idle card lowers its link speed by itself
                want_speed = exp.link_speed if exp and exp.link_speed else link["max_speed_gt"]
                if link["speed_gt"] is not None and want_speed and link["speed_gt"] < want_speed:
                    add(a, "warn", "link_speed", f"PCIe link at {link['speed_gt']:g} GT/s while busy, expected {want_speed:g} GT/s")
            aer = self._aer_since_start(a)
            if aer and (aer["nonfatal"] or aer["fatal"]):
                add(a, "crit", "aer", f"{aer['nonfatal']} non-fatal and {aer['fatal']} fatal PCIe errors since the node started")
            elif aer and aer["correctable"] >= s.aer_warn:
                add(a, "warn", "aer", f"{aer['correctable']} correctable PCIe errors since the node started")
            self._load_test_findings(a, add)
        # a loaded card far under its same-model siblings (all loaded): the one that stays low while the others run
        groups: dict[tuple, list[dict]] = {}
        for c in cards:
            h = self._hist.get(c["address"])
            if h and self._loaded(h[-1]) and h[-1]["sclk_mhz"]:
                groups.setdefault((c["vendor"], c["device"]), []).append(c)
        for members in groups.values():
            for c in members:
                others = sorted(self._hist[o["address"]][-1]["sclk_mhz"] for o in members if o is not c)
                if others and not any(f["check"] == "clocks_stuck" for f in found[c["address"]]):
                    median = others[len(others) // 2]
                    mine = self._hist[c["address"]][-1]["sclk_mhz"]
                    if mine < median * s.sibling_pct / 100:
                        add(c["address"], "warn", "slower_than_siblings", f"core clock {mine} MHz while the same model on {', '.join(o['address'] for o in members if o is not c)} runs at {median} MHz")
        return found

    def _load_test_findings(self, a: str, add) -> None:
        r = self.load_results.get(a)
        if r is None:
            return
        if not r["ok"]:
            add(a, "warn", "load_test_failed", f"the load test could not run: {r['error']}")
        elif r["stuck"]:
            add(a, "crit", "load_test_stuck", f"under the load test ({r['loaded']} of {r['readings']} readings busy) the core clock stayed at {r['sclk_pct_median']:g}% and the memory clock at "
                f"{r['mclk_pct_median']:g}% of the top state: the card runs at a fraction of its speed. Power the machine off completely (power cable out) and start it again")
        elif r["stuck"] is None:
            add(a, "warn", "load_test_not_loaded", f"the load test did not load the card ({r['loaded']} of {r['readings']} readings busy): its clocks could not be judged")
        lt = self.settings.load_test
        if r["stuck"] is not True and (sib := r.get("vs_siblings_pct")) and lt:        # a stuck card is already crit above
            low = min(sib.values())
            if low < lt.sibling_speed_warn_pct:
                label = ", ".join(f"{ {'pp_pct': 'prefill', 'tg_pct': 'generation'}[k] } {v}%" for k, v in sib.items())
                add(a, "crit" if low < lt.sibling_speed_crit_pct else "warn", "sibling_speed",
                    f"in the load test this card ran at {label} of the best card of the same model in the same pass (warn under {lt.sibling_speed_warn_pct}%, crit under {lt.sibling_speed_crit_pct}%)")
        floor = lt.canary_min_pct if lt else 70
        for key, label in (("pp_pct", "prefill"), ("tg_pct", "generation")):
            pct = (r.get("vs_best_pct") or {}).get(key)
            if pct is not None and pct < floor:
                add(a, "warn", "canary_slow", f"the load test's {label} speed is {pct}% of the best this card has shown (warn under {floor}%)")

    def report(self, probe: bool = True) -> dict:
        """The answer of node_gpu_health. With `probe` it first takes `confirm_samples` readings (the cards under load show their clocks only over a few seconds)."""
        if not self.settings.enabled:
            return {"available": False, "level": "ok", "gpus": [], "findings": [], "note": "gpu_health.enabled is false in config.yaml"}
        cards = self.sample()
        for _ in range(self.settings.confirm_samples - 1 if probe else 0):
            self._sleep(self.settings.probe_interval_seconds)
            cards = self.sample()
        if not cards:
            return {"available": False, "level": "ok", "gpus": [], "findings": [], "note": "no display device found under /sys/bus/pci/devices (not Linux, or no GPU)"}
        found = self._findings(cards)
        rank = {"crit": 0, "warn": 1}
        gpus, flat = [], []
        for c in cards:
            fs = sorted(found[c["address"]], key=lambda f: rank[f["level"]])
            gpus.append({**c, "level": fs[0]["level"] if fs else "ok", "findings": fs, "aer_since_start": self._aer_since_start(c["address"]), "load_test": self.load_results.get(c["address"]),
                         "expected": vars(self.settings.expected[c["address"]]) if c["address"] in self.settings.expected else None})
            flat += [{"address": c["address"], "card": c["card"], **f} for f in fs]
        flat += self._untested_findings()
        gpus.sort(key=lambda g: (rank.get(g["level"], 2), g["address"]))
        flat.sort(key=lambda f: (rank[f["level"]], f["address"]))
        return {"available": True, "level": flat[0]["level"] if flat else "ok", "gpus": gpus, "findings": flat,
                "node_started": self.started, "readings_kept": self.settings.history,
                "judged_on": {k: getattr(self.settings, k) for k in ("clock_min_pct", "mem_clock_min_pct", "busy_min_pct", "confirm_samples", "sibling_pct")},
                "note": "clocks are judged only while a card is busy; an idle card at its lowest state is normal"}

    def warnings(self) -> list[str]:
        """One line per finding, for node_status. Takes one reading and never waits: the judgement uses the readings the earlier calls left."""
        if not self.settings.enabled:
            return []
        cards = self.sample()
        if not cards:
            return []
        found = self._findings(cards)
        return [f"GPU {c['address']}{' (' + c['card'] + ')' if c['card'] else ''}: {f['message']}" for c in cards for f in found[c["address"]]] + [f"{f['card']}: {f['message']}" for f in self._untested_findings()]

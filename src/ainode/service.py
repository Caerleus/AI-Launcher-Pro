"""The one layer of functions behind every door.

MCP tools, REST routes and the web page all call `NodeService.dispatch`, so the same permission
check and the same audit line apply no matter how a call arrives. To add a capability: add a method
decorated with @action(level) and it appears everywhere.
"""
from __future__ import annotations

import dataclasses
import functools
import inspect
import json
import logging
import os
import re
import shlex
import socket
import threading
import posixpath
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError, validate_call

from . import __version__, buildinfo, cpumon, fansmon, gpuhealth, pciemon, preview, diskmon, history as history_mod, inference, netcheck, fallback, gpubackends, gpudetect, gpuid, hardware, identity, inventory, winsys
from .audit import PERIODS, AuditLog
from . import alerts, heat, statefile, trend as trend_mod
from . import benchmark as benchmark_mod, boot as boot_mod, engines as engines_mod, gpuarch, hwconfig, models as models_mod, modelsearch, shellaccess, storage as storage_mod, update as update_mod
from .config import ConfigError, NodeConfig, engine_path_ok
from .executor import Executor
from .jobs import JobFailed, JobManager, UnknownJob
from .launcher import ENGINE_BINARY, BadRequest, Busy, ImageUnavailable, Launcher, LaunchError, ProfileLoadFailed, http_get, http_health, http_post_json
from .permissions import Level, is_allowed
from .presets import Preset, adhoc_id
from .profiles import Profile, ProfileError, check_profile, set_aside, write_profile
from .recipes import RecipeEngine, RecipeError, RecipeFailed
from .shared import SharedDict
from .wol import WOL_PORT, send_magic_packet


log = logging.getLogger(__name__)


class ActionError(Exception):
    http_status = 500


class UnknownAction(ActionError):
    http_status = 404


class PermissionDenied(ActionError):
    http_status = 403


class BadArguments(ActionError):
    http_status = 422


class ActionFailed(ActionError):
    http_status = 500


class UnknownJobError(ActionError):
    http_status = 404


class BusyError(ActionError):
    http_status = 409


SHUTDOWN_BIN = "/usr/sbin/shutdown"
SHUTDOWN_MESSAGE = "Shutdown-requested-by-ainode"
SHUTDOWN_COMMAND = ["sudo", "-n", SHUTDOWN_BIN, "-h", "+1", SHUTDOWN_MESSAGE]
SUSPEND_COMMAND = ["sudo", "-n", "/usr/bin/systemctl", "suspend"]         # install.sh allows exactly this (a test keeps the two equal)
SUSPEND_DELAY_SECONDS = 5.0                                                # time to answer the caller before the machine goes to sleep
SYSTEMCTL = "/usr/bin/systemctl"
SUSPEND_COMMAND_SYSTEMD = [SYSTEMCTL, "suspend"]                          # `power: systemd`: no sudo, so this user needs a polkit rule
POWEROFF_COMMAND_SYSTEMD = [SYSTEMCTL, "poweroff"]                        # same, for node_shutdown
SHUTDOWN_DELAY_SECONDS = 60.0                                             # node_shutdown waits this long before it powers off, in both modes


def action(level: Level):
    def mark(fn):
        fn._action_level = level
        return fn
    return mark


class NodeService:
    def __init__(self, config: NodeConfig, presets: dict[str, Preset], executor: Executor, audit: AuditLog,
                 proc_root=None, sys_root=None, health_probe=http_health, sleep=None, profiles: dict[str, Profile] | None = None,
                 wol_sender=send_magic_packet, dev_root=None, host_root=None, windows_host=None, http_reader=http_get, http_poster=http_post_json):
        self.config, self.presets, self.executor, self.audit = config, SharedDict(presets), executor, audit
        self.profiles = SharedDict(profiles or {})
        # On Windows there is no /proc or /sys: the readers ask PowerShell instead (tests pass a WindowsHost to exercise this on Linux)
        self._win = windows_host if windows_host is not None else (winsys.WindowsHost(executor) if os.name == "nt" else None)
        self._wol_sender = wol_sender
        self.launcher = Launcher(config, self.presets, executor, health_probe, sleep, proc_root=proc_root or "/proc")
        self.jobs = JobManager()
        self._run_later = lambda delay, fn: threading.Timer(delay, fn).start()       # tests replace it
        self._power_lock, self._power_pending = threading.Lock(), None               # power: systemd keeps the pending shutdown here, so node_shutdown_cancel can stop it
        self.cpu_monitor = cpumon.CpuMonitor(proc_root or "/proc", sys_root or "/sys")        # remembers the throttle counters from the node's start
        self.recipes = RecipeEngine(config, executor, audit, proc_root=proc_root or "/proc", sys_root=sys_root or "/sys", host_root=host_root or "/", presets=self.presets, profiles=self.profiles)
        self._sizes = diskmon.SizeCache()
        self._http_get = http_reader
        self._http_post = http_poster
        self.benchmarks = benchmark_mod.Results(config.benchmarks_file, max_rows=config.benchmarks_max_rows, archive_dir=config.archive_dir)
        self._bench_lock = threading.Lock()                 # one speed test at a time: two at once would measure each other
        interval = max(config.history_interval_seconds, 1)
        self.hashes = models_mod.HashCache(config.hashes_file)          # SHA-256 of finished model files (model_checksum fills it, the node's own door reads it)
        self.history = history_mod.History(interval, max(1, config.history_hours * 3600 // interval), path=config.history_file,
                                           trend=trend_mod.Trend(config.trend_file, self._card_serials, doubt_hours=config.clock_doubt_hours) if config.trend_file else None, doubt_hours=config.clock_doubt_hours)
        self._sampling_cpu = cpumon.CpuMonitor(proc_root or "/proc", sys_root or "/sys")     # its own counters: the sampler must not use up node_status's throttle deltas
        self.headers = modelsearch.HeaderCache(config.model_headers_file)      # what each .gguf header says, read once per file
        self._sys = Path(sys_root or "/sys")
        self.caps = engines_mod.CapsStore(config.engine_caps_file)      # what the node found inside each image (version, backend, GPU families)
        self._scan_failed: dict[tuple[str, str], tuple[float, str]] = {}   # (image, image id) -> when a look inside it last failed, and why
        self.pcie = pciemon.AerTracker(Path(sys_root or "/sys"), warn_per_hour=config.pcie_warn_per_hour, path=config.pcie_file, no_read=config.gpu_no_read)
        self.heat = heat.HeatWatch(config.gpu_heat)
        self.alarms = heat.AlertMemory(config.alert_memory_hours * 3600, config.gpu_heat.window_s, self._audit_alarm)
        self.fans = fansmon.FansReader(config.fans_state_file, config.fans_state_max_age_s)
        self.gpu_health = gpuhealth.GpuHealth(self._sys, config.gpu_health, sleep=sleep or time.sleep, base_dir=config.base_dir, no_read=config.gpu_no_read)       # reads the cards once now, at start-up
        self._last_counters: dict[str, dict] = {}
        self.prefs = netcheck.Prefs(config.prefs_file, {"network_lan": config.network_check_lan, "network_internet": config.network_check_internet})
        self.network = netcheck.NetworkMonitor(config.network_check_interval_seconds, self.prefs, self._check_lan,
                                               lambda: netcheck.check_internet(self.config.internet_check_host))
        self._latest_speed: dict[str, dict] = {}
        self._speed_baseline = fallback.SpeedBaseline()
        self._gpu_use: dict[str, dict | None] = SharedDict()                       # container name -> what its start-up log said about the GPU
        self._local = threading.local()              # work to do right after the audit line of the current call is written
        self._inventory_roots = {k: v for k, v in (("proc", proc_root), ("sys", sys_root), ("dev", dev_root)) if v is not None}

    # ── discovery ────────────────────────────────────────────────────────────────────────────────
    def actions(self) -> dict[str, Callable]:
        found = {}
        for name, fn in inspect.getmembers(self, inspect.ismethod):
            if hasattr(fn, "_action_level"):
                found[name] = fn
        return found

    @staticmethod
    def level_of(fn: Callable) -> Level:
        return fn._action_level

    # ── the single entrance ──────────────────────────────────────────────────────────────────────
    def dispatch(self, name: str, args: dict | None, source: str, client: str | None = None, quiet: bool = False) -> Any:
        """`quiet` (used for a trusted browser's page, which refreshes every few seconds) leaves successful READ calls out of the audit log;
        failures and every other level are always recorded."""
        args = dict(args or {})
        self._local.source = source                 # an action checks who called it (shell_on: the page only)
        fn = self.actions().get(name)
        try:
            if fn is None:
                raise UnknownAction(f"unknown action '{name}'")
            level = self.level_of(fn)
            if not is_allowed(level, self.config.mode, self.config.recipes_enabled, self.config.shell_state() == "on"):
                shell = self.config.shell_state()
                why = ("this machine's clock is wrong (it is before the day shell access was turned on), so its end time cannot be checked: shell_run works again once the clock is set" if level is Level.SHELL and shell == "expired" and self.config.clock_is_behind()
                       else "shell access ended at " + self.config.shell_until.isoformat() + ": the owner sets a new end with `ainode shell --enable`" if level is Level.SHELL and self.config.mode.value == "operational" and shell == "expired"
                       else "shell access is off on this node: the owner turns it on with `ainode shell --enable` on the machine (it shows the risks and asks him to type ACCETTO)" if level is Level.SHELL and self.config.mode.value == "operational"
                       else "recipes are off on this node (recipes_enabled in its config)" if level is Level.RECIPE and self.config.mode.value == "operational"
                       else f"the node is in '{self.config.mode.value}' mode")
                raise PermissionDenied(f"'{name}' needs level {int(level)} ({level.name.lower()}); {why}")
            self._local.after = []
            result = self._call(name, fn, args)
        except ActionError as e:
            self._local.after = []
            self.audit.record(source=source, action=name, args=args, ok=False, error=str(e), client=client)
            raise
        if not (quiet and level is Level.READ):
            self.audit.record(source=source, action=name, args=args, ok=True, client=client)
        after, self._local.after = self._local.after, []
        for callback in after:                       # a job starts only now, so its audit lines always come after the call's own line
            callback()
        return result

    @staticmethod
    def _call(name: str, fn: Callable, args: dict) -> Any:
        """Checks the arguments, then runs the action. Whatever goes wrong comes out as an ActionError, so every door answers with a reason and the audit log has a line; a fault of the
        node itself is said to be one (never "bad arguments") and its stack goes to the node's log."""
        @functools.wraps(fn)
        def checked(*a, **k):
            return a, k
        try:
            positional, named = validate_call(checked)(**args)
        except (ValidationError, TypeError) as e:
            raise BadArguments(f"bad arguments for '{name}': {e}") from None
        try:
            return fn(*positional, **named)
        except ActionError:
            raise
        except BadRequest as e:
            raise BadArguments(str(e)) from None
        except Busy as e:
            raise BusyError(str(e)) from None
        except LaunchError as e:
            raise ActionFailed(str(e)) from None
        except Exception as e:
            log.exception("'%s' failed", name)
            raise ActionFailed(f"'{name}' failed inside the node ({type(e).__name__}: {e}); the details are in the node's log") from None

    def _after_audit(self, callback) -> None:
        pending = getattr(self._local, "after", None)
        if pending is None:
            callback()                               # called outside dispatch (direct use in code or tests)
        else:
            pending.append(callback)

    # ── level 0: read ────────────────────────────────────────────────────────────────────────────
    @action(Level.READ)
    def node_info(self) -> dict:
        """Who this node is: name, version, the code it really runs (`build`: commit, dirty, behind), mode and where it listens."""
        c = self.config
        return {"name": c.name, "version": __version__, "build": buildinfo.cached(self.executor), "mode": c.mode.value, "ui_control": c.ui_control, "suspend_enabled": c.suspend_enabled, "model_share": c.model_share, "shell": shellaccess.describe(c), "bind": str(c.bind), "port": c.port,
                "network": c.network, "tls": c.tls, "auth": "token" if c.token_sha256 else "none",
                "cpu_level": self._win.features_level() if self._win else inventory.cpu_info(Path(self._inventory_roots.get("proc", "/proc")))["level"],
                # what the machine has, not what is enabled: the person decides (`ainode gpus` prints a block to paste). usable is false only for cards known not to work
                "gpus_detected": [{"card": g["card"], "name": g["name"], "vendor": g["vendor"], "vendor_id": g["vendor_id"], "device_id": g["device_id"],
                                   "driver": g["driver_version"], "memory_mb": g["total_mb"]} for g in self._win.gpus()] if self._win else
                                 [{k: g[k] for k in ("render_node", "pci_address", "vendor", "vendor_id", "device_id", "driver", "suggested_backend", "usable", "reason")}
                                  for g in gpudetect.detect(Path(self._inventory_roots.get("sys", "/sys")), Path(self._inventory_roots.get("dev", "/dev")))]}

    @action(Level.READ)
    def node_inventory(self) -> dict:
        """Hardware and network of the machine: the CPU (model, cores, `features` such as avx2 / avx512 / amx as booleans from /proc/cpuinfo, and `level`: baseline < avx < avx2 < avx512 < amx),
        `accelerators` (NPUs the kernel shows: reported only, `usable_by_node` is always false), memory, interfaces with MAC and IPv6 state."""
        if self._win:
            return self._win.inventory()
        return inventory.collect(**self._inventory_roots)

    @action(Level.READ)
    def node_identity(self) -> dict:
        """Who this node is on the network: its name and every interface with MAC, IPv4 address(es), the broadcast address of each network and
        `wol` (best effort, from sysfs: `supported` / `enabled` tell what the kernel reports, not that the machine will wake)."""
        if self._win:
            return {"name": self.config.name, "hostname": socket.gethostname(), **self._win.identity()}
        sysroot = {"sys": self._inventory_roots["sys"]} if "sys" in self._inventory_roots else {}
        return {"name": self.config.name, "hostname": socket.gethostname(), **identity.collect(self.executor, **sysroot)}

    @action(Level.READ)
    def node_peers(self) -> list[dict]:
        """The neighbours this node may wake with Wake-on-LAN (configured by the owner): name, MAC and the broadcast address of their network."""
        return [{"name": p.name, "mac": p.mac, "broadcast": str(p.broadcast)} for p in self.config.peers]

    @action(Level.READ)
    def node_status(self) -> dict:
        """What is running now: model containers (GPU or cpu, port, state), video memory per GPU, temperatures and fans (with alarms), and `cpu`: temperature,
        load, frequency, memory and swap, throttling, battery. `warnings` lists what needs attention (the CPU was throttled, ...) and `warnings_level` how much: ok, warn or crit (something cannot wait).
        `recent_alerts`: the alarms of the last hours (a card too hot, a fan that stood still), also when they are over: `first` and `last` (seconds), `times`, the worst `text`, `now`."""
        docker = self.executor.run(["docker", "version", "--format", "{{.Server.Version}}"], timeout=5.0 if self._win else 30.0)       # Docker Desktop without a daemon can hang
        containers = [{"name": c.name, "preset": c.preset, "state": c.state, "gpus": list(c.gpus), "port": c.port}
                      for c in self.launcher.containers()] if docker.ok else []
        gpus, vram, _ = self._gpu_readings()
        volumes = self._volumes() or []
        chips = None if self._win else gpubackends.sensors_command(self.config, self._sys)
        sensors = self.executor.run(chips) if chips else None            # lm-sensors does not exist on Windows (thermal zones are in `cpu`)
        cpu = self._win.cpu_status() if self._win else self.cpu_monitor.read()
        warnings = [*cpu["warnings"], *self.network.warnings(), *self._model_warnings(), *self.pcie.warnings(), *self.gpu_health.warnings(), *self.fans.warnings(), *self.alarms.warnings(lambda key: key.startswith("gpu")), *self.audit.warnings(),
                    *diskmon.warnings_for(volumes, self.config.disk_warn_pct, self.config.disk_crit_pct)]
        seen = hardware.parse_sensors(sensors.stdout, self.config.sensors_ignore, self.config.fan_stop_ok_below_c) if sensors is not None and sensors.ok else None
        return {"docker_available": docker.ok, "containers": containers,
                "vram": vram,                                           # rocm-smi's own numbering (as before); `gpus` below covers every backend
                "gpus": gpus,
                "gpus_not_configured": self._gpus_not_configured(),       # cards the machine has that config.yaml does not use yet: shown, never enabled
                "cpu": cpu,
                "warnings": warnings,
                "recent_alerts": self.alarms.recent(),
                "warnings_level": alerts.level_of(warnings, seen["alarms"] if seen else ()),
                "sensors": seen,
                **({} if docker.ok else {"error": docker.stderr.strip() or f"docker exit code {docker.returncode}"})}

    def _gpus_not_configured(self) -> list[dict]:
        """Linux: the cards sysfs finds that `gpus` in config.yaml does not use. The page lists them so a new card shows up at once, but nothing is enabled:
        the owner adds the block to config.yaml (`ainode gpus` prints it). Limit: an NVIDIA card set by `index` has no device files, so it is listed here too."""
        if self._win:
            return []
        used = gpudetect.configured_nodes(self.config.gpus)
        found = gpudetect.detect(Path(self._inventory_roots.get("sys", "/sys")), Path(self._inventory_roots.get("dev", "/dev")))
        return [{k: g[k] for k in ("render_node", "pci_address", "vendor", "device_id", "suggested_backend", "usable", "reason")} for g in found if g["render_node"] not in used]

    def _gpu_readings(self):
        """-> (one entry per configured GPU, rocm-smi's own view of video memory, the result of the one rocm-smi call or None)."""
        if self._win:                                                  # every video controller Windows lists (nothing needs to be configured to see them)
            return [{"card": g["card"], "backend": "windows", "available": True, "name": g["name"], "vendor": g["vendor"], "driver_version": g["driver_version"],
                     "total_mb": g["total_mb"], "used_mb": g["used_mb"], "temperature_c": None, "utilization_pct": None, "power_w": None, "temperatures_c": None}
                    for g in self._win.gpus()], None, None
        sys_root = self._inventory_roots.get("sys", "/sys")
        rows, vram = {}, None
        if not self.config.gpus:                                       # nothing configured: still show what rocm-smi sees, like before
            if self.config.unread(sys_root):                           # rocm-smi would read the card that must not be read
                return [], None, None
            r = self.executor.run(gpubackends.ROCM_QUERY)
            return [], (hardware.parse_vram(r.stdout + "\n" + r.stderr) if r.ok else None), r
        result = None
        for backend, cards in gpubackends.backends_in_use(self.config, self.executor, sys_root):
            for card, reading in backend.read(cards).items():
                rows[card] = {"card": card, "backend": backend.name, **reading}
            if backend.name == "rocm":
                vram, result = backend.last_vram, backend.last_result
        for card in gpubackends.unread_cards(self.config, sys_root):
            rows[card] = {"card": card, "backend": self.config.spec_for(card).backend, **gpubackends.NOT_READ}
        for card in self.config.absent_cards():
            rows[card] = {"card": card, "backend": self.config.spec_for(card).backend, **gpubackends.NOT_INSTALLED}
        return [rows[c] for c in sorted(rows, key=int)], vram, result

    @action(Level.READ)
    def node_system(self) -> dict:
        """Uptime, memory and disk space (text, as printed by uptime, free and df)."""
        if self._win:
            return self._win.system_text()
        return {"uptime": self._text(["uptime"]), "memory": self._text(["free", "-h"]), "disk": self._text(["df", "-h", "/", "/home"])}

    def _volumes(self) -> list[dict] | None:
        """Every real filesystem with its space and level; None when the machine will not say."""
        warn, crit = self.config.disk_warn_pct, self.config.disk_crit_pct
        if self._win:
            data = self._win.system_section()
            return diskmon.windows_volumes(data, warn, crit) if data is not None else None
        r = self.executor.run(diskmon.DF_ARGV)
        return diskmon.parse_df(r.stdout, warn, crit) if r.ok else None

    @action(Level.READ)
    def node_boot(self) -> dict:
        """How this machine boots (read only): `failed_units`, `boot` (firmware / loader / kernel / initrd / userspace seconds and the total, null while the boot is not finished),
        `slowest_units` (services and mounts, slowest first: a long `systemd-networkd-wait-online` means a network card that is configured but not plugged in), `containers` (the model
        containers and their Docker restart policy: anything but `no` starts again after a boot), per GPU `gpu_bars` (`largest_prefetchable_gb`, `large_bar`: true from 4 GB, so Resizable BAR is on; `above_4g`: a window at 4 GiB or above; `card`: the config key of the card)
        and `iommu` (`groups`, `enabled`, the kernel flags that matter), and `warnings`. A part whose tool is missing is null. Linux only."""
        if self._win:
            return {"available": False, "reason": "boot health reads systemd and lspci, which Windows does not have"}
        run = lambda argv: (r.stdout if (r := self.executor.run(argv, timeout=15.0)).ok else None)     # noqa: E731
        failed = run(["systemctl", "--failed", "--no-legend", "--plain", "--no-pager"])
        analyze = run(["systemd-analyze", "--no-pager"])
        blame = run(["systemd-analyze", "blame", "--no-pager"])
        names = [c.name for c in self.launcher.containers()]
        inspected = run(["docker", "inspect", "--format", "{{.Name}}|{{.HostConfig.RestartPolicy.Name}}|{{.State.Status}}", *names]) if names else ""
        bars = {}
        for g in gpudetect.detect(Path(self._inventory_roots.get("sys", "/sys")), Path(self._inventory_roots.get("dev", "/dev"))):
            if g.get("pci_address") and re.fullmatch(r"[0-9a-fA-F:.]+", g["pci_address"]):
                text = None if g["pci_address"] in self.config.unread(self._sys) else run(["lspci", "-vv", "-s", g["pci_address"]])       # -vv reads the registers of the card
                bars[g["render_node"]] = {"card": next((k for k, files in self.config.gpus.items() if g["render_node"] in files), None), "pci_address": g["pci_address"], **(boot_mod.parse_bars(text) if text else {"largest_prefetchable_gb": None, "large_bar": None, "above_4g": None})}
        report = {"failed_units": None if failed is None else boot_mod.parse_failed(failed),
                  "boot": None if analyze is None else boot_mod.parse_analyze(analyze),
                  "slowest_units": None if blame is None else boot_mod.parse_blame(blame),
                  "containers": None if inspected is None else boot_mod.parse_restart(inspected),
                  "gpu_bars": bars,
                  "iommu": boot_mod.iommu_state(Path(self._inventory_roots.get("proc", "/proc")), Path(self._inventory_roots.get("sys", "/sys")))}
        return {**report, "warnings": boot_mod.warnings(report)}

    @action(Level.READ)
    def node_storage(self) -> dict:
        """The physical side of the storage (read only, Linux): `disks` (model, serial, size, `kind` nvme/ssd/hdd, bus, partitions, and `smart` passed/failed/null), `volume_groups` (LVM, with the
        disks they sit on and their volumes; read from lsblk, so no root is needed), `swap` (each file or partition with how much is used), `unmounted_filesystems`, `docker` (its folder and the
        disk that holds it) and `warnings`. `smart` is null where `smartctl` is not installed or the node's user may not run it: `smart_note` says which. Deletes, formats and mounts nothing."""
        if self._win:
            return {"available": False, "reason": "this reads lsblk and /proc/swaps, which Windows does not have; node_disks still works"}
        lsblk = self.executor.run(storage_mod.LSBLK_ARGV, timeout=15.0)
        built = storage_mod.build(storage_mod.parse_lsblk(lsblk.stdout)) if lsblk.ok else None
        disks_of_mount, kinds = (built.pop("_disk_of_mount"), built.pop("_kind")) if built else ({}, {})
        report: dict = built or {"disks": None, "volume_groups": None, "unmounted_filesystems": None}
        smart_note = None
        for d in report["disks"] or []:
            d["smart"] = None
            dev = f"/dev/{d['name']}"
            if storage_mod.SMART_DEVICE.fullmatch(dev):
                r = self.executor.run(["smartctl", "-H", dev], timeout=20.0)
                d["smart"] = storage_mod.parse_smart(r.stdout) if r.stdout else None
                if d["smart"] is None and r.returncode != 127:
                    # needs root: try the one command the owner may have allowed (sudoers line `smartctl -H /dev/<disk>`, see install.sh --with-smart-rule); without the line sudo -n just fails
                    s = self.executor.run(["sudo", "-n", storage_mod.smartctl_path(), "-H", dev], timeout=20.0)
                    d["smart"] = storage_mod.parse_smart(s.stdout) if s.stdout else None
                if d["smart"] is None and smart_note is None:
                    smart_note = ("smartctl is not installed (package smartmontools)" if r.returncode == 127 else
                                  "smartctl needs root and no sudoers line allows `smartctl -H` for this node's user: see `install.sh --with-smart-rule`")
        try:
            swaps = storage_mod.parse_swaps((Path(self._inventory_roots.get("proc", "/proc")) / "swaps").read_text(encoding="utf-8", errors="replace"))
        except OSError:
            swaps = None
        info = self.executor.run(["docker", "info", "--format", "{{.DockerRootDir}}"], timeout=15.0)
        root = info.stdout.strip() if info.ok and info.stdout.strip().startswith("/") else None
        disk = storage_mod.disk_under(root, disks_of_mount) if root else None
        docker = {"root": root, "disk": disk, "disk_kind": kinds.get(disk) if disk else None} if root else None
        out = {**report, "swap": swaps, "docker": docker, **({"smart_note": smart_note} if smart_note else {})}
        return {**out, "warnings": storage_mod.warnings({**out, "disks": out["disks"]})}

    @action(Level.READ)
    def node_pcie(self) -> dict:
        """PCIe error counters (AER) of every device that reports them: totals since boot, errors in the last hour and the last 24 hours, and a level (ok, warn from
        `pcie_warn_per_hour` correctable errors in an hour, crit for any non-fatal or fatal error), worst first. Sampled once an hour and kept in `pcie_file`. Reads only."""
        return self.pcie.report()

    def _own_fan(self, card: str) -> dict:
        """Duty and mode of the card's own fan, from the driver; only for the cards of gpu_heat.own_fan (a passive card shows a fan that is not there)."""
        if card not in self.config.gpu_heat.own_fan or card not in self.config.gpus:
            return {}
        sys = Path(self._inventory_roots.get("sys", "/sys"))
        address = gpuid.address_of(sys, self.config.gpus[card])
        for h in sorted((sys / "bus/pci/devices" / address / "hwmon").glob("hwmon*")) if address and address not in self.config.unread(sys) else []:
            try:
                return {"fan_pct": round(int((h / "pwm1").read_text()) * 100 / 255, 1), "fan_auto": (h / "pwm1_enable").read_text().strip() == "2"}
            except (OSError, ValueError):
                continue
        return {}

    def _watch_alarms(self, cards: dict[str, dict], fans: dict) -> None:
        """Part of every reading of the history: is a card too hot, has the fan daemon raised a critical alarm? Seen here, a peak of a few seconds is not missed."""
        found = self.heat.judge(time.time(), cards)
        if fans.get("available") and not fans.get("stale"):
            found.update({f"fan:{a.get('fan')}": heat.Alarm("crit", f"fan daemon: {a['message']}") for a in fans.get("alerts") or [] if a.get("level") == "crit"})
        self.alarms.see(found)

    def _audit_alarm(self, event: dict, over: bool) -> None:
        self.audit.record(source="node", action=heat.AUDIT_ACTION, args={k: v for k, v in event.items() if k != "open"}, ok=over, error=None if over else event["text"])

    def restore_alarms(self) -> None:
        """At node start: the alarms of the last hours come back from the audit log."""
        if self.config.alert_memory_hours:
            since = time.strftime("%Y-%m-%d", time.localtime(time.time() - self.config.alert_memory_hours * 3600))
            self.alarms.restore(r["args"] for r in self.audit.history(since=since, action=heat.AUDIT_ACTION, limit=500)["rows"])

    def start_gpu_health(self) -> None:
        """At node start: the load test of gpu_health, once, `start_delay_seconds` later (docker and the network need time after a boot). Nothing happens without `gpu_health.load_test`."""
        lt = self.config.gpu_health.load_test
        if lt is None or not lt.at_start or not self.config.gpu_health.enabled or self._win:
            return
        timer = threading.Timer(lt.start_delay_seconds, self._gpu_load_test_safe)
        timer.daemon = True
        timer.start()

    def _gpu_load_test_safe(self) -> None:
        try:
            self.run_gpu_load_test()
        except Exception as e:                               # a check must never take the node down
            self.audit.record(source="node", action="gpu_load_test", args={}, ok=False, error=f"{type(e).__name__}: {e}")

    def run_gpu_load_test(self) -> dict[str, dict]:
        """The load test, one card at a time, on the cards no model is using (no model can be loaded on the card being measured): starts the job of `gpu_health.load_test` the way a model is started, reads the clocks meanwhile and
        removes the container. Returns the result of each card by PCI address; the audit log gets one line per card."""
        lt = self.config.gpu_health.load_test
        if lt is None or self._win:
            return {}
        addresses = {card: gpuid.address_of(self._sys, self.config.gpus[card]) for card in sorted(set(self.config.gpus) - self.config.absent_cards() - gpubackends.unread_cards(self.config, self._sys), key=int) if self.config.spec_for(card).backend != "cpu"}
        results: dict[str, dict] = {}
        untested: dict[str, str] = {}                         # config key -> why: a card nobody could test must not pass for a healthy one
        skipped: dict[str, str] = {}                          # PCI address -> why it was left alone this time
        if self._bench_lock.acquire(blocking=False):
            try:
                for card, address in addresses.items():
                    try:
                        with self.launcher.reserve(f"the GPU load test is running on card {card}: try again in a moment"):      # nobody loads a model on a card while it is measured
                            taken = card in {c for ci in self.launcher.containers(running_only=True) for c in ci.gpus}             # asked again for each card: a model may have come since
                            if taken and address:
                                skipped[address] = "a model was using this card"
                            elif not taken and address is None:
                                untested[card] = (f"config.yaml gpus '{card}' ({', '.join(self.config.gpus[card])}) matches no GPU of this machine, so the load test did not run on it: "
                                                  f"if it was taken out, press Update hardware (or run `ainode hardware --config config.yaml --write`) and restart the node")
                            elif address:
                                results[address] = self._load_test_card(card, address, lt)
                    except Busy as e:
                        if address:
                            skipped[address] = str(e)
            finally:
                self._bench_lock.release()
        else:
            skipped = {a: "a speed test was running" for a in addresses.values() if a}
        self.gpu_health.settle_load_tests(list(results))             # the cards of one model are compared with each other, then the saved best speeds are raised
        self.gpu_health.end_pass(untested, skipped)
        for card, why in untested.items():
            self.audit.record(source="node", action="gpu_load_test", args={"card": card, "address": None}, ok=False, error=why)
        for address, why in skipped.items():
            self.audit.record(source="node", action="gpu_load_test", args={"address": address, "skipped": why}, ok=True)
        for card, address in addresses.items():
            r = results.get(address)
            if r is None:
                continue
            slow = min((r.get("vs_siblings_pct") or {"x": 100}).values()) < lt.sibling_speed_warn_pct
            bad = not r["ok"] or bool(r["stuck"]) or slow or r["unknown"] == "not_loaded"
            self.audit.record(source="node", action="gpu_load_test", args={"card": card, "address": address}, ok=not bad,
                              error=None if not bad else (r["error"] or ("clocks stuck low under load" if r["stuck"] else f"slower than the same model in the same pass: {r.get('vs_siblings_pct')}" if slow else "the card was not loaded")))
        return results

    def _load_test_card(self, card: str, address: str, lt) -> dict:
        name = f"gpucheck-{card}"
        workdir = [f"--workdir={posixpath.dirname(lt.command[0])}"] if lt.command[0].startswith("/") else []
        argv = ["docker", "run", "--rm", f"--name={name}", "--network=none", *workdir, *self.launcher.gpu_args(self.config.spec_for(card).backend, (card,)),
                *[a for v in lt.volumes for a in ("--volume", v)], "--entrypoint", lt.command[0], lt.image, *lt.command[1:]]

        def execute():
            r = self.executor.run(argv, timeout=float(lt.timeout_seconds))
            return r.ok, (r.stdout if r.ok else (r.stderr.strip() or f"exit code {r.returncode}"))
        self.executor.run(["docker", "rm", "-f", name], timeout=30.0)
        try:
            return self.gpu_health.run_load_test(address, execute, settle=False)
        finally:
            self.executor.run(["docker", "rm", "-f", name], timeout=30.0)

    @action(Level.READ)
    def node_gpu_health(self, probe: bool = True) -> dict:
        """Is every GPU running at its speed? Per card (named by PCI address, with its sysfs `card`): core / memory / fabric clock now and at its top state, busy %, power cap against the
        card's default, performance level and profile, PCIe link now against its maximum, and PCIe errors since the node started. A card that is busy while its clocks stay low (stuck at
        half speed, the usual sign of a card that needs a full power-off) is `crit`; a power cap, performance level or link that differs from what `gpu_health.expected` declares is `warn`.
        `findings` lists what is wrong, `level` is the worst (ok, warn, crit). With `probe` (the default) it reads the cards several times first, which takes a few seconds; `probe: false` judges
        from the readings the node already has (what the web page asks for). Reads only: it sets nothing and starts no load."""
        return self.gpu_health.report(probe=probe)

    @action(Level.READ)
    def node_fans(self) -> dict:
        """The fan daemon's last state: every fan with its duty (%) and speed (rpm), the temperatures it follows, its alerts (a fan told to run that does not
        turn or turns far slower than expected, a sensor it cannot read, a critical temperature) and whether it is alive (`stale` when it stopped updating, after `fans_state_max_age_s`).
        `available: false` with a note when no daemon runs on this node (the default). Reads only: the node never sets a fan."""
        return self.fans.report()

    @action(Level.READ)
    def node_disks(self) -> dict:
        """Disk space: every volume with used percentage and a level (ok, warn from `disk_warn_pct`, crit from `disk_crit_pct`), the size of the
        folders that hold the models, and the biggest Docker images. Reads only; deletes nothing."""
        volumes = self._volumes()
        folders: dict[str, dict] = {}
        for preset in self.presets.values():
            for folder in getattr(preset, "folders", []):
                if folder not in folders and Path(folder).is_dir():
                    size, complete = self._sizes.size(Path(folder))
                    folders[folder] = {"path": folder, "bytes": size, "complete": complete}
        images = []
        docker = self.executor.run(["docker", "images", "--format", "{{json .}}"], timeout=5.0 if self._win else 30.0)
        if docker.ok:
            for line in docker.stdout.splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                size = diskmon.parse_size(row.get("Size"))
                if size is not None:
                    images.append({"image": f"{row.get('Repository')}:{row.get('Tag')}", "bytes": size})
        return {"volumes": volumes, "thresholds": {"warn_pct": self.config.disk_warn_pct, "crit_pct": self.config.disk_crit_pct},
                "model_folders": sorted(folders.values(), key=lambda f: -f["bytes"]),
                "docker_images": sorted(images, key=lambda i: -i["bytes"])[:8],
                **({} if volumes is not None else {"error": "the machine did not give its disk space"})}

    # ── inference numbers, history, logs ────────────────────────────────────────────────────────
    def _probe_host(self) -> str:
        return self.launcher._probe_host()

    def _read_models(self, remember: bool = False) -> list[dict]:
        """One entry per running model container: its health, slots and (when started with --metrics) its counters and the speed since the last reading."""
        out = []
        for c in self.launcher.containers(running_only=True):
            if c.port is None:
                continue
            host = self.launcher.host_of(c.preset)
            entry: dict[str, Any] = {"preset": c.preset, "port": c.port, "state": c.state, "gpus": list(c.gpus)}
            health = self._http_get(host, c.port, "/health")
            entry["healthy"] = bool(health and health[0] == 200)
            slots = self._http_get(host, c.port, "/slots")
            entry["slots"] = inference.parse_slots(slots[1]) if slots and slots[0] == 200 else None
            metrics = self._http_get(host, c.port, "/metrics")
            if metrics and metrics[0] == 200 and (numbers := inference.parse_metrics(metrics[1])):
                entry["metrics"] = numbers
                entry["speed"] = inference.rates(self._last_counters.get(c.preset), numbers) if remember else None
                if remember:
                    self._last_counters[c.preset] = numbers
            else:
                entry["metrics"], entry["speed"] = None, None
                entry["note"] = ("this model server does not give /metrics: start it with --metrics (set `model_metrics: true` in the node's config, "
                                 "or add --metrics to the preset's args) and load it again" if metrics and metrics[0] in (404, 501) else
                                 "the model server did not answer /metrics")
            out.append(entry)
        return out

    def _gateway(self) -> str | None:
        if self._win:
            r = self.executor.run([*winsys.POWERSHELL, "(Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue | Sort-Object RouteMetric | Select-Object -First 1).NextHop"], timeout=10.0)
            return r.stdout.strip() if r.ok and netcheck.valid_host(r.stdout.strip()) else None
        try:
            return netcheck.gateway_from_route((Path(self._inventory_roots.get("proc", "/proc")) / "net" / "route").read_text())
        except (OSError, ValueError):
            return None

    def _check_lan(self) -> tuple[bool, str, str]:
        host = self.config.lan_check_host or self._gateway()
        if not host:
            return False, "", "no default gateway: the machine is not on a network"
        argv = ["ping", "-n", "1", "-w", "2000", host] if self._win else ["ping", "-c", "1", "-W", "2", host]
        r = self.executor.run(argv, timeout=10.0)
        return r.ok, host, "" if r.ok else f"{host} does not answer a ping" + ("" if r.returncode != 127 else " (the ping command is missing on this machine)")

    def _model_warnings(self) -> list[str]:
        """Models started for a GPU that run on the CPU: by their own start-up log (read once per container) and by a speed far below the usual one."""
        out = []
        try:
            running = {c.name: c for c in self.launcher.containers(running_only=True)}
        except Exception:
            return out
        for name in [n for n in self._gpu_use if n not in running]:              # a container that is gone: forget it and its usual speed
            self._gpu_use.pop(name, None)
            self._speed_baseline.forget(name.removeprefix(self.config.container_prefix))
        for name, c in running.items():
            on_gpu = bool(c.gpus) and c.gpus != ("cpu",)
            if on_gpu and self._gpu_use.get(name) is None:
                r = self.executor.run(["docker", "logs", "--tail", "400", name])
                self._gpu_use[name] = fallback.gpu_use_from_log(r.stdout + r.stderr) if r.ok else None
            if on_gpu and (w := fallback.on_cpu_warning(c.preset, self._gpu_use.get(name))):
                out.append(w)
            elif (slow := self._speed_baseline.slow(c.preset)):
                out.append(f"model {c.preset} generates {slow[0]} tokens/s, far below its usual {slow[1]}: it may have fallen back to the CPU (or the context is very long)")
        return out

    @action(Level.READ)
    def node_network(self) -> dict:
        """The slow network check: `lan` (the router, or lan_check_host, pinged) and `internet` (DNS plus a connection on port 443), each with `enabled`, the time
        of the last check, whether it was good, why not, and the last good and last bad times. One reading every `interval_seconds` (15 minutes by default);
        a switched-off check does not measure. `node_status` warns only after two failures in a row."""
        return self.network.status()

    @action(Level.READ)
    def node_inference(self) -> dict:
        """What each running model server says about its work: health, busy and total slots, and, when it was started with --metrics, tokens per second
        (average and since the last sample), requests waiting and KV cache use. Read only; it asks the model servers' own /health, /slots and /metrics."""
        models = self._read_models()
        for m in models:                                               # the speed is the one the sampler measured last (a single reading has no "since")
            m["speed"] = self._latest_speed.get(m["preset"]) if m.get("metrics") else None
        return {"models": models, "metrics_on_new_loads": self.config.model_metrics}

    @action(Level.READ)
    def node_history(self, minutes: int = 60) -> dict:
        """The last `minutes` (1 to `history_hours` x 60, default 60 minutes) of readings taken every few seconds: GPU load, temperature and video memory, CPU load and
        temperature, memory, disk use, and tokens per second of each model. They are kept in history.jsonl too, so a restart of the node does not empty them (hours back
        to `history_hours`, default 24); empty when the node was started with history_interval_seconds: 0."""
        minutes = max(1, min(int(minutes), self.config.history_hours * 60))
        return {"enabled": self.config.history_interval_seconds > 0, **self.history.series(minutes)}

    def _card_serials(self) -> dict[str, str | None]:
        """Which card is behind each GPU number now: its own serial, or its PCI address when the driver gives none."""
        sys = Path(self._inventory_roots.get("sys", "/sys"))
        found = {k: gpuid.address_of(sys, files) for k, files in self.config.gpus.items()}
        return {k: (gpuid.unique_id(sys, a) or a) if a else None for k, a in found.items()}

    @staticmethod
    def _check_dates(**dates: str) -> None:
        for name, value in dates.items():
            if value and not re.fullmatch(r"\d{4}(-\d\d(-\d\d(T\d\d(:\d\d)?)?)?)?", value):
                raise BadArguments(f"{name} must be a date such as 2026-12 or 2026-12-05")

    @action(Level.READ)
    def node_trend(self, since: str = "", until: str = "", series: str = "", by: str = "day", limit: int = 100) -> dict:
        """How this machine changed over weeks, months and years: the lowest, average and highest value of each reading per period (temperatures, load, power, video memory, fan duty and
        RPM, disks, tokens per second). `by` is hour, day, month or year; `since` and `until` are dates, both included ("2026-12" or "2026-12-05"); `series` keeps the names that
        contain it ("gpu2", "temp", "fan:"). `periods` are the newest `limit` (at most 1000), `hours` how many hours of each the node was on, `cards` which card (its serial) was behind each
        GPU number and since when: compare a card with itself, not a number with itself. One line per hour is kept for good; for the last hours in detail use `node_history`."""
        if by not in trend_mod.PERIODS:
            raise BadArguments(f"by must be one of: {', '.join(trend_mod.PERIODS)}")
        self._check_dates(since=since, until=until)
        if self.history.trend is None:
            return {"enabled": False}
        return {"enabled": self.config.history_interval_seconds > 0, **self.history.trend.read(since, until, series, by, max(1, min(int(limit), 1000)))}

    def sample(self) -> dict:
        """One flat reading for the history (called by the sampler thread, never by a client)."""
        values: dict[str, Any] = {}
        self.pcie.poll()                                       # takes a sample only when an hour has passed since the last one
        gpus, _, _ = self._gpu_readings()
        cards: dict[str, dict] = {}
        for g in gpus:
            if g.get("available") is False:
                continue
            k = f"gpu{g['card']}"
            own = self._own_fan(str(g["card"]))
            cards[str(g["card"])] = {"temp_c": g.get("temperature_c"), **own}
            values[f"{k}.fan"] = own.get("fan_pct")
            total, used = g.get("total_mb"), g.get("used_mb")
            values[f"{k}.load"], values[f"{k}.temp"], values[f"{k}.power"] = g.get("utilization_pct"), g.get("temperature_c"), g.get("power_w")
            values[f"{k}.vram_pct"] = round(100.0 * used / total, 1) if used is not None and total else None
        cpu = self._win.cpu_status() if self._win else self._sampling_cpu.read()
        load = cpu.get("load") or {}
        cores = cpu.get("logical_cores")
        values["cpu.load"] = load["percent"] if "percent" in load else (round(100.0 * load["1m"] / cores, 1) if "1m" in load and cores else None)   # Linux: 1-minute load per core
        temps = [p["temperature_c"] for p in cpu.get("packages", []) if p.get("temperature_c") is not None]
        values["cpu.temp"] = max(temps) if temps else None
        mem = cpu.get("memory") or {}
        values["mem.pct"] = round(100.0 * mem["used_mb"] / mem["total_mb"], 1) if mem.get("used_mb") is not None and mem.get("total_mb") else None
        fans = self.fans.report()
        self._watch_alarms(cards, fans)
        for f in fans.get("fans") or [] if fans.get("available") and not fans.get("stale") else []:
            values[f"fan:{f['name']}.duty"], values[f"fan:{f['name']}.rpm"] = f.get("duty_pct"), f.get("rpm")
        for v in self._volumes() or []:
            values[f"disk:{v['mount']}.pct"] = v["used_pct"]
        for m in self._read_models(remember=True):
            if m.get("speed"):
                self._latest_speed[m["preset"]] = m["speed"]
                self._speed_baseline.record(m["preset"], m["speed"].get("generated_tps"))
                for kind in ("generated_tps", "prompt_tps"):
                    values[f"model:{m['preset']}.{kind}"] = m["speed"].get(kind)
            if m.get("slots"):
                values[f"model:{m['preset']}.busy_slots"] = m["slots"]["busy"]
            if m.get("metrics") and m["metrics"].get("kv_cache_ratio") is not None:
                values[f"model:{m['preset']}.kv_pct"] = round(100 * m["metrics"]["kv_cache_ratio"], 1)
        return values

    LOG_SOURCES_LINUX = {"node": ["journalctl", "-u", "ainode.service"], "docker": ["journalctl", "-u", "docker.service"],
                         "kernel": ["journalctl", "-k"], "system": ["journalctl", "-p", "warning"]}
    LOG_SOURCES_WINDOWS = ("node", "system", "application")
    LOG_MAX_BYTES = 30_000

    @action(Level.READ)
    def node_logs(self, source: str = "node", lines: int = 100) -> dict:
        """The tail of one system log, newest last. `source`: node (this node's own service), docker, kernel, system (warnings and worse) on Linux;
        node, system, application (warnings and worse) on Windows. `lines` 1 to 300. Only these fixed sources can be read, never a path."""
        lines = max(1, min(int(lines), 300))
        if self._win:
            if source not in self.LOG_SOURCES_WINDOWS:
                raise BadRequest(f"source must be one of: {', '.join(self.LOG_SOURCES_WINDOWS)}")
            if source == "node":
                path = Path(self.config.base_dir) / "service.log"
                try:
                    text = "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
                except OSError as e:
                    return {"source": source, "lines": [], "error": f"cannot read {path}: {e.strerror or e}"}
            else:
                script = (f"Get-WinEvent -FilterHashtable @{{LogName='{source.capitalize()}'; Level=1,2,3}} -MaxEvents {lines} -ErrorAction SilentlyContinue | "
                          "Sort-Object TimeCreated | ForEach-Object { '{0} [{1}] {2}: {3}' -f $_.TimeCreated.ToString('s'), $_.LevelDisplayName, $_.ProviderName, "
                          "(($_.Message -replace '\\s+',' ') -replace '^(.{300}).*$','$1') }")
                r = self.executor.run([*winsys.POWERSHELL, script], timeout=30.0)
                if not r.ok:
                    return {"source": source, "lines": [], "error": r.stderr.strip() or f"exit code {r.returncode}"}
                text = r.stdout
        else:
            argv = self.LOG_SOURCES_LINUX.get(source)
            if argv is None:
                raise BadRequest(f"source must be one of: {', '.join(self.LOG_SOURCES_LINUX)}")
            r = self.executor.run([*argv, "-n", str(lines), "--no-pager", "-o", "short-iso"], timeout=30.0)
            if not r.ok:
                why = r.stderr.strip() or f"exit code {r.returncode}"
                hint = " (the node's user may need to be in the systemd-journal group)" if r.returncode and "permission" in why.lower() else ""
                return {"source": source, "lines": [], "error": why + hint}
            text = r.stdout
        rows = [ln for ln in text.splitlines() if ln.strip()][-lines:]
        while rows and sum(len(x) + 1 for x in rows) > self.LOG_MAX_BYTES:
            rows = rows[1:]
        return {"source": source, "lines": rows}

    @action(Level.READ)
    def node_gpu(self) -> dict:
        """Every configured GPU with its backend (rocm, nvidia, vulkan, intel), memory, temperature, load and power where the driver gives them
        (`available: false` and a reason where it does not: that never fails the call). `output` is rocm-smi's text, for AMD cards."""
        gpus, _, r = self._gpu_readings()                       # r: the one rocm-smi call that also fed `gpus`
        return {"available": bool(r is not None and r.ok) or any(g["available"] for g in gpus),
                "output": (r.stdout.strip() if r.ok else "rocm-smi is not available") if r is not None else "",
                "gpus": gpus}

    @action(Level.READ)
    def node_containers(self) -> list[dict]:
        """Every Docker container on the machine; `node: true` marks the ones this node manages (name starts with the container prefix)."""
        rows = self._json_lines(["docker", "ps", "-a", "--format", "{{json .}}"], ("Names", "Image", "Status", "Ports"))
        prefix = self.config.container_prefix
        return [{**row, "node": str(row.get("Names") or "").startswith(prefix)} for row in rows]

    @action(Level.READ)
    def node_images(self) -> list[dict]:
        """Docker images available on the machine."""
        return self._json_lines(["docker", "images", "--format", "{{json .}}"], ("Repository", "Tag", "Size", "CreatedSince"))

    @action(Level.READ)
    def node_ports(self) -> dict:
        """Listening TCP ports (ss -ltn)."""
        if self._win:
            return {"output": self._win.ports_text()}
        return {"output": self._text(["ss", "-ltn"])}

    @action(Level.READ)
    def node_processes(self) -> dict:
        """The 15 busiest processes."""
        if self._win:
            return {"output": self._win.processes_text()}
        text = self._text(["ps", "-eo", "pid,pcpu,pmem,etime,comm", "--sort=-pcpu"])
        return {"output": "\n".join(text.splitlines()[:16])}

    @action(Level.READ)
    def preset_log(self, preset: str, lines: int = 40) -> dict:
        """Last log lines of a preset's container."""
        try:
            return self.launcher.logs(preset, lines)
        except LaunchError as e:
            raise BadArguments(str(e)) from None

    @action(Level.READ)
    def job_result(self, job_id: str, wait: int = 40) -> dict:
        """State of a long operation (such as preset_load_start). Waits up to `wait` seconds (maximum 50); call again while it is running."""
        try:
            return self.jobs.result(job_id, wait)
        except UnknownJob as e:
            raise UnknownJobError(str(e)) from None

    @action(Level.READ)
    def preset_list(self) -> list[dict]:
        """The model presets this node can launch."""
        return [{"id": p.id, "description": p.description, "port": p.port, "context": p.context, "context_max": p.context_limit,
                 "gpus": sorted(p.gpus) or ["any"], **({"kind": "command"} if p.is_command else {})} for p in self.presets.values()]

    @action(Level.READ)
    def node_models(self) -> dict:
        """The model files in the folders the presets list (it searches nowhere else, and not inside sub-folders): for each `.gguf` its size and `used_by`, the presets and profiles that use it
        (a preset's model file or any `/models/<file>` in its args, such as --mmproj or --model-draft; `profile <id>` for a model chosen directly in a profile; a model split in shards is one entry, `files` lists them). `used_by: []` means none of them uses it: it may still
        be something you load by hand, so ask before removing it. `folders` gives, for each folder, how much the models take, how much of that is unused, how much is already set aside in
        `_to_delete` (`trash_bytes`) and the free space of its disk. `missing` lists presets whose model file is in none of their folders. Read-only: it changes nothing.
        To free space use the recipe `model_trash` (it moves an unused file into `_to_delete`; the owner deletes that by hand)."""
        return models_mod.scan(self.presets, self.profiles)

    @action(Level.READ)
    def model_search(self) -> dict:
        """Look for model files: every `.gguf` in the folders the presets list and in `model_folders` of config.yaml, down to `model_search_depth` levels of sub-folders
        (never into a link, a hidden folder or `_to_delete`). Each model says what its own header says: `architecture` (for example `gemma4` or `qwen3moe`: an engine must know it, or the load
        fails), `name`, `size_label`, `quant` (Q4_K_M ...; the quantisation the file name states wins over the header, which can be generic), `context_length` (the most the model was trained for), `layers`, `experts` (a mixture-of-experts model), plus its size, which presets use it
        (`used_by`) and `in_preset_folder`. `header_ok: false` with `header_why` means the file is not a GGUF or is damaged. A model split in shards is one entry. `truncated` is true when more
        files exist than the node lists. Read-only: it reads the first part of each file once (the answer is kept in `model_headers_file`) and changes nothing."""
        roots = [(f, "preset") for f in dict.fromkeys(f for p in self.presets.values() for f in p.folders)]
        roots += [(f, "config") for f in self.config.model_folders if f not in {r for r, _ in roots}]
        return modelsearch.search(roots, self.config.model_search_depth, self.headers, models_mod.uses(self.presets, self.profiles))

    def _adhoc_image_allowed(self, image: str) -> bool:
        """An image the owner listed (a preset, recipe_images, engine_paths or one the node registered), or any image when engine_scan_unlisted is on."""
        listed = {i for p in self.presets.values() for i in engines_mod.images_of(p)} | set(self.config.recipe_images) | set(self.launcher.engines.all()) | set(self.config.engine_paths)
        return image in listed or self.config.engine_scan_unlisted

    # ── choosing an engine and a model: look first, then load ────────────────────────────────────
    def _fit_args(self, gpus: str) -> list[str]:
        """Context 0 on cards: `-ngl auto` lets the engine's own fit work (with `-ngl 99` it gives up), `--fit-ctx` makes it give up context before it moves layers to the CPU, `--fit-target` keeps video memory free."""
        if gpus == "cpu":
            return ["--ctx-size", "0"]
        return ["--ctx-size", "0", "-ngl", "auto", "--fit-ctx", str(self.config.adhoc_fit_min_context), "--fit-target", str(self.config.adhoc_fit_margin_mb)]

    def _adhoc_prepare(self, file: str, image: str, gpus: str, context: int | None, cpu_moe: bool, cache: str | None, mtp: bool = False,
                       cache_ram: int | None = None, models: list[dict] | None = None, local: dict[str, str] | None = None) -> dict:
        """Everything model_load_preview shows and model_load_start checks: the model (one model_search found), the engine image, the cards, what the image can run on them,
        and the exact `docker run`. `errors` stop a load, `warnings` do not. Nothing runs and nothing is written, except that an image never looked into is looked into once.
        `models` (what model_search lists) and `local` (the images on the machine) are looked up here unless the caller, a profile with several steps, gives them."""
        if self._win:
            raise ActionFailed("loading models is not available on Windows yet")
        if not isinstance(file, str) or not isinstance(image, str) or not isinstance(gpus, str):
            raise BadArguments("file, image and gpus must be text")
        errors: list[str] = []
        warnings: list[str] = []
        ram = self.config.adhoc_cache_ram_mb if cache_ram is None else cache_ram
        if isinstance(ram, bool) or not isinstance(ram, int) or not 0 <= ram <= 1_048_576:
            raise BadArguments("cache_ram must be a whole number of MiB between 0 (off) and 1048576")
        row = next((m for m in (models if models is not None else self.model_search()["models"]) if m["path"] == file), None)
        if row is None:
            raise BadArguments("file must be the path of a model that model_search lists (it looks only in the preset folders and model_folders)")
        if row["kind"] == "mmproj":
            errors.append("this file is a multimodal projector, not a model: it is loaded together with a model (--mmproj in a preset)")
        if not row["header_ok"]:
            errors.append(f"the file is not a readable GGUF: {row['header_why']}")
        if not models_mod.MODEL_FILE.fullmatch(row["file"]):
            raise BadArguments("the file name must be plain letters, digits and . _ + ( ) - without spaces")
        local = local if local is not None else engines_mod.local_images(self.executor)
        if image not in local:
            raise ActionFailed(f"image '{image}' is not on this machine (docker pull or build it first); images here: {', '.join(sorted(local)) or 'none'}")
        if not self._adhoc_image_allowed(image):
            raise PermissionDenied(f"image '{image}' is not one the owner listed (used by a preset, recipe_images or engine_paths); set engine_scan_unlisted: true in config.yaml to allow any image")
        try:
            cards = self.launcher._cards(gpus)
            backend = self.config.backend_of(cards)
        except (BadRequest, ConfigError) as e:
            raise BadArguments(str(e)) from None
        engine, _ = self.launcher.engine_of(image)
        caps = self.caps.get(image, local[image])
        if caps is None or caps.get("scan") != engines_mod.SCAN_LEVEL:     # never looked into, or by an older scan that did not check MTP: once, now
            old, failed = caps, self._scan_failed.get((image, local[image]))
            if failed and time.monotonic() - failed[0] < self.config.engine_rescan_retry_seconds:
                caps, why = None, failed[1]                                # it failed a moment ago: do not run the image again for every preview
            else:
                caps, why = engines_mod.scan(self.executor, image, engine or ENGINE_BINARY)
                if caps:
                    self._scan_failed.pop((image, local[image]), None)
                else:
                    self._scan_failed[(image, local[image])] = (time.monotonic(), why)
            if caps:
                self.caps.set(image, local[image], engine or ENGINE_BINARY, caps)
            elif old is not None:
                caps = old                                                 # the new look failed: keep what the old one found
            else:
                warnings.append(f"could not look inside '{image}' to see what it can run ({why}): the GPU family was not checked")
        families = {k: v["family"] for k, v in gpuarch.cards(self.config.gpus, self._sys).items() if k in cards}
        if caps:
            wanted = {"nvidia": "cuda"}.get(backend, backend)
            if caps["backend"] != wanted:
                errors.append(f"the engine in '{image}' is built for {caps['backend']} and the cards {', '.join(cards)} are {wanted}")
            elif backend == "rocm" and caps["targets"]:
                for k in cards:
                    if families.get(k) is None:
                        warnings.append(f"could not tell which GPU family card {k} is: the engine's ({', '.join(caps['targets'])}) was not checked against it")
                    elif families[k] not in caps["targets"]:
                        errors.append(f"card {k} is {families[k]} but the engine in '{image}' was built for {', '.join(caps['targets'])}")
        arch = row["architecture"]
        learned = self.caps.architectures(image, local[image]) if arch else {}
        if arch and learned.get(arch) == "unsupported":
            errors.append(f"the engine in '{image}' did not know the architecture '{arch}' the last time it tried (a model of this kind needs another engine)")
        elif arch and learned.get(arch) != "ok":
            warnings.append(f"no '{arch}' model has loaded with '{image}' yet: if its engine does not know the architecture the load fails, and the node remembers it")
        file_key = f"{row['file']}:{row['size_bytes']}"
        failed_before = self.caps.file_failures(image, local[image]).get(file_key)
        if failed_before:
            errors.append(f"this file did not load with '{image}' last time ({failed_before}): another engine is needed, trying again changes nothing")
        elif row.get("mtp_layers") and caps and caps.get("mtp") is False:
            errors.append(f"this file has an MTP head and the engine in '{image}' has no MTP support (--spec-type draft-mtp is not among its options): it stops with 'missing tensor'; use an engine built with MTP")
        elif row.get("mtp_layers") and not mtp:
            warnings.append(f"this file carries an MTP head ({row['mtp_layers']} extra layer): tick MTP to use it; an engine built without MTP support stops with 'missing tensor'")
        elif row.get("mtp_layers"):
            warnings.append("MTP is on: only an engine built with MTP support (--spec-type draft-mtp) can read this file; any other stops with 'missing tensor'")
        if mtp and caps and caps.get("mtp") is False and not row.get("mtp_layers"):
            errors.append(f"the engine in '{image}' has no MTP support (--spec-type draft-mtp is not among its options)")
        if mtp and not row.get("mtp_layers"):
            errors.append("MTP was asked for but this file has no MTP head")
        total = [v["vram_bytes"] for k, v in gpuarch.cards(self.config.gpus, self._sys).items() if k in cards]
        if backend != "cpu" and not cpu_moe and total and all(total) and row["size_bytes"] > sum(total) * 0.98:
            errors.append(f"the model is {row['size_gb']} GB and the cards have {round(sum(total) / 1e9, 1)} GB of video memory in all: it will not fit (cpu_moe puts a mixture-of-experts model's experts in RAM)")
        trained = row["context_length"] if isinstance(row["context_length"], int) and row["context_length"] > 0 else None
        wanted = context if context is not None else self.config.adhoc_context
        if isinstance(wanted, bool) or not isinstance(wanted, int) or not (wanted == 0 or 512 <= wanted <= 1_048_576):
            raise BadArguments("context must be 0 (the engine fits it to memory) or a whole number between 512 and 1048576")
        fit = wanted == 0
        chosen = min(trained or 262_144, 1_048_576) if fit else wanted
        if trained and chosen > trained:
            errors.append(f"context {chosen} is more than the {trained} this model was trained for")
        ctype = cache or self.config.adhoc_cache_type
        pid = adhoc_id(row["file"])
        taken = {p.port for k, p in self.presets.items() if k != pid} | {c.port for c in self.launcher.containers(running_only=True) if c.preset != pid}      # a model that outlived a restart has a port and no preset
        port = self.presets[pid].port if pid in self.presets else next((n for n in range(self.config.adhoc_port_start, 65536) if n not in taken), None)
        if port is None:
            raise ActionFailed("no free port from adhoc_port_start up")
        shown = min(chosen, trained) if trained else chosen             # the plan is built within the model's limit; asking for more is the error above
        try:
            preset = Preset(id=pid, description=f"{row['file']} on {image} (chosen from the node, not a preset file)", file=row["file"], folders=[row["folder"]], image=image,
                            port=port, context=shown, context_max=trained or 1_048_576,
                            cache={"k": ctype, "v": ctype}, args=(["-cmoe"] if cpu_moe else []) + (self._fit_args(gpus) if fit else []) + (["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"] if mtp else []) + ["--cache-ram", str(ram)])
            plan = self.launcher.plan_preset(preset, gpus, shown)
        except BadRequest as e:
            raise BadArguments(str(e)) from None
        except LaunchError as e:
            raise ActionFailed(str(e)) from None
        except ValueError as e:                                          # a cache type or context the preset rules refuse
            raise BadArguments(str(e).splitlines()[-1] if str(e) else "the choice was refused") from None
        return {"ok": not errors, "errors": errors, "warnings": warnings, "preset": pid, "file": row["file"], "architecture": arch, "image": image, "backend": backend,
                "cards": list(cards), "families": families, "context": shown, "context_fit": fit, "cache": ctype, "cache_ram": ram, "port": port, "engine": engine or ENGINE_BINARY,
                "engine_can_run": ({k: caps[k] for k in ("backend", "targets", "version")} if caps else None), "_preset": preset, "_plan": plan}

    @action(Level.READ)
    def model_load_preview(self, file: str, image: str, gpus: str, context: int | None = None, cpu_moe: bool = False, cache: str | None = None, mtp: bool = False, cache_ram: int | None = None) -> dict:
        """What loading this model with this engine would do, and whether it can work, before anything starts. `file` is a `path` from `model_search`, `image` an image from `image_engines`,
        `gpus` one card ('1'), several ('1,2': the cards work together, layers split between them), 'both' (every configured card) or 'cpu'. `context` (0 = the engine fits it to the memory of the cards, up to what the model was trained for; default `adhoc_context`, which is 0 unless the owner set a number), `cpu_moe` (keep a mixture-of-experts model's experts in RAM: `-cmoe`) and `cache` (KV cache type, default `adhoc_cache_type`) and `mtp` (use the MTP head of a model that has one: `--spec-type draft-mtp`) and `cache_ram` (the prompt cache in RAM, `--cache-ram`, in MiB: 0 = off, the default `adhoc_cache_ram_mb`; it is a ceiling that fills as prompts are stored, and a repeated prompt prefix is then not computed again) are optional. The answer has `ok`, `errors`
        (they stop a load: the engine is built for another GPU family or backend, an architecture the engine did not know, a model larger than the cards' memory), `warnings`, the `cards` with their GPU
        `families`, what the `engine_can_run` (backend, GPU families, version), the `port` and the exact `command`. An image the node never looked into is looked into once (no network, no GPU)."""
        out = self._adhoc_prepare(file, image, gpus, context, cpu_moe, cache, mtp, cache_ram)
        plan = out.pop("_plan")
        out.pop("_preset")
        out["command"] = list(plan.argv)
        return out

    @action(Level.READ)
    def model_load_options(self, gpus: str = "") -> dict:
        """What can be loaded on the cards you pick: use it to fill the choices of a loader. `cards` lists every configured card with its GPU `family` and `vram_bytes`. With `gpus` (one card
        '1', several '1,2', 'both' or 'cpu'; empty = nothing picked yet) `images` lists the engine images on this machine the owner allows (as `model_load_preview` does), each with `usable`
        (true: its engine was built for those cards; false: it was not, `why` says so; null: the image was never looked into, so unknown) and `also`, the other cards the same engine can run
        (same backend and GPU family), which is where a model too big for one card can grow. `models` lists what `model_search` finds (without projectors) with `fits`: false when the file is
        larger than the picked cards' video memory together (null when that is not known). Nothing runs and nothing is looked into: an image shows `usable: null` until `image_engine_register` or
        a load has looked inside it."""
        if self._win:
            raise ActionFailed("loading models is not available on Windows yet")
        try:
            picked = self.launcher._cards(gpus) if gpus else ()
            backend = self.config.backend_of(picked) if picked else None
        except (BadRequest, ConfigError) as e:
            raise BadArguments(str(e)) from None
        info = gpuarch.cards(self.config.gpus, self._sys)
        cards = [{"card": k, "family": v["family"], "vram_bytes": v["vram_bytes"], "backend": self.config.spec_for(k).backend} for k, v in sorted(info.items(), key=lambda kv: int(kv[0]))]
        local = engines_mod.local_images(self.executor)
        images = []
        for image in sorted(local):
            if not self._adhoc_image_allowed(image):
                continue
            caps = self.caps.get(image, local[image])
            if caps and caps.get("scan") != engines_mod.SCAN_LEVEL:         # looked into by an older scan (no MTP answer): once, now, so the list can say it
                found, _ = engines_mod.scan(self.executor, image, self.launcher.engine_of(image)[0] or ENGINE_BINARY)
                if found:
                    self.caps.set(image, local[image], self.launcher.engine_of(image)[0] or ENGINE_BINARY, found)
                    caps = self.caps.get(image, local[image])
            row = {"image": image, "scanned": bool(caps), "backend": caps and caps["backend"], "targets": caps and caps["targets"], "mtp": caps and caps.get("mtp"), "usable": None, "why": None, "also": []}
            if caps and picked:
                wanted = {"nvidia": "cuda"}.get(backend, backend)
                if caps["backend"] != wanted:
                    row["usable"], row["why"] = False, f"built for {caps['backend']}, the cards are {wanted}"
                elif backend == "rocm" and caps["targets"]:
                    bad = [k for k in picked if info.get(k, {}).get("family") not in (None, *caps["targets"])]
                    row["usable"] = not bad
                    row["why"] = f"built for {', '.join(caps['targets'])}, card {bad[0]} is {info[bad[0]]['family']}" if bad else None
                else:
                    row["usable"] = True
                if row["usable"]:
                    row["also"] = [c["card"] for c in cards if c["card"] not in picked and c["backend"] == backend and (backend != "rocm" or not caps["targets"] or c["family"] in caps["targets"])]
            images.append(row)
        total = [info[k]["vram_bytes"] for k in picked if k in info] if picked and backend != "cpu" else []
        capacity = sum(total) if total and all(total) else None
        models = [{**m, "fits": None if capacity is None else m["size_bytes"] <= capacity * 0.98} for m in self.model_search()["models"] if m["kind"] != "mmproj"]
        return {"gpus": gpus, "cards": cards, "images": images, "models": models, "vram_bytes": capacity,
                "defaults": {"context": self.config.adhoc_context, "cache": self.config.adhoc_cache_type, "cache_ram": self.config.adhoc_cache_ram_mb,
                             "cache_ram_choices": list(self.config.adhoc_cache_ram_choices_mb)}}

    @action(Level.PRESET)
    def model_load_start(self, file: str, image: str, gpus: str, context: int | None = None, cpu_moe: bool = False, cache: str | None = None, mtp: bool = False, cache_ram: int | None = None) -> dict:
        """Load a model with the engine and the cards you choose, without a preset file: the same checks as `model_load_preview` (a load with `errors` is refused), then the load of a preset the
        node builds for this one (`adhoc-<model>`, kept until the node restarts; stop it with `preset_stop`, reload it with this action). Containers that hold those cards are removed first.
        Returns a job_id at once; follow it with job_result. If the engine does not know the model's architecture the load fails and the node remembers it for this image.
        `cache_ram` is the prompt cache in RAM in MiB (`--cache-ram`; 0 = off, the default `adhoc_cache_ram_mb`)."""
        out = self._adhoc_prepare(file, image, gpus, context, cpu_moe, cache, mtp, cache_ram)
        preset, plan = out.pop("_preset"), out.pop("_plan")
        if out["errors"]:
            raise ActionFailed("; ".join(out["errors"]))
        try:
            self.launcher.check_images([plan])
        except LaunchError as e:
            raise ActionFailed(str(e)) from None
        if self.launcher._lock.locked():
            raise BusyError(self.launcher.busy_message())
        image_id = engines_mod.local_images(self.executor).get(image, "")
        arch = out["architecture"]
        file_key = f"{preset.file}:{next((m['size_bytes'] for m in self.model_search()['models'] if m['path'] == file), 0)}"
        known = preset.id in self.presets
        self.presets[preset.id] = preset

        def work(progress):
            try:
                result = self.launcher.load(plan, progress)
            except LaunchError as e:
                self._learn(image, image_id, arch, file_key, str(e))
                if not known:
                    self.presets.pop(preset.id, None)
                raise
            self._learn(image, image_id, arch, file_key, None)
            if out["context_fit"]:                                         # the plan only knew the limit: say what the engine really took
                slots = self._http_get(self._probe_host(), plan.host_port, "/slots")
                info = inference.parse_slots(slots[1]) if slots and slots[0] == 200 else None
                if info and info["context"]:
                    result = {**result, "context": info["context"], "context_fit": True}
            return result
        job = self.jobs.start("model_load_start", work, on_finish=lambda j: self.audit.record(source="job", action=f"model_load_start.{j.id}", args={"file": preset.file, "image": image, "gpus": gpus},
                                                                                              ok=j.error is None, error=j.error), start_now=False)
        self._after_audit(job.launch)
        return {"job_id": job.id, "state": "started", "preset": preset.id, "port": out["port"], "cards": out["cards"], "warnings": out["warnings"], "context": out["context"], "context_fit": out["context_fit"]}

    def _learn(self, image: str, image_id: str, arch: str | None, file_key: str, error: str | None) -> None:
        """Remember what a load taught: an architecture the engine did not know, a file it could not read (this file, with this engine: reading it again will not work), or that it works."""
        if error is None:
            if arch:
                self.caps.note_architecture(image, image_id, arch, "ok")
            self.caps.note_file(image, image_id, file_key, None)
        elif arch and "unknown model architecture" in error:
            self.caps.note_architecture(image, image_id, arch, "unsupported")
        elif (m := re.search(r"(missing tensor '[^']{1,80}'|tensor '[^']{1,80}' has wrong shape)", error)):
            self.caps.note_file(image, image_id, file_key, m.group(1))

    # ── the node's own door (not an action: the share token, not the main one, opens it; see server.py) ──
    def share_listing(self) -> list[dict]:
        """What the door offers: `[{file, size_bytes, sha256}]`; `sha256` is null until `model_checksum` has hashed that file here (the door never hashes while a neighbour waits)."""
        return [{"file": f["file"], "size_bytes": f["size_bytes"], "sha256": self.hashes.get(f["path"])} for f in models_mod.share_files(self.presets)]

    def share_path(self, file: str):
        """The path of one file the door may serve, or None."""
        if not isinstance(file, str) or not models_mod.MODEL_FILE.fullmatch(file):
            return None
        return next((f["path"] for f in models_mod.share_files(self.presets) if f["file"] == file), None)

    @action(Level.READ)
    def model_checksum(self, folder: str, file: str, expected: str | None = None) -> dict:
        """SHA-256 of one finished model file (a job: a model is many GB, so it takes minutes; follow it with job_result). `folder` is one of the folders `node_models` shows,
        `file` the .gguf name in it (a `.part` file, still being copied, is refused). With `expected` (the hash on the model's page, 64 lowercase hex characters) the result says
        whether it `matches`. Nothing is installed and no model file is touched; the result is kept in the node's own cache file (`hashes_file`) so a neighbour node can read it."""
        home = models_mod.folder_of(self.presets, folder)
        if home is None:
            raise BadArguments(f"'{folder}' is not a model folder of the presets: see node_models")
        if not isinstance(file, str) or not models_mod.MODEL_FILE.fullmatch(file):
            raise BadArguments("file must be a .gguf file name without directories (a .part file is still being copied)")
        if expected is not None and not (isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise BadArguments("expected must be 64 lowercase hexadecimal characters")
        path = home / file
        if not path.is_file():
            raise BadArguments(f"{path} does not exist")

        def work(progress):
            size = path.stat().st_size
            try:
                digest = models_mod.checksum(path, lambda done, total: progress(f"{done * 100 // max(total, 1)} % ({round(done / 1e9, 1)} of {round(total / 1e9, 1)} GB)"))
            except OSError as e:
                raise ActionFailed(f"cannot read {path}: {e}") from None
            self.hashes.put(path, digest)
            return {"folder": folder, "file": file, "size_bytes": size, "sha256": digest, "matches": None if expected is None else digest == expected}
        job = self.jobs.start("model_checksum", work, on_finish=lambda j: self.audit.record(source="job", action=f"model_checksum.{j.id}", args={"folder": folder, "file": file},
                                                                                           ok=j.error is None, error=j.error), start_now=False)
        self._after_audit(job.launch)
        return {"job_id": job.id, "state": "started"}

    @action(Level.READ)
    def image_engines(self) -> list[dict]:
        """Where llama-server is inside every image the presets use (and every image registered): `engine` is the path the node will run, `source` says who
        decided it: `config` (engine_paths in config.yaml), `registered` (the node found and checked it: `image_engine_register`) or `default` (the node's own
        images; a public llama.cpp image that keeps the server in /app needs registering). `present` says whether the image is on this machine.
        Every tagged image on this machine is listed. `listed` says whether a preset or recipe_images names it; an image nobody listed has `source: unknown`.
        After `image_engine_register` has looked inside an image, `scanned` is true and `backend` (rocm, cuda, vulkan, intel, cpu), `targets` (the GPU families the engine
        was built for, for example gfx906 or gfx1030: a card of another family cannot use that engine) and `version` say what it can run."""
        used: dict[str, list[str]] = {}
        for p in self.presets.values():
            for image in engines_mod.images_of(p):
                used.setdefault(image, []).append(p.id)
        for image in {**self.launcher.engines.all(), **self.config.engine_paths}:
            used.setdefault(image, [])
        local = {} if self._win else engines_mod.local_images(self.executor)
        listed = set(used) | set(self.config.recipe_images)
        for image in local:
            used.setdefault(image, [])
        rows = []
        for image in sorted(used):
            path, source = self.launcher.engine_of(image)
            caps = self.caps.get(image, local.get(image)) or {}
            row = {"image": image, "engine": path or ENGINE_BINARY, "source": source, "used_by": sorted(used[image]),
                   "present": (image in local or self.launcher.image_problem(image) is None) if not self._win else None, "listed": image in listed,
                   "scanned": bool(caps), "backend": caps.get("backend"), "targets": caps.get("targets"), "version": caps.get("version"), "mtp": caps.get("mtp")}
            if image not in listed and source == "default":
                row["engine"], row["source"] = None, "unknown"          # an image nobody listed: where its server is, nobody checked yet
            rows.append(row)
        return rows

    @action(Level.READ)
    def preset_preview(self, preset: str, gpu: str, context: int | None = None) -> dict:
        """The exact `docker run` that `preset_load_start(preset, gpu, context)` would run, and which llama-server arguments win. Nothing runs and nothing is freed.
        The node writes its own arguments first (`-ngl 99`, `--flash-attn on`, `--parallel 1`, `--jinja`, cache types), then the preset's `args`, then the backend extras;
        llama-server reads them in order and the last one wins, so `overridden` lists every node argument a preset replaces (for example `-ngl auto`).
        `effective` is what the model really runs with. `image_available` says whether the Docker image is on this machine."""
        if self._win:
            raise ActionFailed("loading models is not available on Windows yet, so there is nothing to preview")
        try:
            plan = self.launcher.plan(preset, gpu, context)
        except BadRequest as e:
            raise BadArguments(str(e)) from None
        except LaunchError as e:
            raise ActionFailed(str(e)) from None
        if plan.command is not None:
            spec = plan.command
            return {"preset": plan.preset_id, "gpu": plan.gpu, "kind": "command", "cards": list(plan.cards), "port": plan.host_port, "container": plan.container,
                    "command": shlex.join(plan.argv), "argv": list(plan.argv), "stop": shlex.join(self.launcher._command_argv(spec, spec.stop)),
                    "health_path": spec.health_path, "timeout_seconds": spec.timeout_seconds or self.config.load_timeout_seconds, "log": spec.log,
                    "image_available": True, "image_note": None, "warnings": []}
        result = preview.describe(plan)
        path, source = self.launcher.engine_of(plan.image)
        result["engine"], result["engine_source"] = path or ENGINE_BINARY, source            # config.yaml (engine_paths), registered by the node, or the node's own default
        try:
            self.launcher.check_images([plan])
            result["image_available"], result["image_note"] = True, None
        except ImageUnavailable as e:
            result["image_available"], result["image_note"] = False, str(e)
        return result

    @action(Level.READ)
    def profile_list(self) -> list[dict]:
        """The profiles (sets of presets loaded together): steps, and `loaded: true` when every step's container is running on its GPU. `problems` lists what would stop a load now and was fine
        when the profile was saved: the model file of a free step that moved or the engine image that is no longer on this machine (a profile is checked in full only when it is saved and loaded)."""
        running = {c.name: c for c in self.launcher.containers(running_only=True)}
        local = None
        out = []
        for p in self.profiles.values():
            problems = []
            for n, s in enumerate(p.steps, 1):
                if not s.free:
                    continue
                if not Path(s.file).is_file():
                    problems.append(f"step {n}: the model file {s.file} is not there any more")
                if not self._win:
                    local = engines_mod.local_images(self.executor) if local is None else local
                    if s.image not in local:
                        problems.append(f"step {n}: the image {s.image} is not on this machine")
            loaded = bool(p.steps)
            for step in p.steps:
                c = running.get(self.launcher.name_of(step.preset_id))
                try:
                    cards = set(self.launcher._cards(step.gpu))
                except BadRequest:                              # a card of this step was taken out
                    cards = None
                if c is None or set(c.gpus) != cards:
                    loaded = False
            out.append({"id": p.id, "description": p.description, "loaded": loaded, **({"problems": problems} if problems else {}),
                        "steps": [s.model_dump(exclude_none=True, exclude_defaults=True) | {"gpu": s.gpu} for s in p.steps]})
        return out

    @action(Level.READ)
    def audit_tail(self, count: int = 50) -> list[dict]:
        """The last calls received by this node (any door), newest last."""
        return self.audit.tail(count)

    @action(Level.READ)
    def audit_history(self, since: str = "", until: str = "", action: str = "", contains: str = "", failed_only: bool = False, reads: bool = False, by: str = "month", limit: int = 50) -> dict:
        """The whole history of this node, archive included, to see how the machine and its use changed over time: `counts` (per period and action: `calls`, `failed`) and the newest
        `limit` `rows` that match (at most 500). `since` and `until` are dates, both included ("2026-12" or "2026-12-05"); `action` is one action (the results of its jobs too);
        `contains` is a text to find in the line (a preset, an address, an error); `failed_only` keeps the errors; `by` is day, month or year. Calls that only read are left out
        unless `reads` is true or `action` names one (a failed one is always there). It reads every file, so a long history takes a few seconds."""
        if by not in PERIODS:
            raise BadArguments(f"by must be one of: {', '.join(PERIODS)}")
        self._check_dates(since=since, until=until)
        looks = {n for n, fn in self.actions().items() if self.level_of(fn) is Level.READ}
        quiet = lambda row: bool(row.get("ok")) and row["action"] in looks             # noqa: E731
        return self.audit.history(since=since, until=until, action=action, contains=contains, failed_only=failed_only, by=by, limit=limit,
                                  skip=(lambda row: False) if reads or action else quiet)

    @action(Level.READ)
    def archive_list(self) -> dict:
        """The archive of this node: `files` (full audit logs and speed tests moved out of the way, and copies the owner put there), each with its size, the first and last date in it and
        `read` (false: a copy that `audit_history` and `benchmark_results` do not look into),
        `set_aside` (files given up with `archive_trash`, which the owner deletes by hand) and `total_bytes`. The node never deletes anything here."""
        folder = self.config.archive_dir
        try:
            files, aside = statefile.archive_files(folder), statefile.archive_files(folder / statefile.SET_ASIDE)
        except OSError as e:
            raise ActionFailed(f"cannot read the archive {folder}: {e.strerror or e}") from None
        used = {p.name for log in (self.config.audit_log, self.config.benchmarks_file) for p in statefile.archived(log, folder)}
        files = [{**f, "read": f["file"] in used} for f in files]
        return {"folder": str(folder), "files": files, "set_aside": aside, "total_bytes": sum(f["size_bytes"] for f in files + aside)}

    @action(Level.PRESET)
    def archive_trash(self, file: str, agreed: str) -> dict:
        """Give up one file of the archive (a name from `archive_list`), ONLY after the human said yes to that file: first tell them what it holds and from when to when. `agreed` is what
        they answered, in their words; it stays in the audit log. The file is MOVED into `_to_delete` inside the archive and is no longer read (its speed tests and calls disappear from
        `benchmark_results` and `audit_history`); the owner deletes it by hand, or moves it back."""
        if len(agreed.strip()) < 2:
            raise BadArguments("agreed must be what the human answered when you asked about this file: ask first")
        try:
            target = statefile.set_aside(file, self.config.archive_dir)
        except ValueError as e:
            raise BadArguments(f"{e} (see archive_list)") from None
        except OSError as e:
            raise ActionFailed(f"cannot set {file} aside: {e.strerror or e}") from None
        return {"file": file, "moved_to": str(target), "undo": f"mv '{target}' '{self.config.archive_dir}/'"}

    @action(Level.READ)
    def recipe_list(self) -> list[dict]:
        """The built-in recipes (optional machine set-up): id, description, parameters and whether this node has recipes on (`enabled`)."""
        return self.recipes.catalog()

    @action(Level.READ)
    def recipe_plan(self, recipe: str, params: dict | None = None) -> dict:
        """Plan a recipe without changing anything: the exact commands, what is already done, what is missing, what would change, whether it can be undone,
        a `plan_id` and a hash, valid for 10 minutes. Needs `recipes_enabled` on the node. Show the plan to the human; `recipe_apply` runs exactly it."""
        try:
            return self.recipes.plan(recipe, params)
        except RecipeError as e:
            raise self._recipe_error(e) from None

    # ── level 1: preset-level operations (only in 'operational' mode) ───────────────────────────
    @action(Level.PRESET)
    def image_engine_register(self, image: str, path: str | None = None) -> dict:
        """Find llama-server inside a Docker image, check that it is there, and remember it (the file engines.json next to config.yaml) so presets that use
        this image run the right binary; no hand-written `engine_paths` needed. Without `path` it looks where the known llama.cpp images keep it
        (the node's own default, /app/llama-server, /app/build/bin/llama-server, /usr/local/bin/llama-server); with `path` it checks that exact file.
        It starts the image for an instant with its entrypoint replaced by `test -x`, with no network, no GPU and no model, and never downloads anything.
        Only an image that a preset uses (or recipe_images lists) is accepted, the image must already be on this machine, and the file name must say `server`.
        `engine_paths` in config.yaml wins: for such an image nothing is registered, the engine it names is only looked at (a different `path` is refused). Takes effect at the next load; running models are not touched."""
        if self._win:
            raise ActionFailed("images and engines are not available on Windows yet")
        known = {i for p in self.presets.values() for i in engines_mod.images_of(p)} | set(self.config.recipe_images)
        if image not in known | set(self.launcher.engines.all()) and not (self.config.engine_scan_unlisted and image in engines_mod.local_images(self.executor)):
            raise PermissionDenied(f"image '{image}' is not one the owner listed: it is used by no preset and is not in recipe_images; "
                                   f"add a preset that uses it first, or set engine_scan_unlisted: true in config.yaml (images: {', '.join(sorted(known)) or 'none'})")
        if image in self.config.engine_paths:
            configured = self.config.engine_paths[image]
            if path is not None and path != configured:
                raise ActionFailed(f"engine_paths in config.yaml already says where '{image}' keeps its engine ({configured}); that wins, edit it there")
            return self._scan_configured(image, configured)             # no path given: nothing is registered, the engine is only looked at
        if path is not None and not (engine_path_ok(path) and engines_mod.looks_like_a_server(path)):
            raise BadArguments("path must be the absolute path of the engine inside the image, plain characters and no '..', "
                               "with a file name that says server, for example /app/llama-server")
        problem = self.launcher.image_problem(image)
        if problem:
            raise ActionFailed(problem + ". Nothing was changed.")
        candidates = (path,) if path else (ENGINE_BINARY, *engines_mod.KNOWN_ENGINE_PATHS)
        found, why = engines_mod.detect(self.executor, image, candidates)
        if why:
            raise ActionFailed(f"could not look inside '{image}': {why}. Nothing was changed.")
        if found is None:
            raise ActionFailed(f"no engine at {path} inside '{image}'" if path else
                               f"no llama-server found in '{image}' (looked in: {', '.join(candidates)}); give its path as `path`. Nothing was changed.")
        caps, caps_note = engines_mod.scan(self.executor, image, found)                  # what the engine can run: best effort, never a reason to refuse
        if caps:
            self.caps.set(image, engines_mod.local_images(self.executor).get(image, ""), found, caps)
        if found == ENGINE_BINARY:
            self.launcher.engines.remove(image)           # the default needs no entry, and an old entry for it would only confuse
            return {"image": image, "engine": found, "source": "default", "registered": False, "checked": True, "caps": caps, "caps_note": caps_note or None,
                    "note": "this is where the node's own images keep the server: it is the default, so nothing needs registering"}
        before = self.launcher.engines.set(image, found)
        return {"image": image, "engine": found, "source": "registered", "registered": True, "checked": True, "previous": before, "caps": caps, "caps_note": caps_note or None,
                "note": "the next load of a preset that uses this image runs it; running models are not touched. Undo: image_engine_forget"}

    def _scan_configured(self, image: str, engine: str) -> dict:
        """An image whose engine config.yaml names: look at what it can run, change nothing else (engines.json is not touched)."""
        problem = self.launcher.image_problem(image)
        if problem:
            raise ActionFailed(problem + ". Nothing was changed.")
        found, why = engines_mod.detect(self.executor, image, (engine,))
        if why:
            raise ActionFailed(f"could not look inside '{image}': {why}. Nothing was changed.")
        if found is None:
            raise ActionFailed(f"engine_paths in config.yaml says '{engine}' for '{image}', but there is no such file inside it. Nothing was changed.")
        caps, caps_note = engines_mod.scan(self.executor, image, engine)
        if caps:
            self.caps.set(image, engines_mod.local_images(self.executor).get(image, ""), engine, caps)
        return {"image": image, "engine": engine, "source": "config", "registered": False, "checked": True, "caps": caps, "caps_note": caps_note or None,
                "note": "engine_paths in config.yaml decides where the engine is; only what it can run was looked at"}

    @action(Level.PRESET)
    def image_engine_forget(self, image: str) -> dict:
        """Remove what `image_engine_register` remembered for an image; its presets go back to the node's default engine path.
        An `engine_paths` entry in config.yaml is not touched (the owner removes that by hand)."""
        if not self.launcher.engines.remove(image):
            raise ActionFailed(f"nothing is registered for '{image}'" + (" (engine_paths in config.yaml has it: edit that file)" if image in self.config.engine_paths else ""))
        return {"image": image, "forgotten": True, "note": "the next load uses the default engine path unless engine_paths in config.yaml says otherwise"}

    @action(Level.PRESET)
    def hardware_update(self) -> dict:
        """Look for the GPUs again and write them into config.yaml: the block between the `# BEGIN hardware` and `# END hardware` lines (the rest of the file is kept,
        a backup is made). A card a preset uses keeps its number; a configured card not found here is marked `installed: false`
        (its number stays reserved, nothing is loaded on it; the mark goes when the card is back) and listed in `missing`. Nothing restarts: the node reads
        config.yaml at start, so the change applies after a restart."""
        if self._win:
            raise ActionFailed("the hardware is not read on Windows yet")
        if self.config.config_file is None:
            raise ActionFailed("this node does not know its config file, so it cannot write the hardware into it")
        sys = Path(self._inventory_roots.get("sys", "/sys"))
        found = gpudetect.with_serials(gpudetect.detect(sys, Path(self._inventory_roots.get("dev", "/dev"))), sys)
        try:
            result = hwconfig.write(self.config.config_file, found)
        except ConfigError as e:
            raise ActionFailed(str(e)) from None
        return {"changed": result.changed, "added": result.added, "updated": result.updated, "kept": result.kept, "missing": result.missing, "marked": result.marked, "notes": result.notes,
                "backup": str(result.backup) if result.backup else None,
                "note": ("Hardware updated in config.yaml. Restart the node for the change to apply, then reload this page." if result.changed
                         else "Hardware is already up to date: nothing changed.")}

    @action(Level.PRESET)
    def network_checks_set(self, network_lan: bool | None = None, network_internet: bool | None = None) -> dict:
        """Switch the local-network check and the internet check on or off, the same switches as the page's Network card.
        A check that is off stops measuring until it is switched on again. Give at least one of them, true or false."""
        changes = {k: v for k, v in (("network_lan", network_lan), ("network_internet", network_internet)) if v is not None}
        if not changes:
            raise BadArguments("give network_lan and/or network_internet, true or false")
        try:
            checks = self.prefs.set(changes)
        except ValueError as e:
            raise BadArguments(str(e)) from None
        self.network.poke()
        return {"checks": checks}

    @action(Level.READ)
    def update_check(self) -> dict:
        """Is there a newer commit on the node's GitHub branch (`update_repo`, `update_branch` in config.yaml)? Gives `installed`, `latest` and `update_available`
        (None when it could not be told; `error` says why). Asks GitHub at most every `update_check_seconds`; changes nothing."""
        return update_mod.check(self.config, self.executor)

    @action(Level.PRESET)
    def update_apply(self) -> dict:
        """Install the newest commit, from the node's page only (a trusted browser, `ui_control: true`): an AI cannot start it. On Windows the node stops and starts again
        in about a minute (config.yaml and the token are kept); on a git checkout it pulls and the owner restarts the service. The same as `ainode update --apply`."""
        if getattr(self._local, "source", None) != "ui":
            raise PermissionDenied("updating is started from the node's page (a trusted browser) or with `ainode update --apply` on the machine: an AI cannot start it")
        try:
            return update_mod.apply(self.config, self.executor, windows=os.name == "nt")
        except update_mod.UpdateError as e:
            raise ActionFailed(str(e)) from None

    @action(Level.PRESET)
    def shell_off(self) -> dict:
        """Turn shell access off at once: its lines go out of config.yaml (so it stays off after a restart) and shell_run is refused from now on.
        Only removes power, so the page and an AI may both do it."""
        if self.config.config_file is None:
            raise ActionFailed("this node does not know its config file, so shell access cannot be written into it")
        try:
            shellaccess.disable(self.config.config_file)
        except shellaccess.ShellAccessError as e:
            raise ActionFailed(str(e)) from None
        self.config = dataclasses.replace(self.config, shell_access=False, shell_risk_accepted="", shell_until=None)
        return {"shell": shellaccess.describe(self.config), "note": "Shell access is off: shell_run is refused from now on."}

    @action(Level.PRESET)
    def shell_on(self, word: str, until: str = "") -> dict:
        """Turn shell access on, from the node's page only: the owner, at a trusted browser, types ACCETTO after reading the risks, the same as `ainode shell --enable`
        at a terminal, and may give an end time ('90m', '4h', '2d', or a date and time). An AI cannot turn it on (MCP and REST are refused); it takes effect at once, no restart."""
        if getattr(self._local, "source", None) != "ui":
            raise PermissionDenied("shell access is turned on from the node's page only, by a trusted browser: an AI cannot turn it on")
        if word != shellaccess.ACCEPT_WORD:
            raise BadArguments(f"type {shellaccess.ACCEPT_WORD} exactly to accept the risks")
        if self.config.config_file is None:
            raise ActionFailed("this node does not know its config file, so shell access cannot be written into it")
        if self.config.token_sha256 is None:
            raise ActionFailed("shell access needs a token: run `ainode token --write` first (shell access is refused without one)")
        try:
            end = shellaccess.parse_until(until).replace(microsecond=0) if until else None
        except shellaccess.ShellAccessError as e:
            raise BadArguments(str(e)) from None
        try:
            accepted = shellaccess.enable(self.config.config_file, "page", end)
        except shellaccess.ShellAccessError as e:
            raise ActionFailed(str(e)) from None
        self.config = dataclasses.replace(self.config, shell_access=True, shell_risk_accepted=accepted, shell_until=end)
        return {"shell": shellaccess.describe(self.config),
                "note": "Shell access is on: shell_run works now" + (f", until {end.isoformat()}" if end else ", with no end time") + "."}

    @action(Level.PRESET)
    def preset_load_start(self, preset: str, gpu: str, context: int | None = None) -> dict:
        """Load a model preset on a GPU ('0', '1', ... or 'both'). Containers that occupy those GPUs are removed first.
        Returns a job_id at once; follow it with job_result (a model can take up to a few minutes to answer /health).
        `context` is optional and must stay within the preset's limit."""
        try:
            plan = self.launcher.plan(preset, gpu, context)
            self.launcher.check_images([plan])          # refused at once: nothing is freed for an image that is not there
        except BadRequest as e:
            raise BadArguments(str(e)) from None
        except LaunchError as e:
            raise ActionFailed(str(e)) from None
        if self.launcher._lock.locked():
            raise BusyError(self.launcher.busy_message())
        job = self.jobs.start("preset_load_start", lambda progress: self.launcher.load(plan, progress),
                              on_finish=lambda j: self.audit.record(source="job", action=f"preset_load_start.{j.id}", args={"preset": preset, "gpu": gpu},
                                                                    ok=j.error is None, error=j.error), start_now=False)
        self._after_audit(job.launch)
        return {"job_id": job.id, "state": "started"}

    @action(Level.PRESET)
    def node_benchmark_start(self, preset: str, prompt_tokens: int = 512, generate_tokens: int = 128, repeats: int = 2) -> dict:
        """Speed test of a model that is ALREADY loaded: sends `repeats` real requests (a prompt of about `prompt_tokens` tokens, then `generate_tokens` written) and measures
        prefill (reading the prompt) and generation (writing), in tokens per second, as the model server itself reports them. Returns a job_id at once; follow it with job_result.
        The model must be idle (a busy one would be measured while it serves someone else), the prompt and the answer must fit in the context it was loaded with, and only one test
        runs at a time. The result is also written to benchmarks.jsonl: `benchmark_results` compares presets. It uses the GPU for as long as it runs.
        `earlier` is the newest result of this same test (preset, cards and sizes), null when it was never made."""
        container = next((c for c in self.launcher.containers(running_only=True) if c.preset == preset and c.port is not None), None)
        if container is None:
            raise ActionFailed(f"preset {preset!r} is not loaded: load it first (preset_load_start)")
        host = self.launcher.host_of(preset)
        slots = self._http_get(host, container.port, "/slots")
        info = inference.parse_slots(slots[1]) if slots and slots[0] == 200 else None
        context = info["context"] if info else None
        try:
            benchmark_mod.check_arguments(prompt_tokens, generate_tokens, repeats, context)
        except benchmark_mod.BenchmarkError as e:
            raise BadArguments(str(e)) from None
        if info and info["busy"]:
            raise BusyError(f"{preset} is working on a request right now: wait until it is idle")
        if not self._bench_lock.acquire(blocking=False):
            raise BusyError("another speed test is running")

        def work(progress):
            try:
                stats_path = self._stats_file(container.name)
                before = self._stats_read(container.name, stats_path)
                measured = benchmark_mod.run(self._http_post, host, container.port, prompt_tokens, generate_tokens, repeats, progress)
                if stats_path:
                    time.sleep(benchmark_mod.SETTLE)
                    cache = benchmark_mod.cache_rate(before, self._stats_read(container.name, stats_path))
                    if cache:
                        measured["moe_cache"] = cache
            except benchmark_mod.BenchmarkError as e:
                raise ActionFailed(str(e)) from None
            finally:
                self._bench_lock.release()
            return self.benchmarks.add({"preset": preset, "gpus": list(container.gpus), "context": context, "requested_prompt_tokens": prompt_tokens,
                                        "requested_generate_tokens": generate_tokens, "repeats": repeats, **measured})
        try:
            job = self.jobs.start("node_benchmark_start", work, on_finish=lambda j: self.audit.record(source="job", action=f"node_benchmark_start.{j.id}", args={"preset": preset},
                                                                                                          ok=j.error is None, error=j.error), start_now=False)
        except BaseException:
            self._bench_lock.release()
            raise
        self._after_audit(job.launch)
        same = (preset, list(container.gpus), prompt_tokens, generate_tokens)
        earlier = next((r for r in benchmark_mod.table(self.benchmarks.read()) if (r["preset"], r["gpus"], r["requested_prompt_tokens"], r["requested_generate_tokens"]) == same), None)
        return {"job_id": job.id, "state": "started", "earlier": earlier}

    def _stats_file(self, container: str) -> str | None:
        """The file an engine writes its expert-cache counters to (the container's LLAMA_MOE_STATS_FILE, set by the preset), None when the container has none."""
        r = self.executor.run(["docker", "inspect", "--format", "{{range .Config.Env}}{{println .}}{{end}}", container], timeout=10.0)
        if not r.ok:
            return None
        for line in r.stdout.splitlines():
            name, _, value = line.partition("=")
            if name == benchmark_mod.STATS_ENV and value.startswith("/") and "\x00" not in value:
                return value
        return None

    def _stats_read(self, container: str, path: str | None) -> tuple[int, int] | None:
        if not path:
            return None
        r = self.executor.run(["docker", "exec", container, "tail", "-n", "1", "--", path], timeout=10.0)
        return benchmark_mod.parse_stats(r.stdout) if r.ok else None

    @action(Level.READ)
    def benchmark_results(self, preset: str | None = None, limit: int = 20) -> dict:
        """The speed tests made on this node (newest last, at most `limit`, optionally only one `preset`) and `table`: the newest result for each preset / GPUs / prompt size,
        sorted by prompt size and then by generation speed, so that two presets can be compared at a glance. `total` is how many there are.
        Kept in benchmarks.jsonl, and in the archive once that file is full: no result is ever dropped. Look here before a long test: it may already have been made. Reads only."""
        rows = self.benchmarks.read()
        if preset:
            rows = [r for r in rows if r.get("preset") == preset]
        limit = max(1, min(int(limit), 200))
        return {"results": rows[-limit:], "total": len(rows), "table": benchmark_mod.table(rows)}

    @action(Level.PRESET)
    def preset_stop(self, preset: str) -> dict:
        """Stop and remove the container of a preset."""
        try:
            return self.launcher.stop(preset)
        except BadRequest as e:
            raise BadArguments(str(e)) from None
        except Busy as e:
            raise BusyError(str(e)) from None
        except LaunchError as e:
            raise ActionFailed(str(e)) from None

    @action(Level.PRESET)
    def profile_load_start(self, profile: str) -> dict:
        """Load every step of a profile, one after the other (each step frees its own GPU first). Returns a job_id at once; follow it with
        job_result: the phase reads `step 2/2: lfm on gpu 1`. If a step fails, the containers this job started are removed again and the
        result lists each step as ok, failed, rolled_back or not_run."""
        p = self._profile(profile)
        added: list[str] = []                                          # presets the node builds for the free steps; taken back if the profile cannot start
        learn: dict[int, tuple] = {}                                   # step number -> what a load of a free step teaches
        fitted: set[int] = set()                                       # free steps whose context the engine chose: the result says the real one
        try:
            plans = []
            models = self.model_search()["models"] if any(s.free for s in p.steps) else []      # looked up once for every free step
            local = engines_mod.local_images(self.executor) if models else {}
            for n, s in enumerate(p.steps, 1):
                if not s.free:
                    plans.append(self.launcher.plan(s.preset, s.gpu, s.context))
                    continue
                out = self._adhoc_prepare(s.file, s.image, s.gpu, s.context, s.cpu_moe, s.cache, s.mtp, s.cache_ram, models, local)
                if out["errors"]:
                    raise ActionFailed(f"step {n} ({s.file}): " + "; ".join(out["errors"]))
                preset = out["_preset"]
                if preset.id not in self.presets:
                    added.append(preset.id)
                self.presets[preset.id] = preset                       # so the next free step gets another port
                plans.append(out["_plan"])
                size = next((m["size_bytes"] for m in models if m["path"] == s.file), 0)
                if out["context_fit"]:
                    fitted.add(n)
                learn[n] = (s.image, local.get(s.image, ""), out["architecture"], f"{preset.file}:{size}")
            self.launcher.check_images(plans)           # every step's image, before the first step starts
        except Exception as e:                          # whatever the reason (an image the owner did not allow too): the presets of the free steps go away again
            for pid in added:
                self.presets.pop(pid, None)
            if isinstance(e, BadRequest):
                raise BadArguments(str(e)) from None
            if isinstance(e, LaunchError):
                raise ActionFailed(str(e)) from None
            raise
        if self.launcher._lock.locked():
            for pid in added:
                self.presets.pop(pid, None)
            raise BusyError(self.launcher.busy_message())

        def work(progress):
            def on_step(i, plan, status, error):
                self.audit.record(source="job", action=f"profile_load_start.{progress.job_id}.step{i}",
                                  args={"profile": profile, "preset": plan.preset_id, "gpu": plan.gpu, "status": status},
                                  ok=status == "ok", error=error)
            try:
                steps = self.launcher.load_many(plans, progress, on_step)
            except ProfileLoadFailed as e:
                for n, (image, image_id, arch, key) in learn.items():
                    step = e.steps[n - 1]
                    if step["status"] == "failed":
                        self._learn(image, image_id, arch, key, step.get("error", ""))
                for pid in added:
                    self.presets.pop(pid, None)
                raise JobFailed(str(e), {"profile": profile, "ready": False, "steps": e.steps}) from None
            except LaunchError as e:
                for pid in added:
                    self.presets.pop(pid, None)
                raise JobFailed(str(e)) from None
            for image, image_id, arch, key in learn.values():
                self._learn(image, image_id, arch, key, None)
            for n in fitted:
                step = steps[n - 1]
                slots = self._http_get(self._probe_host(), step["port"], "/slots")
                info = inference.parse_slots(slots[1]) if slots and slots[0] == 200 else None
                if info and info["context"]:
                    step["context"] = info["context"]
            return {"profile": profile, "ready": True, "steps": steps}

        job = self.jobs.start("profile_load_start", work,
                              on_finish=lambda j: self.audit.record(source="job", action=f"profile_load_start.{j.id}", args={"profile": profile},
                                                                    ok=j.error is None, error=j.error), start_now=False)
        self._after_audit(job.launch)
        return {"job_id": job.id, "state": "started"}

    @action(Level.PRESET)
    def profile_stop(self, profile: str) -> dict:
        """Stop and remove the containers of a profile's steps (only those that exist)."""
        p = self._profile(profile)
        try:
            return {"profile": profile, **self.launcher.stop_names([self.launcher.name_of(s.preset_id) for s in p.steps])}
        except Busy as e:
            raise BusyError(str(e)) from None

    @action(Level.PRESET)
    def profile_save(self, id: str, steps: list[dict], description: str = "") -> dict:
        """Create a profile, or replace one with the same id: `steps` is a list of {preset, gpu, context?} (a preset of the node) or of {file, image, gpu, context?, cache?, cpu_moe?, mtp?, cache_ram?} (a model chosen as `model_load_start` does; `gpu` may be several cards, "1,2"). It is checked like the files read at start
        (known presets, GPUs, images, ports, no shared GPU) and written as `<id>.yaml` in the profiles folder; a replaced file is MOVED into `_to_delete` there,
        never deleted. A profile whose models are running is refused: stop it first."""
        try:
            profile = Profile.model_validate({"id": id, "description": description, "steps": steps})
        except ValidationError as e:
            raise BadArguments("; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())) from None
        problems = check_profile(profile, self.presets, sorted(self.config.gpus, key=int), self.config)
        models = self.model_search()["models"] if any(s.free for s in profile.steps) and not problems else []
        local = engines_mod.local_images(self.executor) if models else {}
        for n, s in enumerate(profile.steps, 1):
            if s.free and not problems:                    # the model, the engine and the memory of a free step, as model_load_preview checks them
                try:
                    problems += [f"step {n} ({s.file}): {e}" for e in self._adhoc_prepare(s.file, s.image, s.gpu, s.context, s.cpu_moe, s.cache, s.mtp, s.cache_ram, models, local)["errors"]]
                except (BadArguments, ActionFailed, PermissionDenied) as e:
                    problems.append(f"step {n} ({s.file}): {e}")
        if problems:
            raise BadArguments("the profile is not valid: " + "; ".join(problems))
        old = self.profiles.get(profile.id)
        if old is not None:
            self._refuse_if_running(old, "replaced")
        directory = self.config.profiles_dir
        if old is None and (directory / f"{profile.id}.yaml").exists():
            raise BadArguments(f"{profile.id}.yaml exists in the profiles folder but is not a valid profile of this node: set it aside by hand")
        try:
            before = write_profile(directory, profile, replace=old is not None)
        except (OSError, ProfileError) as e:
            raise ActionFailed(f"cannot write the profile: {e}") from None
        self.profiles[profile.id] = profile
        return {"profile": profile.id, "created": old is None, "file": f"{profile.id}.yaml", "previous": before.name if before else None}

    @action(Level.PRESET)
    def profile_trash(self, profile: str) -> dict:
        """Take a profile away: its file is MOVED into `_to_delete` in the profiles folder (the owner deletes it by hand); the models are not touched.
        A profile whose models are running is refused: stop it first."""
        p = self._profile(profile)
        self._refuse_if_running(p, "removed")
        try:
            moved = set_aside(self.config.profiles_dir, p.id)
        except OSError as e:
            raise ActionFailed(f"cannot move the profile file: {e}") from None
        self.profiles.pop(p.id, None)
        return {"profile": p.id, "moved_to": moved.name if moved else None}

    def _refuse_if_running(self, p: Profile, what: str) -> None:
        running = {c.name for c in self.launcher.containers(running_only=True)}
        if any(self.launcher.name_of(s.preset_id) in running for s in p.steps):
            raise BadArguments(f"profile {p.id} has models running: stop it first, it cannot be {what} now")

    @action(Level.PRESET)
    def node_wake(self, peer: str) -> dict:
        """Send a Wake-on-LAN magic packet (UDP broadcast, port 9) to a configured peer. Only peers in the node's configuration can be woken.
        The node must be on the SAME LAN as the peer; a node cannot wake itself, and the packet works only if the peer's network card and
        BIOS/UEFI allow it. No shell is used."""
        target = self.config.peer(peer)
        if target is None:
            raise BadArguments(f"unknown peer '{peer}' (configured: {', '.join(p.name for p in self.config.peers) or 'none'})")
        if not self.config.is_private(target.broadcast):                          # also checked when the config loads: never aim at a public address
            raise ActionFailed(f"the broadcast address of '{peer}' is not a private address, nothing was sent")
        try:
            sent = self._wol_sender(target.mac, str(target.broadcast), WOL_PORT)
        except OSError as e:
            raise ActionFailed(f"could not send the packet: {e.strerror or e}") from None
        return {"sent": True, "peer": target.name, "mac": target.mac, "broadcast": str(target.broadcast), "port": WOL_PORT, "bytes": sent,
                "note": "A magic packet was sent. The machine wakes only if its network card and BIOS/UEFI allow wake-on-LAN and it is on this node's LAN; "
                        "check with a ping a minute later."}

    @action(Level.SHELL)
    def shell_run(self, command: str, timeout_seconds: int = 60) -> dict:
        """Level 3, the free shell: run one command line as the user the node runs as (bash -c on Linux, PowerShell on Windows) and wait for it (default 60 s, at most 600; start
        anything longer in the background and look at its output later). Works only when the owner turned shell access on with `ainode shell --enable` (he typed ACCETTO after reading the risks;
        `node_info.shell` says whether it is on and until when). The whole command is written to the audit log, then a second line with the exit code. Returns exit_code, stdout and stderr
        (each cut to 20000 characters; `truncated` says so). At the timeout the command and everything it started are stopped, and what it had printed is returned with `timed_out`. No terminal: a program that asks a question gets no answer."""
        if not command.strip() or "\x00" in command or len(command) > 8000:
            raise BadArguments("command must be a non-empty line of at most 8000 characters")
        timeout = max(1, min(int(timeout_seconds), 600))
        argv = winsys.shell_argv(command) if os.name == "nt" else ["bash", "-c", command]
        started = time.monotonic()
        r = self.executor.run(argv, timeout=timeout)
        seconds = round(time.monotonic() - started, 1)
        cut = lambda s: (s[:20000], len(s) > 20000)            # noqa: E731
        out, out_cut = cut(r.stdout)
        err, err_cut = cut(r.stderr)
        self._after_audit(lambda: self.audit.record(source="shell", action="shell_run.result", ok=r.returncode == 0,
                                                    args={"exit_code": r.returncode, "seconds": seconds, "stdout_chars": len(r.stdout), "stderr_chars": len(r.stderr)}))
        return {"exit_code": r.returncode, "stdout": out, "stderr": err, "truncated": out_cut or err_cut, "seconds": seconds,
                "timed_out": r.returncode == 124 and "timed out" in r.stderr}

    @action(Level.PRESET)
    def node_shutdown(self) -> dict:
        """Power the machine off in one minute (cancel with node_shutdown_cancel) and stop the node's model containers now. When the machine refuses the shutdown, no model is stopped."""
        if not self._win and self.config.power == "systemd":
            stopped = self.launcher.stop_all()
            return {**self._schedule_poweroff(), "stopped": stopped}
        result = self._run(winsys.SHUTDOWN_COMMAND if self._win else SHUTDOWN_COMMAND)      # first: only the real call proves the rule (sudo-rs lists rules it then refuses), and a minute is left
        return {**result, "stopped": self.launcher.stop_all()}

    def _schedule_poweroff(self) -> dict:
        """`power: systemd`: the same one minute, counted by this process, with no sudo. `systemctl poweroff` runs only if no cancel came first."""
        pending = {"cancelled": False, "started": False}
        with self._power_lock:
            if self._power_pending is not None:                  # asked twice: only the last one counts, so that one cancel is enough
                self._power_pending["cancelled"] = True
            self._power_pending = pending

        def go():
            with self._power_lock:
                if pending["cancelled"]:
                    return
                pending["started"] = True
            r = self.executor.run(POWEROFF_COMMAND_SYSTEMD)
            self.audit.record(source="job", action="node_shutdown.run", args={}, ok=r.ok, error=None if r.ok else (r.stderr.strip() or f"exit code {r.returncode}"))
        self._after_audit(lambda: self._run_later(SHUTDOWN_DELAY_SECONDS, go))
        return {"powering_off_in_seconds": SHUTDOWN_DELAY_SECONDS, "power": "systemd"}

    @action(Level.PRESET)
    def node_suspend(self) -> dict:
        """Stop the node's model containers, then put the machine to sleep (suspend) a few seconds later, after this answer has been sent.
        It wakes with a Wake-on-LAN magic packet from another machine on the LAN (`node_identity.wake_paths` says which wired interfaces can do that; a wifi MAC is never one).
        There is no cancel. If `can_be_woken` is false, only a person at the machine can wake it.
        Off unless the owner sets `suspend_enabled: true`: some boards never resume from sleep and need a power cut."""
        if not self.config.suspend_enabled:
            raise PermissionDenied("suspend is off on this node (suspend_enabled in its config): some machines do not resume from sleep and need a power cut. "
                                   "Use node_shutdown and node_wake instead, or ask the owner to enable it after testing sleep and wake by hand")
        if not self._win and self.config.power != "systemd":
            self._require_sudo(SUSPEND_COMMAND)
        stopped = self.launcher.stop_all()
        paths = self._win.identity()["wake_paths"] if self._win else identity.collect(self.executor, Path(self._inventory_roots.get("sys", "/sys")))["wake_paths"]

        def go():
            r = self.executor.run(winsys.SUSPEND_COMMAND if self._win else (SUSPEND_COMMAND_SYSTEMD if self.config.power == "systemd" else SUSPEND_COMMAND))
            self.audit.record(source="job", action="node_suspend.run", args={}, ok=r.ok, error=None if r.ok else (r.stderr.strip() or f"exit code {r.returncode}"))
        self._after_audit(lambda: self._run_later(SUSPEND_DELAY_SECONDS, go))
        enabled = [p for p in paths if p["wake_on_lan_enabled"]]
        return {"suspending_in_seconds": SUSPEND_DELAY_SECONDS, "stopped": stopped, "can_be_woken": bool(enabled), "wake_paths": paths,
                **({} if enabled else {"warning": "no wired interface has wake-on-LAN enabled: after this nothing but a person at the machine may wake it "
                                                  + ("(Device Manager > the adapter > Power Management > Wake on Magic Packet, and wake-on-LAN in the BIOS/UEFI)" if self._win else
                                                   "(see the wol_enable recipe and `ethtool <if>` as root)")})}

    @action(Level.PRESET)
    def node_shutdown_cancel(self) -> dict:
        """Cancel a pending shutdown."""
        if not self._win and self.config.power == "systemd":
            with self._power_lock:
                pending = self._power_pending
                if pending is None or pending["started"] or pending["cancelled"]:
                    return {"cancelled": False, "reason": "no shutdown is pending on this node"}
                pending["cancelled"] = True
            return {"cancelled": True}
        return self._run(winsys.SHUTDOWN_CANCEL_COMMAND if self._win else ["sudo", "-n", SHUTDOWN_BIN, "-c"])

    @action(Level.RECIPE)
    def recipe_apply(self, plan_id: str) -> dict:
        """Run exactly the plan that `recipe_plan` returned and the human approved (level 2: needs operational mode and `recipes_enabled`). Returns a job_id at once;
        follow it with job_result: one result per step. It refuses an unknown, expired or changed plan, stops at the first failed step, never retries, and audits every step."""
        try:
            plan = self.recipes.take(plan_id)
        except RecipeError as e:
            raise self._recipe_error(e) from None

        def work(progress):
            try:
                return self.recipes.run(plan, progress, progress.job_id)
            except RecipeFailed as e:
                raise JobFailed(str(e), e.result) from None
            except RecipeError as e:
                raise JobFailed(str(e)) from None

        job = self.jobs.start("recipe_apply", work,
                              on_finish=lambda j: self.audit.record(source="job", action=f"recipe_apply.{j.id}", args={"recipe": plan.recipe, "plan_id": plan.plan_id},
                                                                    ok=j.error is None, error=j.error), start_now=False)
        self._after_audit(job.launch)
        return {"job_id": job.id, "state": "started", "recipe": plan.recipe}

    @staticmethod
    def _recipe_error(e: RecipeError) -> ActionError:
        return {"unknown": UnknownJobError, "refused": PermissionDenied, "busy": BusyError}.get(e.kind, BadArguments)(str(e))

    def _profile(self, profile_id: str) -> Profile:
        p = self.profiles.get(profile_id)
        if p is None:
            raise BadArguments(f"unknown profile '{profile_id}' (available: {', '.join(sorted(self.profiles)) or 'none'})")
        return p

    def _require_sudo(self, command: list[str]) -> None:
        """Asks sudo whether it would run `command`, without running it: the models are not stopped for a suspend that is then refused."""
        r = self.executor.run(["sudo", "-n", "-l", *command[2:]])
        if not r.ok:
            raise ActionFailed(f"sudo does not allow {' '.join(command[2:4])} without a password, so nothing was stopped (`ainode doctor --prove-sudo` says what is missing): "
                               f"{r.stderr.strip() or f'exit code {r.returncode}'}")

    def _run(self, argv: list[str]) -> dict:
        r = self.executor.run(argv)
        if not r.ok:
            raise ActionFailed(r.stderr.strip() or f"command failed with exit code {r.returncode}")
        return {"done": True, "output": (r.stdout or r.stderr).strip()}

    def _text(self, argv: list[str]) -> str:
        r = self.executor.run(argv)
        return r.stdout.strip() if r.ok else f"{argv[0]} is not available"

    def _json_lines(self, argv: list[str], keys: tuple[str, ...]) -> list[dict]:
        r = self.executor.run(argv)
        rows = []
        for line in r.stdout.splitlines() if r.ok else []:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            rows.append({k: row.get(k) for k in keys})
        return rows

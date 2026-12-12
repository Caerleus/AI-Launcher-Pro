"""What the node reports about a Windows machine, and the commands that power it off or put it to sleep.

On Linux the node reads /proc and /sys. Windows has neither, so this module asks PowerShell (CIM / NetAdapter cmdlets) through the node's Executor:
one call per section, answered as JSON, kept for a few seconds so that several tools in a row cost one PowerShell start. Every parser is a plain function
over that JSON, so the tests feed it text captured from a real machine and nothing here needs Windows to be tested.

A reading that is not available gives None for that field (or an empty list); a section that fails never fails the call.
"""
from __future__ import annotations

import ipaddress
import json
import re
import threading
import time
from typing import Any, Callable

from .executor import Executor
from .inventory import FEATURES, cpu_level

POWERSHELL = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command"]
SHUTDOWN_COMMAND = ["shutdown.exe", "/s", "/t", "60", "/c", "Shutdown requested by ainode"]
SHUTDOWN_CANCEL_COMMAND = ["shutdown.exe", "/a"]
# Sleep (S3), not hibernate: SetSuspendState through rundll32 hibernates when hibernation is on, this call does what it is asked.
SUSPEND_SCRIPT = ("Add-Type -AssemblyName System.Windows.Forms; "
                  "[System.Windows.Forms.Application]::SetSuspendState([System.Windows.Forms.PowerState]::Suspend, $false, $false)")
SUSPEND_COMMAND = [*POWERSHELL, SUSPEND_SCRIPT]

# shell_run on Windows: UTF-8 in and out (console code page 65001), so accents and tool output are not garbled
SHELL_HEAD = "chcp 65001 > $null; [Console]::OutputEncoding=[Text.Encoding]::UTF8; $OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; "
ICACLS = "icacls.exe"


def shell_argv(command: str) -> list[str]:
    """The argument list that runs one shell_run line in PowerShell."""
    return [*POWERSHELL, SHELL_HEAD + command]


def private_file_command(path: str, user: str) -> list[str]:
    """icacls line that leaves a file to its owner and the system only: no inherited rights, full control for `user` and SYSTEM (the service runs as SYSTEM)."""
    return [ICACLS, path, "/inheritance:r", "/grant:r", f"{user}:(F)", "SYSTEM:(F)"]


_HEAD = "$ErrorActionPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
_TAIL = " | ConvertTo-Json -Depth 5 -Compress"

SCRIPTS: dict[str, str] = {
    # operating system, CPU, disks, page file, battery and (when the firmware gives them) thermal zones
    "system": _HEAD + (
        "$o=Get-CimInstance Win32_OperatingSystem; "
        "$cpu=@(Get-CimInstance Win32_Processor|%{[pscustomobject]@{name=([string]$_.Name).Trim();cores=[int]$_.NumberOfCores;threads=[int]$_.NumberOfLogicalProcessors;"
        "mhz=[int]$_.CurrentClockSpeed;max_mhz=[int]$_.MaxClockSpeed;load=[int]$_.LoadPercentage;socket=$_.SocketDesignation}}); "
        "$disks=@(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3'|%{[pscustomobject]@{name=$_.DeviceID;label=$_.VolumeName;size=[int64]$_.Size;free=[int64]$_.FreeSpace}}); "
        "$pf=@(Get-CimInstance Win32_PageFileUsage|%{[pscustomobject]@{total_mb=[int64]$_.AllocatedBaseSize;used_mb=[int64]$_.CurrentUsage}}); "
        "$bat=@(Get-CimInstance Win32_Battery|%{[pscustomobject]@{status=[int]$_.BatteryStatus;charge=[int]$_.EstimatedChargeRemaining}}); "
        "$tz=@(Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature|%{[pscustomobject]@{name=$_.InstanceName;c=[math]::Round($_.CurrentTemperature/10-273.15,1)}}); "
        "[pscustomobject]@{boot=$o.LastBootUpTime.ToUniversalTime().ToString('o');os=$o.Caption;build=$o.BuildNumber;"
        "total_kb=[int64]$o.TotalVisibleMemorySize;free_kb=[int64]$o.FreePhysicalMemory;cpu=$cpu;disks=$disks;pagefile=$pf;battery=$bat;thermal=$tz}" + _TAIL),
    # adapters, IPv4 addresses, IPv6 binding and Wake-on-LAN setting of each adapter
    "network": _HEAD + (
        "$n=@(Get-NetAdapter|%{[pscustomobject]@{name=$_.Name;desc=$_.InterfaceDescription;idx=[int]$_.ifIndex;mac=$_.MacAddress;status=[string]$_.Status;"
        "speed=[int64]$_.Speed;hardware=[bool]$_.HardwareInterface;virtual=[bool]$_.Virtual;media=[string]$_.PhysicalMediaType}}); "
        "$ip=@(Get-NetIPAddress -AddressFamily IPv4|%{[pscustomobject]@{idx=[int]$_.InterfaceIndex;ip=$_.IPAddress;prefix=[int]$_.PrefixLength;dhcp=([string]$_.PrefixOrigin -eq 'Dhcp')}}); "
        "$v6=@(Get-NetAdapterBinding -ComponentID ms_tcpip6|%{[pscustomobject]@{name=$_.Name;enabled=[bool]$_.Enabled}}); "
        "$pm=@(Get-NetAdapterPowerManagement|%{[pscustomobject]@{name=$_.Name;magic=[string]$_.WakeOnMagicPacket;pattern=[string]$_.WakeOnPattern}}); "
        "[pscustomobject]@{adapters=$n;addresses=$ip;ipv6=$v6;power=$pm}" + _TAIL),
    # video controllers, their real memory size (the CIM value stops at 4 GB) and what the driver says is in use
    "gpu": _HEAD + (
        "$vr=@(); Get-ChildItem 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}'|%{$p=Get-ItemProperty $_.PSPath; "
        "$m=$p.'HardwareInformation.qwMemorySize'; if($m -is [byte[]]){$m=[BitConverter]::ToInt64($m,0)}; "
        "if($p.MatchingDeviceId -and $m){$vr+=[pscustomobject]@{id=[string]$p.MatchingDeviceId;bytes=[int64]$m}}}; "
        "$g=@(Get-CimInstance Win32_VideoController|%{[pscustomobject]@{name=$_.Name;pnp=$_.PNPDeviceID;driver=$_.DriverVersion;ram=[int64]$_.AdapterRAM;status=[string]$_.Status}}); "
        "$used=@(); try{$used=@((Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction Stop).CounterSamples|%{[pscustomobject]@{inst=$_.InstanceName;bytes=[int64]$_.CookedValue}})}catch{}; "
        "[pscustomobject]@{controllers=$g;memory=$vr;usage=$used}" + _TAIL),
    "processes": _HEAD + (
        "@(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process|?{$_.Name -ne '_Total' -and $_.Name -ne 'Idle'}|Sort-Object PercentProcessorTime -Descending|"
        "Select-Object -First 15|%{[pscustomobject]@{pid=[int]$_.IDProcess;name=[string]$_.Name;cpu=[int]$_.PercentProcessorTime;mem_mb=[int]($_.WorkingSet/1MB);seconds=[int64]$_.ElapsedTime}})" + _TAIL),
    "ports": _HEAD + (
        "$pn=@{}; Get-Process|%{$pn[[int]$_.Id]=$_.ProcessName}; "
        "@(Get-NetTCPConnection -State Listen|Sort-Object LocalPort|%{[pscustomobject]@{addr=[string]$_.LocalAddress;port=[int]$_.LocalPort;pid=[int]$_.OwningProcess;name=$pn[[int]$_.OwningProcess]}})" + _TAIL),
}


def _list(value: Any) -> list:
    """PowerShell writes a one-element array as the element itself and an empty one as nothing."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


# ── CPU instruction sets ──────────────────────────────────────────────────────────────────────────────────────────
# IsProcessorFeaturePresent only knows these three; fma, f16c, bmi2 (avx2 level) and the avx512 sub-features come with them on every CPU that has them
# (Haswell and later; Skylake-X and later), so they are inferred and the report says so.
PF_AVX, PF_AVX2, PF_AVX512F = 39, 40, 41


def kernel_feature_probe() -> Callable[[int], bool]:
    try:
        import ctypes
        probe = ctypes.windll.kernel32.IsProcessorFeaturePresent          # type: ignore[attr-defined]
    except (AttributeError, OSError, ImportError):                         # not Windows
        return lambda _n: False
    return lambda n: bool(probe(n))


def cpu_features(probe: Callable[[int], bool]) -> dict[str, bool]:
    avx, avx2, avx512 = probe(PF_AVX), probe(PF_AVX2), probe(PF_AVX512F)
    out = {name: False for name in FEATURES}
    out.update(sse4_2=avx, avx=avx, avx2=avx2, fma=avx2, f16c=avx2, bmi2=avx2,
               avx512f=avx512, avx512bw=avx512, avx512dq=avx512, avx512vl=avx512)
    out["avx10"] = False
    return out


# ── parsers (pure) ────────────────────────────────────────────────────────────────────────────────────────────────
def parse_cpu(system: dict | None, features: dict[str, bool]) -> dict:
    """The shape of inventory.cpu_info. `features_source` says which values are read and which are inferred."""
    packages = _list((system or {}).get("cpu"))
    model = packages[0].get("name") if packages else None
    return {"model": model or None,
            "logical_cores": sum(int(p.get("threads") or 0) for p in packages) or None,
            "physical_cores": sum(int(p.get("cores") or 0) for p in packages) or None,
            "packages": len(packages) or None,
            "avx_flags": [name for name in ("avx", "avx2", "avx512f") if features.get(name)],
            "x86": True, "features": features, "level": cpu_level(features),
            "features_source": "IsProcessorFeaturePresent (avx, avx2, avx512f); fma, f16c, bmi2 and the avx512 sub-features are inferred from them"}


def parse_memory(system: dict | None) -> dict:
    if not system or system.get("total_kb") is None:
        return {"total_mb": None, "available_mb": None}
    return {"total_mb": int(system["total_kb"]) // 1024, "available_mb": int(system["free_kb"]) // 1024}


def uptime_seconds(system: dict | None, now: float | None = None) -> int | None:
    boot = (system or {}).get("boot")
    if not boot:
        return None
    from datetime import datetime, timezone
    try:
        started = datetime.fromisoformat(boot.replace("Z", "+00:00"))
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    current = datetime.fromtimestamp(now, timezone.utc) if now is not None else datetime.now(timezone.utc)
    return max(0, int((current - started).total_seconds()))


def _mac(value: str | None) -> str | None:
    return value.strip().lower().replace("-", ":") if value and value.strip() else None


def _medium(adapter: dict) -> str:
    media = (adapter.get("media") or "").lower()
    if adapter.get("virtual") or not adapter.get("hardware"):
        return "virtual"
    if "802.11" in media or "wireless" in media or "wi-fi" in media:
        return "wireless"
    if "wwan" in media or "wireless wan" in media or "mobile" in media:
        return "modem"
    return "wired" if "802.3" in media else "other"


def _broadcast(address: str, prefix: int | None) -> str | None:
    try:
        net = ipaddress.ip_network(f"{address}/{prefix}", strict=False)
    except ValueError:
        return None
    return str(net.broadcast_address) if net.prefixlen < 31 else None


def parse_network(data: dict | None) -> list[dict]:
    """One entry per adapter (the shape of identity.collect's `interfaces`, with the IPv6 flag of inventory added)."""
    if not data:
        return []
    addresses = _list(data.get("addresses"))
    v6 = {a.get("name"): a.get("enabled") for a in _list(data.get("ipv6"))}
    power = {p.get("name"): p for p in _list(data.get("power"))}
    out = []
    for a in _list(data.get("adapters")):
        name = a.get("name")
        medium = _medium(a)
        magic = (power.get(name) or {}).get("magic", "")
        supported = magic in ("Enabled", "Disabled")
        enabled = magic == "Enabled"
        wol = ({"supported": supported, "enabled": enabled, "source": "NetAdapterPowerManagement"} if supported
               else {"supported": False, "enabled": False, "source": "NetAdapterPowerManagement",
                     "note": "Windows does not report wake-on-magic-packet for this adapter (virtual adapter, driver without support, or the setting could not be read)"})
        ipv4 = [{"address": e["ip"], "prefix": e.get("prefix"), "dynamic": bool(e.get("dhcp")), "broadcast": _broadcast(e["ip"], e.get("prefix"))}
                for e in addresses if e.get("idx") == a.get("idx") and e.get("ip")]
        if medium != "wired":
            wake = {"can_wake_node": False, "reason": {"wireless": "wifi is not a wake path", "modem": "a cellular modem cannot wake the machine",
                                                       "virtual": "a virtual interface cannot wake the machine"}.get(medium, "not a wired Ethernet adapter")}
        elif not supported:
            wake = {"can_wake_node": False, "reason": wol["note"]}
        else:
            wake = {"can_wake_node": True, "wake_on_lan_enabled": enabled,
                    "reason": "wired, and Windows reports the magic-packet setting of the adapter" + ("" if enabled else " (disabled: Device Manager > adapter > Power Management > Wake on Magic Packet)")
                              + "; also needs wake-on-LAN enabled in the BIOS/UEFI and Fast Startup off"}
        out.append({"name": name, "mac": _mac(a.get("mac")), "state": "up" if a.get("status") == "Up" else (a.get("status") or "").lower() or None,
                    "kind": "virtual" if medium == "virtual" else "physical", "medium": medium, "description": a.get("desc"),
                    "speed_mbps": int(a["speed"]) // 1_000_000 if a.get("speed") and int(a["speed"]) > 0 and int(a["speed"]) < 1 << 60 else None,
                    "ipv4": ipv4, "ipv6_enabled": v6.get(name), "wol": wol, "wake": wake})
    return out


def wake_paths(interfaces: list[dict]) -> list[dict]:
    return [{"interface": i["name"], "mac": i["mac"], "broadcast": [e["broadcast"] for e in i["ipv4"] if e.get("broadcast")],
             "wake_on_lan_enabled": i["wake"]["wake_on_lan_enabled"]} for i in interfaces if i["wake"]["can_wake_node"]]


_VENDORS = {"1002": "AMD", "8086": "Intel", "10de": "NVIDIA"}
_PCI = re.compile(r"ven_([0-9a-f]{4})&dev_([0-9a-f]{4})", re.I)


def parse_gpus(data: dict | None) -> list[dict]:
    """The video controllers, with the real memory size from the registry where the driver writes it and the dedicated memory in use where the counters exist.
    Several cards of the same model share one registry value, which is right: they have the same memory."""
    if not data:
        return []
    sizes: dict[tuple[str, str], int] = {}
    for m in _list(data.get("memory")):
        found = _PCI.search(m.get("id") or "")
        if found and m.get("bytes"):
            sizes[(found.group(1).lower(), found.group(2).lower())] = int(m["bytes"])
    used = [int(u["bytes"]) for u in sorted(_list(data.get("usage")), key=lambda u: u.get("inst") or "") if u.get("bytes") is not None]
    controllers = [c for c in _list(data.get("controllers")) if not re.search(r"basic render|remote display|virtual", c.get("name") or "", re.I)]
    out = []
    for i, c in enumerate(controllers):
        found = _PCI.search(c.get("pnp") or "")
        vendor_id, device_id = (found.group(1).lower(), found.group(2).lower()) if found else (None, None)
        size = sizes.get((vendor_id, device_id)) if found else None
        if size is None and c.get("ram") and int(c["ram"]) > 0:
            size = int(c["ram"])                                    # CIM stops at 4 GB: only used when the registry has nothing
        out.append({"card": str(i), "name": c.get("name"), "vendor_id": vendor_id, "device_id": device_id, "vendor": _VENDORS.get(vendor_id or "", None),
                    "driver_version": c.get("driver"), "status": c.get("status"), "total_mb": size // (1024 * 1024) if size else None,
                    "used_mb": (used[i] // (1024 * 1024)) if len(used) == len(controllers) else None})
    return out


def format_processes(rows: list[dict] | dict | None) -> str:
    lines = ["  PID  CPU%  MEM(MB)  ELAPSED(s)  NAME"]
    for r in _list(rows):
        lines.append(f"{r.get('pid', 0):5d} {r.get('cpu', 0):5d} {r.get('mem_mb', 0):8d} {r.get('seconds', 0):11d}  {r.get('name')}")
    return "\n".join(lines)


def format_ports(rows: list[dict] | dict | None) -> str:
    lines = ["Address               Port   PID  Process"]
    for r in _list(rows):
        lines.append(f"{str(r.get('addr')):<20} {r.get('port', 0):6d} {r.get('pid', 0):5d}  {r.get('name') or ''}")
    return "\n".join(lines)


def format_system(system: dict | None) -> dict:
    """The three texts of node_system, as `uptime`, `free` and `df` would print them."""
    if not system:
        return {"uptime": "uptime is not available", "memory": "memory is not available", "disk": "disk is not available"}
    up = uptime_seconds(system)
    days, rest = divmod(up or 0, 86400)
    hours, rest = divmod(rest, 3600)
    mem = parse_memory(system)
    used = mem["total_mb"] - mem["available_mb"]
    pf = _list(system.get("pagefile"))
    swap = (sum(int(p.get("total_mb") or 0) for p in pf), sum(int(p.get("used_mb") or 0) for p in pf))
    disk = ["Drive   Size(GB)  Used(GB)  Free(GB)  Label"]
    for d in _list(system.get("disks")):
        size, free = int(d.get("size") or 0), int(d.get("free") or 0)
        disk.append(f"{d.get('name', '?'):<6} {size / 2**30:9.1f} {(size - free) / 2**30:9.1f} {free / 2**30:9.1f}  {d.get('label') or ''}")
    return {"uptime": f"up {days} days, {hours} hours, {rest // 60} minutes ({system.get('os') or 'Windows'}, build {system.get('build')})" if up is not None else "uptime is not available",
            "memory": f"Mem:  total {mem['total_mb']} MB  used {used} MB  available {mem['available_mb']} MB\nSwap: total {swap[0]} MB  used {swap[1]} MB",
            "disk": "\n".join(disk)}


def parse_cpu_status(system: dict | None, info: dict) -> dict:
    """The shape of cpumon.CpuMonitor.read, as far as Windows says: load is the instantaneous percentage (no 1/5/15 minute averages), temperatures only
    where the firmware exposes an ACPI thermal zone, no throttling counters and no RAPL power."""
    system = system or {}
    cpus = _list(system.get("cpu"))
    temps = _list(system.get("thermal"))
    top = max((t["c"] for t in temps if t.get("c") is not None), default=None)
    packages = []
    for i, c in enumerate(cpus or [{}]):
        packages.append({"package": i, "temperature_c": top if i == 0 else None, "temperature_chip": "ACPI thermal zone" if top is not None and i == 0 else None,
                         "sensors": [{"label": t.get("name"), "temperature_c": t.get("c")} for t in temps] if i == 0 else [],
                         "frequency": {"current_mhz": c.get("mhz"), "max_mhz": c.get("max_mhz")} if c.get("mhz") else None, "power_w": None})
    mem = parse_memory(system)
    pf = _list(system.get("pagefile"))
    total_swap, used_swap = sum(int(p.get("total_mb") or 0) for p in pf), sum(int(p.get("used_mb") or 0) for p in pf)
    load = round(sum(float(c.get("load") or 0) for c in cpus) / len(cpus), 1) if cpus else None
    batteries = [{"status": {1: "Discharging", 2: "Charging"}.get(int(b.get("status") or 0), "Full" if int(b.get("status") or 0) in (3, 6, 7, 8, 9) else "Unknown"),
                  "capacity_percent": b.get("charge")} for b in _list(system.get("battery"))]
    return {"model": info["model"], "level": info["level"], "logical_cores": info["logical_cores"], "physical_cores": info["physical_cores"],
            "packages": packages, "load": {"percent": load} if load is not None else None,
            "memory": {**mem, "used_mb": mem["total_mb"] - mem["available_mb"]} if mem["total_mb"] is not None else None,
            "swap": {"total_mb": total_swap, "used_mb": used_swap} if pf else None, "throttling": None,
            "battery": {"batteries": batteries, "ac_online": None, "on_battery": any(b["status"] == "Discharging" for b in batteries) or None} if batteries else None,
            "warnings": []}


# ── the host ──────────────────────────────────────────────────────────────────────────────────────────────────────
class WindowsHost:
    """Runs the PowerShell sections through the node's Executor and keeps each answer for `cache_seconds`."""

    def __init__(self, executor: Executor, cache_seconds: float = 5.0, clock: Callable[[], float] = time.monotonic,
                 feature_probe: Callable[[int], bool] | None = None, timeout: float = 25.0):
        self.executor, self.cache_seconds, self._clock, self.timeout = executor, cache_seconds, clock, timeout
        self._probe = feature_probe or kernel_feature_probe()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self.last_error: dict[str, str] = {}

    def section(self, name: str) -> Any:
        """The parsed JSON of one section, or None when PowerShell failed (the reason is in `last_error[name]`)."""
        with self._lock:
            hit = self._cache.get(name)
            if hit and self._clock() - hit[0] < self.cache_seconds:
                return hit[1]
        r = self.executor.run([*POWERSHELL, SCRIPTS[name]], timeout=self.timeout)
        data = None
        if r.ok and r.stdout.strip():
            try:
                data = json.loads(r.stdout.strip().lstrip("﻿"))
            except ValueError as e:
                self.last_error[name] = f"PowerShell answered something that is not JSON ({e})"
        else:
            self.last_error[name] = (r.stderr.strip() or f"powershell exit code {r.returncode}")[:300]
        if data is not None:
            self.last_error.pop(name, None)
        with self._lock:
            self._cache[name] = (self._clock(), data)
        return data

    # what the Linux readers give, in the same shapes
    def cpu_info(self) -> dict:
        return parse_cpu(self.section("system"), cpu_features(self._probe))

    def features_level(self) -> str:
        return cpu_level(cpu_features(self._probe))

    def inventory(self) -> dict:
        import platform
        import socket
        system = self.section("system")
        return {"hostname": socket.gethostname(), "os": platform.platform(), "kernel": platform.release(), "cpu": self.cpu_info(), "accelerators": [],
                "memory": parse_memory(system),
                "interfaces": [{k: i[k] for k in ("name", "mac", "state", "speed_mbps", "ipv6_enabled")} for i in parse_network(self.section("network"))],
                "uptime_seconds": uptime_seconds(system)}

    def identity(self) -> dict:
        interfaces = parse_network(self.section("network"))
        return {"interfaces": interfaces, "wake_paths": wake_paths(interfaces)}

    def cpu_status(self) -> dict:
        return parse_cpu_status(self.section("system"), self.cpu_info())

    def gpus(self) -> list[dict]:
        return parse_gpus(self.section("gpu"))

    def system_text(self) -> dict:
        return format_system(self.section("system"))

    def system_section(self) -> dict | None:
        return self.section("system")

    def processes_text(self) -> str:
        data = self.section("processes")
        return format_processes(data) if data is not None else "processes are not available"

    def ports_text(self) -> str:
        data = self.section("ports")
        return format_ports(data) if data is not None else "listening ports are not available"

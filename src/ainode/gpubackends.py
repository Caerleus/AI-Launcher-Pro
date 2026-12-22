"""One interface for the GPU backends: what `docker run` needs, how much memory a card has and how hot / busy it is.

A backend reads its hardware through the executor (rocm-smi, nvidia-smi) or from sysfs (vulkan, intel). A tool that is not installed
or a file that does not exist makes only the cards of that backend `available: false`, with the reason; it is never an error for the call.
Nothing is invented: a value the driver does not give is None.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import gpuid, hardware
from .config import NodeConfig
from .executor import Executor

GPU_LABEL = "ainode.gpus"           # set on nvidia containers: they hold no device files that show which cards they use
NVIDIA_QUERY = ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits"]
ROCM_QUERY = ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showtemp", "--showpower", "--showbus"]     # one call for memory, load, temperature, power and which card each row is
_EMPTY = {"total_mb": None, "used_mb": None, "temperature_c": None, "utilization_pct": None, "power_w": None, "temperatures_c": None}


def parse_nvidia_csv(text: str) -> dict[int, dict]:
    """`nvidia-smi --query-gpu=index,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits`
    -> {index: {total_mb, used_mb, temperature_c, utilization_pct, power_w}}. "[N/A]", "[Not Supported]" and "N/A" become None."""
    def num(v: str, integer: bool = True):
        v = v.strip()
        if not re.fullmatch(r"\d+(\.\d+)?", v):
            return None
        return int(float(v)) if integer else float(v)
    out: dict[int, dict] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6 or not parts[0].isdigit():
            continue
        out[int(parts[0])] = {"total_mb": num(parts[1]), "used_mb": num(parts[2]), "temperature_c": num(parts[3]),
                              "utilization_pct": num(parts[4]), "power_w": num(parts[5], integer=False)}
    return out


def _first_number(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def read_sysfs_gpu(sys_root: Path, devices: tuple[str, ...]) -> dict | None:
    """Memory, temperature, load and power of a card from /sys/class/drm/<device>/device, for the values the driver exposes (amdgpu does,
    others often do not). None when none of the devices has a sysfs entry; the value of anything missing is None."""
    for dev in gpuid.render_first(devices):
        base = Path(sys_root) / "class/drm" / Path(dev).name / "device"
        if not base.is_dir():
            continue
        total, used = _first_number(base / "mem_info_vram_total"), _first_number(base / "mem_info_vram_used")
        temp = next((v for p in sorted(base.glob("hwmon/hwmon*/temp1_input")) if (v := _first_number(p)) is not None), None)
        power = next((v for name in ("power1_average", "power1_input") for p in sorted(base.glob(f"hwmon/hwmon*/{name}"))
                      if (v := _first_number(p)) is not None), None)
        return {"total_mb": total // (1024 * 1024) if total is not None else None, "used_mb": used // (1024 * 1024) if used is not None else None,
                "temperature_c": round(temp / 1000, 1) if temp is not None else None, "utilization_pct": _first_number(base / "gpu_busy_percent"),
                "power_w": round(power / 1_000_000, 1) if power is not None else None}
    return None


class GpuBackend:
    name = ""

    def __init__(self, config: NodeConfig, executor: Executor, sys_root: Path | str = "/sys", host_root: Path | str = "/"):
        self.config, self.executor, self.sys_root = config, executor, Path(sys_root)
        self.host_root = Path(host_root)                  # where "/dev/kfd", "/etc/cdi/..." are looked for (a folder of its own in tests)

    # what `docker run` needs
    def docker_args(self, cards: tuple[str, ...]) -> list[str]:
        raise NotImplementedError

    def _device_args(self, devices: list[str]) -> list[str]:
        return [a for d in devices for a in ("--device", f"{d}:{d}")]

    # what the hardware says
    def read(self, cards: list[str]) -> dict[str, dict]:
        """{card: {available, reason?, total_mb, used_mb, temperature_c, utilization_pct, power_w}}"""
        raise NotImplementedError

    def memory(self, cards: list[str]) -> dict[str, dict | None]:
        return {c: ({"total_mb": r["total_mb"], "used_mb": r["used_mb"]} if r["available"] else None) for c, r in self.read(cards).items()}

    def metrics(self, cards: list[str]) -> dict[str, dict | None]:
        return {c: ({k: r[k] for k in ("temperature_c", "temperatures_c", "utilization_pct", "power_w")} if r["available"] else None) for c, r in self.read(cards).items()}

    # what `ainode doctor` says: (name, status, detail) with status ok | warn
    def doctor(self, cards: list[str]) -> list[tuple[str, str, str]]:
        raise NotImplementedError

    def _missing_devices(self, cards: list[str]) -> list[str]:
        return [d for c in cards for d in self.config.gpus.get(c, ()) if not self._exists(d)]

    def _exists(self, device: str) -> bool:
        return (self.host_root / device.lstrip("/")).exists()

    def _unavailable(self, cards: list[str], reason: str) -> dict[str, dict]:
        return {c: {"available": False, "reason": reason, **_EMPTY} for c in cards}


class RocmBackend(GpuBackend):
    name = "rocm"
    last_vram: dict | None = None            # the rocm-smi view of the last read, keyed by rocm-smi's GPU number (node_status's `vram`)
    last_result = None                       # the CommandResult of the last read (node_gpu shows its text)

    def docker_args(self, cards):
        args = self._device_args(["/dev/kfd"] + [d for c in cards for d in self.config.gpus[c]])
        # this line is proven on a real machine: it stays exactly as it was unless the owner asks for 'render' as well
        return [*args, "--group-add", "video", *(["--group-add", "render"] if self.config.rocm_render_group else [])]

    def read(self, cards):
        r = self.last_result = self.executor.run(ROCM_QUERY)
        if not r.ok:
            self.last_vram = None
            return self._unavailable(cards, "rocm-smi is not available")
        text = r.stdout + "\n" + r.stderr                       # the noise rocm-smi prints may be on either stream
        self.last_vram = hardware.parse_vram(text)
        table = hardware.parse_rocm_smi(text)
        rows = hardware.parse_rocm_bus(text)
        return {c: self._row(c, table, rows) for c in cards}

    def _row(self, card: str, table: dict[str, dict], rows: dict[str, str]) -> dict:
        """The row of one configured card, found by its PCI address: rocm-smi numbers the cards that are there, so with one taken out its numbers are not the ones of config.yaml."""
        if not rows:                                            # an older rocm-smi that gives no bus: its number is all there is
            number, name = card, f"GPU {card}"
        elif (address := gpuid.address_of(self.sys_root, self.config.gpus[card])) is None:
            return {"available": False, "reason": f"{', '.join(self.config.gpus[card])} matches no GPU of this machine", **_EMPTY}
        else:
            number, name = rows.get(address), address
        return {"available": True, **_EMPTY, **table[number]} if number in table else {"available": False, "reason": f"rocm-smi does not list {name}", **_EMPTY}

    def doctor(self, cards):
        checks = []
        missing = self._missing_devices(cards) + ([] if self._exists("/dev/kfd") else ["/dev/kfd"])
        checks.append(("gpu rocm devices", "warn" if missing else "ok",
                       f"not found: {', '.join(missing)}" if missing else f"device files present for GPU {', '.join(cards)}"))
        r = self.executor.run(ROCM_QUERY)
        checks.append(("gpu rocm-smi", "ok" if r.ok else "warn",
                       "runs" if r.ok else f"rocm-smi does not run ({r.stderr.strip() or 'not installed'}): memory of GPU {', '.join(cards)} will be unavailable"))
        return checks


class NvidiaBackend(GpuBackend):
    name = "nvidia"

    def docker_args(self, cards):
        indexes = [str(self.config.spec_for(c).index) for c in cards]
        if self.config.nvidia_mode == "cdi":
            args = [a for i in indexes for a in ("--device", f"nvidia.com/gpu={i}")]
        else:
            # docker reads --gpus as CSV: a list of indexes has to be quoted inside the value
            args = ["--gpus", f'"device={",".join(indexes)}"' if len(indexes) > 1 else f"device={indexes[0]}"]
        return [*args, "--label", f"{GPU_LABEL}={','.join(cards)}"]       # no /dev/dri, no --group-add

    def _query(self):
        r = self.executor.run(NVIDIA_QUERY)
        return (parse_nvidia_csv(r.stdout), None) if r.ok else (None, r.stderr.strip() or "nvidia-smi is not available")

    def read(self, cards):
        table, why = self._query()
        if table is None:
            return self._unavailable(cards, "nvidia-smi is not available" + (f" ({why})" if why != "nvidia-smi is not available" else ""))
        out = {}
        for c in cards:
            row = table.get(self.config.spec_for(c).index)
            out[c] = {"available": True, **_EMPTY, **row} if row else {"available": False, "reason": f"nvidia-smi does not list index {self.config.spec_for(c).index}", **_EMPTY}
        return out

    def doctor(self, cards):
        table, why = self._query()
        checks = [("gpu nvidia-smi", "ok" if table is not None else "warn",
                   "runs" if table is not None else f"nvidia-smi does not run ({why}): the NVIDIA driver is not installed or not loaded; memory will be unavailable")]
        if table is not None:
            absent = [str(self.config.spec_for(c).index) for c in cards if self.config.spec_for(c).index not in table]
            if absent:
                checks.append(("gpu nvidia index", "warn", f"nvidia-smi does not list index {', '.join(absent)}"))
        if self.config.nvidia_mode == "cdi":
            found = [p for p in ("/etc/cdi/nvidia.yaml", "/var/run/cdi/nvidia.yaml") if self._exists(p)]
            checks.append(("gpu nvidia cdi", "ok" if found else "warn",
                           f"CDI specification: {found[0]}" if found else "no CDI specification (/etc/cdi/nvidia.yaml): run `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` or use nvidia_mode: gpus"))
        else:
            r = self.executor.run(["docker", "info", "--format", "{{json .Runtimes}}"])
            has = r.ok and '"nvidia"' in r.stdout
            checks.append(("gpu nvidia toolkit", "ok" if has else "warn",
                           "docker lists the nvidia runtime" if has else "docker does not list an nvidia runtime: install nvidia-container-toolkit "
                           "(`nvidia-ctk runtime configure --runtime=docker`) or models cannot get the GPU" if r.ok else f"could not ask docker ({r.stderr.strip() or 'not available'})"))
        return checks


class CpuBackend(GpuBackend):
    """Models on the cpu: no device files, no groups, no GPU slot. The label lets the node find them again (they are not 'on' any GPU)."""
    name = "cpu"

    def docker_args(self, cards):
        return ["--label", f"{GPU_LABEL}=cpu"]

    def read(self, cards):
        return {}

    def doctor(self, cards):
        return []


class SysfsBackend(GpuBackend):
    """vulkan and intel: render nodes under /dev/dri, values from sysfs when the driver exposes them."""

    def __init__(self, name: str, *args, **kw):
        super().__init__(*args, **kw)
        self.name = name

    def docker_args(self, cards):
        # the render nodes belong to the 'render' group, the card nodes to 'video'
        return [*self._device_args([d for c in cards for d in self.config.gpus[c]]), "--group-add", "video", "--group-add", "render"]

    def read(self, cards):
        out = {}
        for c in cards:
            row = read_sysfs_gpu(self.sys_root, self.config.gpus[c])
            if row is None:
                out[c] = {"available": False, "reason": f"{', '.join(self.config.gpus[c])} not found in {self.sys_root}/class/drm", **_EMPTY}
            elif all(v is None for v in row.values()):
                out[c] = {"available": False, "reason": "the driver exposes no memory, temperature, load or power values in sysfs", **_EMPTY, **row}
            else:
                out[c] = {"available": True, **_EMPTY, **row}
        return out

    def doctor(self, cards):
        missing = self._missing_devices(cards)
        checks = [(f"gpu {self.name} devices", "warn" if missing else "ok",
                   f"not found: {', '.join(missing)}" if missing else f"device files present for GPU {', '.join(cards)}")]
        readable = [c for c, r in self.read(cards).items() if r["available"]]
        checks.append((f"gpu {self.name} readings", "ok" if len(readable) == len(cards) else "warn",
                       "values readable from sysfs" if len(readable) == len(cards) else
                       f"no sysfs values for GPU {', '.join(c for c in cards if c not in readable)}: node_status shows them as unavailable (loading models is not affected)"))
        return checks


def backend_for(name: str, config: NodeConfig, executor: Executor, sys_root: Path | str = "/sys", host_root: Path | str = "/") -> GpuBackend:
    if name == "rocm":
        return RocmBackend(config, executor, sys_root, host_root)
    if name == "nvidia":
        return NvidiaBackend(config, executor, sys_root, host_root)
    if name == "cpu":
        return CpuBackend(config, executor, sys_root, host_root)
    return SysfsBackend(name, config, executor, sys_root, host_root)


def backends_in_use(config: NodeConfig, executor: Executor, sys_root: Path | str = "/sys", host_root: Path | str = "/") -> list[tuple[GpuBackend, list[str]]]:
    """Each backend that has at least one configured card, with its cards in order."""
    groups: dict[str, list[str]] = {}
    for card in sorted(config.gpus, key=int):
        groups.setdefault(config.spec_for(card).backend, []).append(card)
    return [(backend_for(name, config, executor, sys_root, host_root), cards) for name, cards in groups.items()]

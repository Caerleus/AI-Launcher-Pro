"""The physical side of the storage, read only: which disks the machine has (model, size, SSD or spinning, bus), what sits on them (partitions, LVM volumes, swap),
which filesystems are not mounted, which disk holds Docker, and the SMART verdict where `smartctl` is installed and allowed. Everything comes from `lsblk -P`, /proc/swaps,
`docker info` and `smartctl -H`; a part whose tool is missing is `null` with a reason, never an error. Deletes, formats and mounts nothing.
"""
from __future__ import annotations

import os
import re
import shutil

LSBLK_ARGV = ["lsblk", "-P", "-b", "-e7", "-o", "NAME,TYPE,SIZE,MODEL,SERIAL,ROTA,TRAN,FSTYPE,MOUNTPOINT,PKNAME"]
_PAIR = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
NOT_A_FILESYSTEM = {"", "LVM2_member", "swap", "crypto_LUKS", "linux_raid_member", "zfs_member", "ceph_bluestore", "BitLocker"}
SWAP_WARN_PCT = 50.0
SMART_DEVICE = re.compile(r"/dev/(?:sd[a-z]+|nvme\d+n\d+|vd[a-z]+|hd[a-z]+)")


def smartctl_path() -> str:
    """The real path of smartctl, the one a sudoers line must name (sudo matches the exact path)."""
    return os.path.realpath(shutil.which("smartctl") or "/usr/sbin/smartctl")


def parse_lsblk(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        row = {k: v.replace('\\"', '"').strip() for k, v in _PAIR.findall(line)}
        if row.get("NAME"):
            rows.append(row)
    return rows


def _num(value: str) -> int | None:
    return int(value) if value.isdigit() else None


def lvm_names(mapper_name: str) -> tuple[str, str] | None:
    """`ubuntu--vg-models` -> ('ubuntu-vg', 'models'): in /dev/mapper names a doubled hyphen is one hyphen of the name, a single one separates volume group and volume."""
    parts = re.split(r"(?<!-)-(?!-)", mapper_name)
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0].replace("--", "-"), parts[1].replace("--", "-")


def build(rows: list[dict]) -> dict:
    """disks (with their partitions), volume_groups (from the logical volumes lsblk shows, which needs no root), unmounted filesystems."""
    by_name = {r["NAME"]: r for r in rows}

    def disk_of(name: str) -> str | None:
        seen = set()
        while name in by_name and name not in seen:
            seen.add(name)
            row = by_name[name]
            if row.get("TYPE") == "disk":
                return name
            name = row.get("PKNAME", "")
        return None

    disks: dict[str, dict] = {}
    for r in rows:
        if r.get("TYPE") == "disk":
            disks[r["NAME"]] = {"name": r["NAME"], "model": r.get("MODEL") or None, "serial": r.get("SERIAL") or None, "bytes": _num(r.get("SIZE", "")),
                                "kind": "nvme" if r.get("TRAN") == "nvme" else ("ssd" if r.get("ROTA") == "0" else "hdd"), "bus": r.get("TRAN") or None, "partitions": []}
    vgs: dict[str, dict] = {}
    unmounted = []
    for r in rows:
        kind, name = r.get("TYPE"), r["NAME"]
        if kind == "part" and (d := disk_of(name)) in disks:
            disks[d]["partitions"].append({"name": name, "bytes": _num(r.get("SIZE", "")), "fstype": r.get("FSTYPE") or None, "mountpoint": r.get("MOUNTPOINT") or None})
        if kind == "lvm" and (names := lvm_names(name)):
            vg, lv = names
            entry = vgs.setdefault(vg, {"name": vg, "disks": [], "volumes": []})
            if (d := disk_of(name)) and d not in entry["disks"]:
                entry["disks"].append(d)
            entry["volumes"].append({"name": lv, "bytes": _num(r.get("SIZE", "")), "fstype": r.get("FSTYPE") or None, "mountpoint": r.get("MOUNTPOINT") or None})
        if kind in ("part", "lvm", "disk") and r.get("FSTYPE", "") not in NOT_A_FILESYSTEM and not r.get("MOUNTPOINT"):
            if not (kind == "disk" and any(x.get("PKNAME") == name for x in rows)):         # a disk whose partitions carry the filesystems is not itself one
                unmounted.append({"name": name, "fstype": r["FSTYPE"], "bytes": _num(r.get("SIZE", ""))})
    return {"disks": list(disks.values()), "volume_groups": list(vgs.values()), "unmounted_filesystems": unmounted,
            "_disk_of_mount": {r["MOUNTPOINT"]: disk_of(r["NAME"]) for r in rows if r.get("MOUNTPOINT")}, "_kind": {n: d["kind"] for n, d in disks.items()}}


def disk_under(path: str, disk_of_mount: dict[str, str | None]) -> str | None:
    """The disk that holds `path`: the one under the longest mount point that is a parent of it."""
    best = None
    for mount in disk_of_mount:
        if path == mount or path.startswith(mount.rstrip("/") + "/") or mount == "/":
            if best is None or len(mount) > len(best):
                best = mount
    return disk_of_mount.get(best) if best else None


def parse_swaps(text: str) -> list[dict]:
    """/proc/swaps: Filename Type Size Used Priority, sizes in KiB."""
    out = []
    for line in text.splitlines()[1:]:
        p = line.split()
        if len(p) >= 5 and p[2].isdigit() and p[3].isdigit():
            size, used = int(p[2]) * 1024, int(p[3]) * 1024
            out.append({"path": p[0], "type": p[1], "bytes": size, "used_bytes": used, "used_pct": round(100 * used / size, 1) if size else 0.0, "priority": p[4]})
    return out


def parse_smart(text: str) -> str | None:
    """`smartctl -H`: 'passed' or 'failed' (the line 'SMART overall-health self-assessment test result: PASSED' for ATA, 'SMART Health Status: OK' for SCSI/NVMe); None if neither is there."""
    m = re.search(r"overall-health self-assessment test result:\s*(\w+)|SMART Health Status:\s*(\w+)", text)
    if not m:
        return None
    word = (m.group(1) or m.group(2)).upper()
    return "passed" if word in ("PASSED", "OK") else "failed"


def warnings(report: dict) -> list[str]:
    out = []
    for d in report.get("disks") or []:
        if d.get("smart") == "failed":
            out.append(f"{d['name']} ({d.get('model') or 'disk'}): the SMART check says it is failing: back up what is on it")
    for f in report.get("unmounted_filesystems") or []:
        out.append(f"{f['name']} has a {f['fstype']} filesystem that is not mounted")
    for s in report.get("swap") or []:
        if s["used_pct"] >= SWAP_WARN_PCT:
            out.append(f"swap {s['path']} is {s['used_pct']:g}% used: the machine is short of memory")
    docker = report.get("docker") or {}
    if docker.get("disk_kind") == "hdd":
        out.append(f"Docker's folder {docker.get('root')} is on a spinning disk ({docker.get('disk')}): images and containers will be slow")
    return out

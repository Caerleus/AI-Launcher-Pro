"""Who this node is on the network: every interface with its MAC, IPv4 addresses, broadcast address and (best effort) wake-on-LAN state.

Wake-on-LAN state comes from sysfs, which needs no root: `/sys/class/net/<if>/device/power/wakeup` exists when the device can wake the
system and says `enabled` or `disabled`. (`ethtool <if>` shows the card's own "Wake-on" setting but needs root, so the node does not use it.)
This is therefore a best-effort hint about the kernel's flag, not proof that the card, the BIOS/UEFI and the power supply will really wake
the machine: the real test is to send a packet from another machine on the LAN.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import struct
from pathlib import Path

from .executor import Executor

try:                                                           # Linux ioctl; absent on Windows (the fallback then returns nothing)
    import fcntl
except ImportError:                                            # pragma: no cover - Windows
    fcntl = None

_SIOCGIFADDR, _SIOCGIFBRDADDR, _SIOCGIFNETMASK = 0x8915, 0x8919, 0x891B


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _ipv4_from_ip_command(executor: Executor) -> dict[str, list[dict]] | None:
    """`ip -j -4 addr show` (iproute2): address, prefix length and broadcast of every IPv4 address. None when it is not available."""
    r = executor.run(["ip", "-j", "-4", "addr", "show"])
    if not r.ok:
        return None
    try:
        rows = json.loads(r.stdout)
    except ValueError:
        return None
    found: dict[str, list[dict]] = {}
    for row in rows:
        for info in row.get("addr_info", []):
            if info.get("family") != "inet" or "local" not in info:
                continue
            entry = {"address": info["local"], "prefix": info.get("prefixlen"),
                     # iproute2 marks an address handed out by DHCP as `dynamic`: it may be different after the next lease
                     "dynamic": bool(info.get("dynamic"))}
            entry["broadcast"] = info.get("broadcast") or _derived_broadcast(info["local"], info.get("prefixlen"))
            found.setdefault(row.get("ifname"), []).append(entry)
    return found


def _derived_broadcast(address: str, prefix: int | None) -> str | None:
    try:
        net = ipaddress.ip_interface(f"{address}/{prefix}").network
    except (ValueError, TypeError):
        return None
    return str(net.broadcast_address) if net.prefixlen < 31 else None


def _ipv4_from_ioctl(names: list[str]) -> dict[str, list[dict]]:
    """Fallback without any command: the primary IPv4 address of each interface (Linux ioctl)."""
    found: dict[str, list[dict]] = {}
    if fcntl is None:                                          # Windows: the Windows reader supplies the addresses instead
        return found
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    except OSError:
        return found
    with sock:
        def query(request: int, name: str) -> str | None:
            try:
                data = fcntl.ioctl(sock.fileno(), request, struct.pack("256s", name.encode()[:15]))
            except OSError:
                return None
            return socket.inet_ntoa(data[20:24])

        for name in names:
            address, mask = query(_SIOCGIFADDR, name), query(_SIOCGIFNETMASK, name)
            if not address:
                continue
            prefix = ipaddress.ip_network(f"0.0.0.0/{mask}").prefixlen if mask else None
            broadcast = query(_SIOCGIFBRDADDR, name)
            found[name] = [{"address": address, "prefix": prefix, "dynamic": None,        # (the ioctl does not say whether DHCP gave it)
                            "broadcast": broadcast if broadcast and broadcast != "0.0.0.0" else _derived_broadcast(address, prefix)}]
    return found


def _wol(sys: Path, name: str) -> dict:
    device = sys / "class" / "net" / name / "device"
    if not device.exists():
        return {"supported": False, "enabled": False, "source": "sysfs", "note": "virtual interface: no wake-on-LAN"}
    flag = _read(device / "power" / "wakeup")
    if flag is None:
        return {"supported": False, "enabled": False, "source": "sysfs",
                "note": "the kernel does not report this device as able to wake the system (driver or hardware without wake-on-LAN)"}
    return {"supported": True, "enabled": flag == "enabled", "source": "sysfs"}


def _medium(sys: Path, name: str) -> str:
    """wired | wireless | modem | virtual | other. A cellular modem (wwan0, wwp0s...) looks wired to sysfs (type 1, a device behind it) but is not."""
    d = sys / "class" / "net" / name
    if not (d / "device").exists():
        return "virtual"
    if (d / "wireless").exists() or (d / "phy80211").exists():
        return "wireless"
    if name.startswith("ww"):
        return "modem"
    return "wired" if _read(d / "type") == "1" else "other"


def _wake(medium: str, wol: dict) -> dict:
    """Can this interface wake THIS machine with a magic packet? Only a wired one whose device the kernel says can wake the system.
    `g` (magic packet) in ethtool's `Supports Wake-on` can only be read as root, so it is not claimed here: the `wol_enable` recipe checks it."""
    if medium != "wired":
        why = {"wireless": "wifi is not a wake path (Wake-on-WLAN is not supported by this node)", "modem": "a cellular modem cannot wake the machine",
               "virtual": "a virtual interface cannot wake the machine"}.get(medium, "not a wired Ethernet interface")
        return {"can_wake_node": False, "reason": why}
    if not wol["supported"]:
        return {"can_wake_node": False, "reason": wol.get("note", "the kernel does not report this device as able to wake the system")}
    return {"can_wake_node": True, "wake_on_lan_enabled": wol["enabled"],
            "reason": "wired, and the kernel says the device can wake the system" + ("" if wol["enabled"] else " (not enabled yet: see the wol_enable recipe or `ethtool -s <if> wol g`)")
                      + "; that it wakes on a magic packet (`g`) can only be read as root (`sudo ethtool <if>`, or the wol_enable plan)"}


def collect(executor: Executor, sys: Path = Path("/sys")) -> dict:
    base = sys / "class" / "net"
    names = sorted(p.name for p in base.iterdir() if p.name != "lo") if base.is_dir() else []
    ipv4 = _ipv4_from_ip_command(executor)
    if ipv4 is None:
        ipv4 = _ipv4_from_ioctl(names)
    interfaces = []
    for name in names:
        wol, medium = _wol(sys, name), _medium(sys, name)
        interfaces.append({"name": name, "mac": _read(base / name / "address"), "state": _read(base / name / "operstate"),
                           "kind": "physical" if (base / name / "device").exists() else "virtual", "medium": medium,
                           "ipv4": ipv4.get(name, []), "wol": wol, "wake": _wake(medium, wol)})
    # the only MACs a peer may use to wake this node: never a wifi, modem or virtual interface
    wake = [{"interface": i["name"], "mac": i["mac"], "broadcast": [e["broadcast"] for e in i["ipv4"] if e.get("broadcast")],
             "wake_on_lan_enabled": i["wake"]["wake_on_lan_enabled"]} for i in interfaces if i["wake"]["can_wake_node"]]
    return {"interfaces": interfaces, "wake_paths": wake}


def local_networks(interfaces: list[dict]) -> list[ipaddress.IPv4Network]:
    """The IPv4 networks this machine is directly connected to."""
    nets = []
    for iface in interfaces:
        for entry in iface["ipv4"]:
            try:
                nets.append(ipaddress.ip_interface(f"{entry['address']}/{entry['prefix']}").network)
            except (ValueError, TypeError):
                continue
    return nets

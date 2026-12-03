"""Which GPU family (gfx906, gfx1030 ...) each configured card is, read from the kernel, and how much video memory it has.

An engine built for one family cannot run on another, so before a model is loaded the node compares the cards it was asked to use with what the image's engine was built for
(`engines.scan`). The kernel's compute driver lists every AMD card in `/sys/class/kfd/kfd/topology/nodes/<n>/properties` with `gfx_target_version` (90006 = gfx906) and
`location_id` (the PCI bus, device and function), which is how a card is matched to its PCI address and so to its `/dev/dri` nodes in config.yaml. No tool is run and root is not needed.
Cards that are not AMD, or machines without the compute driver, simply have no family here (None): the check then says it could not tell, it never guesses.
"""
from __future__ import annotations

import os
from pathlib import Path


def gfx_name(version: int) -> str | None:
    """90006 -> gfx906, 90010 -> gfx90a, 100300 -> gfx1030, 110000 -> gfx1100 (major, minor and step; the last two in hex). 0 or less means no GPU."""
    if not isinstance(version, int) or version <= 0:
        return None
    return f"gfx{version // 10000}{(version // 100) % 100:x}{version % 100:x}"


def _properties(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition(" ")
            if key in ("gfx_target_version", "location_id", "domain"):
                try:
                    out[key] = int(value.strip())
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def families_by_pci(sys: Path = Path("/sys")) -> dict[str, str]:
    """{pci address: gfx family} for every GPU the compute driver lists."""
    found: dict[str, str] = {}
    base = Path(sys) / "class/kfd/kfd/topology/nodes"
    try:
        nodes = sorted(base.iterdir())
    except OSError:
        return found
    for node in nodes:
        p = _properties(node / "properties")
        name = gfx_name(p.get("gfx_target_version", 0))
        if name and "location_id" in p:
            loc = p["location_id"]
            found[f"{p.get('domain', 0):04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7}"] = name
    return found


def pci_of_node(node: str, sys: Path = Path("/sys")) -> str | None:
    """The PCI address behind a /dev/dri node such as /dev/dri/renderD129, or None."""
    device = Path(sys) / "class/drm" / os.path.basename(node) / "device"
    try:
        return os.path.basename(os.path.realpath(device)) if device.exists() else None
    except OSError:
        return None


def cards(gpus: dict[str, tuple[str, ...]], sys: Path = Path("/sys")) -> dict[str, dict]:
    """{card key: {"pci": address|None, "family": gfx|None, "vram_bytes": int|None}} for the cards of config.yaml (`gpus`)."""
    families = families_by_pci(sys)
    out = {}
    for key, nodes in gpus.items():
        pci = next((a for a in (pci_of_node(n, sys) for n in nodes) if a), None)
        out[key] = {"pci": pci, "family": families.get(pci) if pci else None, "vram_bytes": vram_total(pci, sys) if pci else None}
    return out


def vram_total(pci: str, sys: Path = Path("/sys")) -> int | None:
    try:
        return int((Path(sys) / "bus/pci/devices" / pci / "mem_info_vram_total").read_text().strip())
    except (OSError, ValueError):
        return None

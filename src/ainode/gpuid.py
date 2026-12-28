"""Which card is which: the one place that turns a /dev/dri node into a PCI address, a PCI address into a card's own serial (`unique_id`), and says where its slot link is.

A card has several names and most of them move. `cardN` is renumbered by the kernel (a boot framebuffer that takes card0 for a moment is enough), rocm-smi and HIP count the cards that
are there today, and a PCI address belongs to the slot, not to the card. So: a configured card is found by its render node first, a tool's row is matched by PCI address, never by its
index, and what must follow a card when it changes slot is kept under its `unique_id`. Reads /sys only.
"""
from __future__ import annotations

import re
from pathlib import Path

PCI_ADDRESS = re.compile(r"(?:[0-9a-f]{4}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
PCI_BRIDGE_CLASS = "0x0604"


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def normalise(text: str) -> str | None:
    """`43:00.0`, `0000:43:00.0` and `0000:43:00.0` in capitals are one address; None for anything else."""
    t = str(text).strip().lower()
    if not PCI_ADDRESS.fullmatch(t):
        return None
    return t if t.count(":") == 2 else f"0000:{t}"


def render_first(devices) -> list[str]:
    """The device files of one configured card, the render node before the others: it keeps its number when the kernel renumbers the `cardN` nodes."""
    return sorted(devices, key=lambda d: not Path(d).name.startswith("renderD"))


def identifying_nodes(devices) -> list[str]:
    """The device files that say which card this is: its render nodes, or everything it lists when it has none."""
    return [d for d in devices if Path(d).name.startswith("renderD")] or list(devices)


def device_address(device: Path) -> str | None:
    """The PCI address of a sysfs `device` folder: what the kernel says in `uevent`, else the name of the folder it points at."""
    m = re.search(r"^PCI_SLOT_NAME=(\S+)$", _read(device / "uevent") or "", re.M)
    if m:
        return normalise(m.group(1))
    try:
        return normalise(device.resolve().name)
    except OSError:
        return None


def address_of(sys: Path, devices) -> str | None:
    """The PCI address behind the device files of a configured card (`/dev/dri/renderD128` -> `0000:0b:00.0`), or None when they match no card of this machine."""
    for name in (Path(d).name for d in render_first(devices)):
        if name.startswith(("card", "renderD")) and (found := device_address(Path(sys) / "class" / "drm" / name / "device")):
            return found
    return None


def unique_id(sys: Path, address: str) -> str | None:
    """The card's own serial, the same in every slot (amdgpu gives it for the bigger cards); None when the driver does not."""
    text = _read(Path(sys) / "bus" / "pci" / "devices" / address / "unique_id")
    return text if text and re.fullmatch(r"[0-9a-fA-F]{8,32}", text) and int(text, 16) else None


_UNREAD: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {}


def unread_addresses(sys: Path, wanted: tuple[str, ...]) -> frozenset[str]:
    """The PCI addresses of the cards named in `gpu_no_read` (a `unique_id`, the same in every slot, or a PCI address). Looking for a `unique_id` reads that one file of each display
    device (a number the driver keeps in memory): once every card is found the answer is kept, and nothing of them is read again."""
    if not wanted:
        return frozenset()
    key = (str(sys), tuple(wanted))
    if key in _UNREAD:
        return _UNREAD[key]
    ids = {w.lower() for w in wanted if normalise(w) is None}
    found = {normalise(w) for w in wanted} - {None}
    named = set()
    try:
        folders = sorted((Path(sys) / "bus/pci/devices").iterdir()) if ids else []
    except OSError:
        folders = []
    for d in folders:
        if (_read(d / "class") or "").startswith("0x03") and (uid := unique_id(sys, d.name)) and uid.lower() in ids:
            found.add(d.name)
            named.add(uid.lower())
    if named == ids:
        _UNREAD[key] = frozenset(found)
    return frozenset(found)


def slot_link(base: Path) -> tuple[Path, Path | None]:
    """(the device whose link is the one in the slot, the port it is plugged into or None). Some cards carry a PCIe switch of their own: the GPU's link is then the one inside the card,
    always at full speed, and the slot link is that of the card's outermost bridge (same vendor as the GPU)."""
    card = base.resolve()
    vendor, up = _read(card / "vendor"), card.parent
    while vendor and _read(up / "vendor") == vendor and (_read(up / "class") or "").startswith(PCI_BRIDGE_CLASS):
        card, up = up, up.parent
    return card, up if (up / "vendor").exists() else None

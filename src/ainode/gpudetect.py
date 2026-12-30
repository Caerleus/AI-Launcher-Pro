"""Find the GPUs of this machine: every /dev/dri/renderD* with its PCI vendor and device (sysfs), and which backend would drive it.

Detection only. Nothing is enabled: the person looks at `ainode gpus` (or `node_info`, or `ainode doctor`) and pastes the `gpus:` block into config.yaml.
Whether the engine can really use a card is NOT known from sysfs: `usable` is false only for cards known not to work (a short list, below) and
otherwise null ("not tested: the engine decides when a model is loaded"). Integrated GPUs are included.
"""
from __future__ import annotations

import re
from pathlib import Path

from .gpuid import device_address, unique_id

VENDORS = {"1002": "AMD", "8086": "Intel", "10de": "NVIDIA"}
# vendor -> the backends that can drive it, best first (see docs/architecture.md, "GPU backends")
BACKENDS = {"1002": ("rocm", "vulkan"), "8086": ("vulkan", "intel"), "10de": ("nvidia", "vulkan")}
# (vendor, device) -> why the engine cannot use it. Only cards seen failing on a real machine go here.
KNOWN_UNUSABLE = {
    ("8086", "0416"): "Intel HD Graphics 4600 (Haswell): llama.cpp's Vulkan backend finds it and rejects it (\"does not support 16-bit storage\"); "
                      "seen on the first laptop install. Run the models on the cpu.",
}


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _hex4(text: str | None) -> str | None:
    if text is None:
        return None
    m = re.fullmatch(r"(?:0x)?([0-9a-fA-F]{1,4})", text.strip())
    return m.group(1).lower().zfill(4) if m else None


def detect(sys: Path = Path("/sys"), dev: Path = Path("/dev")) -> list[dict]:
    """One entry per render node, in the order of the nodes. Fields: render_node, card_node, pci_address, vendor_id, device_id, vendor, driver,
    integrated (true only for an Intel GPU at 00:02.0, where Intel puts it; otherwise null = unknown), backends, suggested_backend, usable, reason."""
    drm = Path(sys) / "class" / "drm"
    try:
        entries = sorted(drm.iterdir())
    except OSError:
        return []
    cards: dict[str, str] = {}                                  # PCI address -> card node
    for p in entries:
        if re.fullmatch(r"card\d+", p.name) and (addr := device_address(p / "device")):
            cards.setdefault(addr, f"/dev/dri/{p.name}")
    has_kfd = (Path(dev) / "kfd").exists()
    out = []
    for p in entries:
        if not re.fullmatch(r"renderD\d+", p.name):
            continue
        device = p / "device"
        vendor, did = _hex4(_read(device / "vendor")), _hex4(_read(device / "device"))
        if vendor is None or did is None:
            continue
        addr = device_address(device)
        try:
            driver = (device / "driver").resolve().name if (device / "driver").exists() else None
        except OSError:
            driver = None
        backends = list(BACKENDS.get(vendor, ()))
        if vendor == "1002" and not has_kfd:                    # no ROCm host driver (or a card ROCm does not support, like Polaris): Vulkan is the way
            backends = ["vulkan", "rocm"]
        reason = KNOWN_UNUSABLE.get((vendor, did))
        out.append({"render_node": f"/dev/dri/{p.name}", "card_node": cards.get(addr) if addr else None, "pci_address": addr,
                    "vendor_id": vendor, "device_id": did, "vendor": VENDORS.get(vendor, "unknown vendor"), "driver": driver,
                    "integrated": True if (vendor == "8086" and addr and addr.endswith(":00:02.0")) else None,
                    "backends": backends, "suggested_backend": backends[0] if backends else None,
                    "usable": False if reason else None, "reason": reason or "not tested: the engine decides when a model is loaded"})
    return out


def with_serials(found: list[dict], sys: Path = Path("/sys")) -> list[dict]:
    """`detect`'s cards with `unique_id`, the card's own serial (None when the driver gives none): asked only when the hardware is written into config.yaml."""
    return [{**g, "unique_id": unique_id(sys, g["pci_address"]) if g["pci_address"] else None} for g in found]


def configured_nodes(gpus: dict[str, tuple[str, ...]]) -> set[str]:
    return {d for devices in gpus.values() for d in devices}


def gpus_block(found: list[dict]) -> str:
    """A `gpus:` block ready to paste into config.yaml. Cards that are known not to work, and vendors with no backend, are listed as comments."""
    lines, number, notes = ["gpus:"], 0, []
    nvidia = sorted((g for g in found if g["vendor_id"] == "10de" and g["usable"] is not False), key=lambda g: g["pci_address"] or "")
    order = {g["render_node"]: i for i, g in enumerate(nvidia)}               # nvidia-smi numbers cards by PCI bus address (its default order)
    for g in found:
        label = f"{g['vendor']} {g['vendor_id']}:{g['device_id']} at {g['pci_address'] or '?'}"
        if g["usable"] is False:
            notes.append(f"#   {g['render_node']}  {label}: NOT USABLE: {g['reason']}")
            continue
        if g["suggested_backend"] is None:
            notes.append(f"#   {g['render_node']}  {label}: no backend known for this vendor, left out")
            continue
        backend = g["suggested_backend"]
        if backend == "nvidia":
            entry = f'{{backend: nvidia, index: {order[g["render_node"]]}}}'
        elif backend == "rocm":
            devices = ", ".join([*([g["card_node"]] if g["card_node"] else []), g["render_node"]])
            entry = f"{{backend: rocm, devices: [{devices}]}}"
        else:
            entry = f"{{backend: {backend}, devices: [{g['render_node']}]}}"
        others = [b for b in g["backends"] if b != backend]
        lines.append(f'  "{number}": {entry}      # {label}' + (f"; could also be {', '.join(others)}" if others else ""))
        number += 1
    if number == 0:
        lines = ["# no GPU that the node could use was found: it can still run models on the cpu (preset gpu: \"cpu\")"]
    if notes:
        lines += ["# seen but not used:", *notes]
    return "\n".join(lines) + "\n"

"""Writes the GPUs this machine has into config.yaml: `ainode hardware --write`, the installer, and the page's Update hardware button.

Only the block between the two marker lines is ours, and a top-level `gpus:` written by hand outside it is replaced (the backup keeps it).
A card that a preset already uses keeps its number, so a preset never moves to another card; a new card gets the next free number.
A card is known by its serial (`unique_id`), written here the first time: the kernel gives the device files new numbers when a card is taken out.
A configured card that is not on this machine is never removed: it is marked `installed: false`, so its number stays reserved for the presets and profiles that name it
and nothing tries to use it; the mark goes away by itself when the card is back. The CPU is not written: `cpu_threads` left out already
means physical cores - 1 at every start. A backup of config.yaml is kept, and the new file is checked with the config loader before it replaces the old one.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import ConfigError, load_config

BEGIN = "# BEGIN hardware (written by `ainode hardware`: the block is replaced at each run; the rest of this file is yours)"
END = "# END hardware"


@dataclass
class Update:
    changed: bool
    added: list[str] = field(default_factory=list)      # new card numbers and what they are
    updated: list[str] = field(default_factory=list)    # configured cards whose device files moved (the kernel renumbers them when a card is moved or removed) or whose serial was written
    kept: list[str] = field(default_factory=list)       # configured cards found on this machine, unchanged
    missing: list[str] = field(default_factory=list)    # configured cards not found here: marked `installed: false`, never removed
    marked: list[str] = field(default_factory=list)     # the cards whose `installed` mark changed in this run
    notes: list[str] = field(default_factory=list)      # cards seen but not used, and why
    backup: Path | None = None


def _devices(entry) -> list[str]:
    if isinstance(entry, list):
        return [str(d) for d in entry]
    if isinstance(entry, dict):
        return [str(d) for d in (entry.get("devices") or [])]
    return []


def _nvidia_index(entry):
    if isinstance(entry, dict) and entry.get("backend") == "nvidia":
        return entry.get("index")
    return None


_CARD = re.compile(r"/dev/dri/card\d+")
_RENDER = re.compile(r"/dev/dri/renderD\d+")


def _serial(entry) -> str | None:
    return str(entry["unique_id"]).lower() if isinstance(entry, dict) and entry.get("unique_id") else None


def _mark(entry, present: bool):
    """The entry with `installed: false` when the card is not here, without it when it is."""
    if present:
        return {k: v for k, v in entry.items() if k != "installed"} if isinstance(entry, dict) else entry
    return {**(entry if isinstance(entry, dict) else {"backend": "rocm", "devices": list(entry)}), "installed": False}


def _placed(entry, card: dict):
    """The entry with the device files `card` has now, and its serial. An entry that names no card node stays without one; an entry that is right comes back as it is."""
    devices, now, render = _devices(entry), card["card_node"], card["render_node"]
    nodes = [d for d in devices if _CARD.fullmatch(d)]
    if render not in devices or (now and nodes and nodes != [now]):
        others = [d for d in devices if d != render and not _CARD.fullmatch(d) and (render in devices or not _RENDER.fullmatch(d))]
        devices = [*([now] if now and nodes else []), render, *others]
        entry = devices if isinstance(entry, list) else {**entry, "devices": devices}
    serial = card.get("unique_id")
    if serial and serial.lower() != _serial(entry):
        entry = {**(entry if isinstance(entry, dict) else {"backend": "rocm", "devices": list(entry)}), "unique_id": serial}
    return entry


def _changes(before, after) -> str:
    """What `_placed` changed, in words."""
    was, now, old, new = _devices(before), _devices(after), _serial(before), _serial(after)
    moved = [f"{', '.join(d for d in was if d not in now)} -> {', '.join(d for d in now if d not in was)}"] if was != now else []
    return ", ".join(moved + ([f"serial {new}" + (f" in the place of {old}" if old else "")] if old != new else []))


def _match(gpus: dict, cards: list[dict]) -> dict[str, dict]:
    """Which configured card each card found is: {number: card}. The serial decides, because the kernel numbers the device files again when a card is taken out. What no serial settles goes
    by the render node: an entry written before serials were, a driver that gives none, or another card put in the place of one that is gone (it takes over its number)."""
    matched: dict[str, dict] = {}
    left = []
    for card in cards:
        serial = (card.get("unique_id") or "").lower()
        key = next((k for k, e in gpus.items() if serial and k not in matched and _serial(e) == serial), None)
        if key is None:
            left.append(card)
        else:
            matched[key] = card
    for card in left:
        key = next((k for k, e in gpus.items() if k not in matched and card["render_node"] in _devices(e)), None)
        if key is not None:
            matched[key] = card
    return matched


def plan(raw_gpus, found: list[dict]) -> tuple[dict, Update]:
    """The new `gpus` mapping (card number -> entry) and what changed. Pure: it reads nothing and writes nothing."""
    gpus = {str(k): v for k, v in (raw_gpus or {}).items()}
    result = Update(changed=False)
    known_nvidia = {i for i in (_nvidia_index(e) for e in gpus.values()) if i is not None}
    next_key = max((int(k) for k in gpus if k.isdigit()), default=-1) + 1

    nvidia = sorted((g for g in found if g["usable"] is not False and g["suggested_backend"] == "nvidia"), key=lambda g: g["pci_address"] or "")
    order = {g["render_node"]: i for i, g in enumerate(nvidia)}     # nvidia-smi numbers cards by PCI address
    matched = _match(gpus, [g for g in found if g["usable"] is not False and g["suggested_backend"] not in (None, "nvidia")])
    number_of = {g["render_node"]: k for k, g in matched.items()}
    here: set[str] = set()                                          # every nvidia index and card node found now
    for g in found:
        label = f"{g['vendor']} {g['vendor_id']}:{g['device_id']} at {g['pci_address'] or '?'}"
        if g["usable"] is False:
            result.notes.append(f"{g['render_node']}  {label}: NOT USABLE: {g['reason']}")
            continue
        backend = g["suggested_backend"]
        if backend is None:
            result.notes.append(f"{g['render_node']}  {label}: no backend known for this vendor, left out")
            continue
        if backend == "nvidia":
            index = order[g["render_node"]]
            here.add(f"nvidia:{index}")
            if index in known_nvidia:
                result.kept.append(f"nvidia card {index} ({label})")
                continue
            gpus[str(next_key)] = {"backend": "nvidia", "index": index}
            result.added.append(f"{next_key}: nvidia card {index} ({label})")
        else:
            here.update([g["card_node"]] if g["card_node"] else [])
            if (key := number_of.get(g["render_node"])) is not None:
                before, gpus[key] = gpus[key], _placed(gpus[key], g)
                if gpus[key] == before:
                    result.kept.append(f"{g['render_node']} ({label})")
                else:
                    result.updated.append(f"{key}: {_changes(before, gpus[key])} (render node {g['render_node']})")
                continue
            gpus[str(next_key)] = {"backend": backend, "devices": [*([g["card_node"]] if g["card_node"] else []), g["render_node"]], **({"unique_id": g["unique_id"]} if g.get("unique_id") else {})}
            matched[str(next_key)] = g
            result.added.append(f"{next_key}: {backend} card {label}")
        next_key += 1

    for key, entry in list(gpus.items()):
        index = _nvidia_index(entry)
        present = f"nvidia:{index}" in here if index is not None else key in matched or (
            _serial(entry) is None and not any(_RENDER.fullmatch(d) for d in _devices(entry)) and any(d in here for d in _devices(entry)))       # an entry with a card node only
        marked = _mark(entry, present)
        if marked != entry and not (present and entry.get("installed") is True):
            gpus[key] = marked
            result.marked.append(f"{key}: {'back' if present else 'not installed'}")
        if not present:
            result.missing.append(f"{key}: {', '.join(_devices(entry)) or 'nvidia card ' + str(index)}")
    result.changed = bool(result.added or result.updated or result.marked)
    return gpus, result


def _flow(entry) -> str:
    if isinstance(entry, list):
        return "[" + ", ".join(entry) + "]"
    off = f', unique_id: "{entry["unique_id"]}"' if entry.get("unique_id") else ""          # in quotes: a serial of digits only is not a number
    off += ", installed: false" if entry.get("installed") is False else ""
    if _nvidia_index(entry) is not None:
        return f"{{backend: nvidia, index: {entry['index']}{off}}}"
    return f"{{backend: {entry['backend']}, devices: [{', '.join(entry['devices'])}]{off}}}"


def render_block(gpus: dict, notes: list[str]) -> str:
    lines = [BEGIN]
    if gpus:
        lines.append("gpus:")
        lines += [f'  "{key}": {_flow(gpus[key])}' for key in sorted(gpus, key=int)]
    else:
        lines.append("gpus: {}")
    if notes:
        lines += ["# seen but not used:", *[f"#   {n}" for n in notes]]
    lines.append(END)
    return "\n".join(lines) + "\n"


def replace_block(text: str, block: str) -> str:
    """The file with the old block and any hand-written top-level `gpus:` removed, and the new block at the end."""
    kept, inside = [], False
    for line in text.splitlines(keepends=True):
        s = line.rstrip("\r\n")
        if s == BEGIN:
            inside = True
            continue
        if inside:
            if s == END:
                inside = False
            continue
        kept.append(line)
    out, in_gpus = [], False
    for line in kept:
        if re.match(r"^gpus\s*:", line):
            in_gpus = True                          # the key and every indented or blank line under it
            continue
        if in_gpus and (line.strip() == "" or line[0] in " \t"):
            continue
        in_gpus = False
        out.append(line)
    body = "".join(out).rstrip("\n")
    return (body + "\n\n" if body else "") + block


def write(config_path: Path, found: list[dict], *, dry_run: bool = False) -> Update:
    """Update config_path from `found` (gpudetect.detect()). Raises ConfigError, and changes nothing, when the new file would not load."""
    original = Path(config_path).read_text(encoding="utf-8")
    raw = yaml.safe_load(original) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a mapping of settings")
    gpus, result = plan(raw.get("gpus"), found)
    new_text = replace_block(original, render_block(gpus, result.notes))
    if new_text == original:
        return result                               # already up to date: nothing written
    tmp = Path(config_path).with_name(f".{Path(config_path).name}.hardware-tmp")
    tmp.write_text(new_text, encoding="utf-8")
    try:
        load_config(tmp)                            # the same checks the node runs at start
    except ConfigError as e:
        tmp.unlink(missing_ok=True)
        raise ConfigError(f"the new hardware block would not load ({e}); config.yaml is unchanged") from None
    if dry_run:
        tmp.unlink(missing_ok=True)
        result.changed = True
        return result
    backup = Path(config_path).with_name(f"{Path(config_path).name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(config_path, backup)
    shutil.copymode(config_path, tmp)
    os.replace(tmp, config_path)
    result.changed = True
    result.backup = backup
    return result


def describe(result: Update, dry_run: bool) -> str:
    lines = []
    for title, items in (("Added", result.added), ("Updated (device files that moved, serials)", result.updated), ("Kept", result.kept), ("Not in this machine (marked `installed: false`; the number stays reserved for the presets that use it)", result.missing), ("Seen but not used", result.notes)):
        if items:
            lines.append(f"{title}:")
            lines += [f"  {i}" for i in items]
    if not lines:
        lines.append("No GPU found and none configured.")
    if dry_run:
        lines.append("Nothing written: run again with --write." if result.changed else "config.yaml is already up to date.")
    elif result.changed:
        lines.append(f"Written. Backup: {result.backup}. Restart the node for the change to apply.")
    else:
        lines.append("config.yaml is already up to date: nothing written.")
    return "\n".join(lines)

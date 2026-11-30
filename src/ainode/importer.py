"""One-time import of presets (and the GPU device map) from the existing flux_model.sh.

The script's `case` block becomes one YAML file per model, so the YAML files are the source of truth afterwards.
The importer only reads the script text; it never runs it.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import yaml

from .presets import Preset


class ImportError_(Exception):
    pass


def _section(text: str, start: str) -> str:
    m = re.search(start, text)
    if not m:
        raise ImportError_(f"cannot find {start!r} in the script")
    return text[m.end():]


def parse_script(text: str) -> dict:
    """Returns {"image", "folders", "gpu_devices", "presets": {id: dict}}."""
    image = re.search(r"^IMG=(\S+)", text, re.M)
    folders = re.search(r"^CARTELLE=\(([^)]*)\)", text, re.M)
    if not image or not folders:
        raise ImportError_("the script does not define IMG and CARTELLE")
    folder_list = shlex.split(folders.group(1))

    # GPU device map:  0) DEV=(--device /dev/dri/card1:/dev/dri/card1 --device ...)
    gpu_devices: dict[str, list[str]] = {}
    gpu_keys: list[str] = []
    gpu_block = _section(text, r'case "\$G" in\s*\n').split("esac")[0]
    for m in re.finditer(r"^\s*(\d+|both)\)\s*DEV=\(([^)]*)\)", gpu_block, re.M):
        gpu_keys.append(m.group(1))
        devs = re.findall(r"--device\s+(\S+?):\S+", m.group(2))
        if m.group(1).isdigit():
            gpu_devices[m.group(1)] = devs
    if not gpu_keys:
        raise ImportError_("cannot read the GPU device map (case \"$G\")")

    model_block = _section(text, r'case "\$M" in\s*\n').split("\n  *)")[0]
    entries = re.split(r"^\s{2}(\w+)\)", model_block, flags=re.M)
    presets: dict[str, dict] = {}
    for label, body in zip(entries[1::2], entries[2::2]):
        port, file = re.search(r"PORTA=(\d+)", body), re.search(r"FILE=([^;\s]+)", body)
        ctx, k, v = re.search(r"\bC=(\d+)", body), re.search(r"\bK=(\w+)", body), re.search(r"\bV=(\w+)", body)
        if not (port and file and ctx and k and v):
            raise ImportError_(f"model '{label}': PORTA, FILE, C, K and V are required")
        extra = re.search(r'EXTRA="([^"]*)"', body)
        gpus: dict[str, dict] = {key: {} for key in gpu_keys}
        for cond in re.finditer(r'if \[ "\$G" = "(\w+)" \]; then (.*?); fi', body, re.S):
            variant = dict(re.findall(r"(\w+)=(\w+)", cond.group(2)))
            entry: dict = {}
            if "C" in variant:
                entry["context"] = int(variant["C"])
            if "K" in variant or "V" in variant:
                entry["cache"] = {"k": variant.get("K", k.group(1)), "v": variant.get("V", v.group(1))}
            gpus[cond.group(1)] = entry
        presets[label] = {
            "id": label,
            "description": f"Imported from flux_model.sh ({label})",
            "file": file.group(1),
            "folders": folder_list,
            "image": image.group(1),
            "port": int(port.group(1)),
            "context": int(ctx.group(1)),
            "cache": {"k": k.group(1), "v": v.group(1)},
            "gpus": gpus,
            "args": shlex.split(extra.group(1)) if extra else [],
        }
    if not presets:
        raise ImportError_("no model found in the script")
    return {"image": image.group(1), "folders": folder_list, "gpu_devices": gpu_devices, "presets": presets}


def write_presets(parsed: dict, out_dir: Path, overwrite: bool = False) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for pid, data in parsed["presets"].items():
        Preset.model_validate(data)                         # refuse to write something the node would reject
        path = out_dir / f"{pid}.yaml"
        if path.exists() and not overwrite:
            raise ImportError_(f"{path} already exists (use --overwrite)")
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append(path)
    return written


def gpus_snippet(parsed: dict) -> str:
    return yaml.safe_dump({"gpus": parsed["gpu_devices"]}, sort_keys=False)

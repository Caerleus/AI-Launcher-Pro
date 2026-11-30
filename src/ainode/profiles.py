"""Profiles: a named set of (preset, GPU) steps loaded together, for example `flux` = a main model on card 0 plus a helper on card 1.

Validated when the node starts, like presets, with every problem listed together.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import ConfigError, NodeConfig
from .launcher import BadRequest, cards_for
from .presets import Preset

_ID = r"^[a-z0-9][a-z0-9_-]{0,31}$"
TRASH_DIR = "_to_delete"                       # inside the profiles folder: where a replaced or removed profile goes; the owner deletes it by hand


class ProfileError(Exception):
    """One or more profile files are invalid. The message lists each problem."""


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: str
    gpu: str = Field(pattern=r"^(\d+|both|cpu)$")
    context: int | None = None                     # optional, within the preset's limit


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=_ID)
    description: str = ""
    steps: list[Step] = Field(min_length=1)


def check_profile(profile: Profile, presets: dict[str, Preset], gpu_keys: list[str], config: NodeConfig | None = None) -> list[str]:
    """Problems of one profile against the presets and the node's GPUs (empty list = valid)."""
    problems: list[str] = []
    seen_presets: dict[str, int] = {}
    used_cards: dict[str, int] = {}
    used_ports: dict[int, int] = {}
    for n, step in enumerate(profile.steps, 1):
        where = f"step {n} ({step.preset} on gpu {step.gpu})"
        if step.preset in seen_presets:
            problems.append(f"{where}: preset '{step.preset}' is already used by step {seen_presets[step.preset]}")
        seen_presets.setdefault(step.preset, n)
        preset = presets.get(step.preset)
        if preset is None:
            problems.append(f"{where}: unknown preset (available: {', '.join(sorted(presets)) or 'none'})")
            continue
        try:
            cards = cards_for(step.gpu, gpu_keys)
        except BadRequest as e:
            problems.append(f"{where}: {e}")
            cards = ()
        if config is not None and cards:
            try:
                preset.image_for(config.backend_of(cards))
            except ConfigError as e:
                problems.append(f"{where}: {e}")
            except KeyError as e:
                problems.append(f"{where}: {e.args[0]}")
        if step.gpu == "cpu" and not preset.allows_cpu:
            problems.append(f"{where}: the preset cannot run on the cpu (it needs \"cpu\" under gpus and an image for the cpu)")
        if preset.gpus and step.gpu not in preset.gpus:
            problems.append(f"{where}: the preset does not allow gpu '{step.gpu}' (allowed: {', '.join(sorted(preset.gpus))})")
        if step.context is not None and not 512 <= step.context <= preset.context_limit:
            problems.append(f"{where}: context {step.context} is outside 512..{preset.context_limit}")
        for card in cards:
            if card in used_cards:
                problems.append(f"{where}: gpu {card} is already used by step {used_cards[card]} (steps must not share a GPU; 'both' uses every GPU)")
            used_cards.setdefault(card, n)
        if preset.port in used_ports:
            problems.append(f"{where}: port {preset.port} is already used by step {used_ports[preset.port]}")
        used_ports.setdefault(preset.port, n)
    return problems


def load_profiles(directory: Path, presets: dict[str, Preset], config: NodeConfig) -> dict[str, Profile]:
    """A missing folder means no profiles."""
    directory = Path(directory)
    if not directory.is_dir():
        return {}
    gpu_keys = sorted(config.gpus, key=int)
    profiles: dict[str, Profile] = {}
    problems: list[str] = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            profile = Profile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError) as e:
            problems.append(f"{path.name}: cannot be read ({e})")
            continue
        except ValidationError as e:
            for err in e.errors():
                problems.append(f"{path.name}: {'.'.join(str(p) for p in err['loc']) or 'file'}: {err['msg']}")
            continue
        if profile.id != path.stem:
            problems.append(f"{path.name}: id '{profile.id}' must match the file name")
            continue
        if profile.id in profiles:
            problems.append(f"{path.name}: duplicate id '{profile.id}'")
            continue
        found = check_profile(profile, presets, gpu_keys, config)
        problems += [f"{path.name}: {p}" for p in found]
        if not found:
            profiles[profile.id] = profile
    if problems:
        raise ProfileError("invalid profile(s):\n - " + "\n - ".join(problems))
    return profiles


def profile_text(profile: Profile) -> str:
    data = profile.model_dump(exclude_none=True)
    if not data.get("description"):
        data.pop("description", None)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def set_aside(directory: Path, profile_id: str) -> Path | None:
    """MOVE a profile file into `_to_delete` under a name with the time (a rename: nothing is copied or deleted). None when there is no such file."""
    directory = Path(directory)
    source = directory / f"{profile_id}.yaml"
    if not source.is_file():
        return None
    trash = directory / TRASH_DIR
    trash.mkdir(exist_ok=True)
    target = trash / f"{profile_id}.{time.strftime('%Y%m%d-%H%M%S')}.yaml"
    n = 1
    while target.exists():
        n += 1
        target = trash / f"{profile_id}.{time.strftime('%Y%m%d-%H%M%S')}-{n}.yaml"
    os.rename(source, target)
    return target


def write_profile(directory: Path, profile: Profile) -> Path:
    """Write `<id>.yaml` through a temporary file and a rename; the caller has already set an older file aside (an existing one is never overwritten)."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    target = directory / f"{profile.id}.yaml"
    if target.exists():
        raise ProfileError(f"{target.name} exists: set it aside first")
    tmp = directory / f".{profile.id}.yaml.tmp"
    tmp.write_text(profile_text(profile), encoding="utf-8")
    os.rename(tmp, target)
    return target

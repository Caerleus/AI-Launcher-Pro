"""Profiles: a named set of (preset, GPU) steps loaded together, for example `flux` = a main model on card 0 plus a helper on card 1.

Validated when the node starts, like presets, with every problem listed together.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .config import ConfigError, NodeConfig
from .launcher import BadRequest, cards_for
from .presets import Preset, adhoc_id

_ID = r"^[a-z0-9][a-z0-9_-]{0,31}$"
TRASH_DIR = "_to_delete"                       # inside the profiles folder: where a replaced or removed profile goes; the owner deletes it by hand


class ProfileError(Exception):
    """One or more profile files are invalid. The message lists each problem."""


class Step(BaseModel):
    """One model of a profile: either a preset (`preset`) or a model file with the engine and the settings chosen here (`file` + `image`, like model_load_start)."""
    model_config = ConfigDict(extra="forbid")
    preset: str | None = None
    gpu: str = Field(pattern=r"^(\d+(,\d+)*|both|cpu)$")           # a card, several ('1,2'), every card or the cpu
    context: int | None = None                     # preset step: within the preset's limit; free step: 0 = the engine fits it to memory
    file: str | None = None                        # free step: a path from model_search
    image: str | None = None                       # free step: an engine image
    cache: str | None = Field(default=None, pattern=r"^[a-z0-9_]{2,8}$")
    cpu_moe: bool = False
    mtp: bool = False
    cache_ram: int | None = Field(default=None, ge=0, le=1_048_576)   # free step: the prompt cache in RAM, MiB (0 = off; none = the node's adhoc_cache_ram_mb)

    @model_validator(mode="after")
    def _kind(self) -> "Step":
        if (self.preset is None) == (self.file is None):
            raise ValueError("a step has either a preset or a file with an image, not both and not neither")
        if self.file is None and (self.image or self.cache or self.cpu_moe or self.mtp or self.cache_ram is not None):
            raise ValueError("image, cache, cpu_moe, mtp and cache_ram belong to a step with a file; a preset step keeps the preset's own settings")
        if self.file is not None and not self.image:
            raise ValueError("a step with a file needs an image (the engine)")
        if self.file is not None and self.context is not None and not (self.context == 0 or 512 <= self.context <= 1_048_576):
            raise ValueError("context must be 0 (fit to memory) or between 512 and 1048576")
        return self

    @property
    def free(self) -> bool:
        return self.file is not None

    @property
    def preset_id(self) -> str:
        """The id of the preset this step loads (for a free step, the one the node builds from the file)."""
        return self.preset if self.preset is not None else adhoc_id(self.file or "")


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
        label = step.preset_id if not step.free else step.file
        where = f"step {n} ({label} on gpu {step.gpu})"
        if step.preset_id in seen_presets:
            problems.append(f"{where}: '{label}' is already used by step {seen_presets[step.preset_id]}")
        seen_presets.setdefault(step.preset_id, n)
        if step.free:
            try:
                cards = cards_for(step.gpu, gpu_keys)
            except BadRequest as e:
                problems.append(f"{where}: {e}")
                cards = ()
            for card in cards:
                if card in used_cards:
                    problems.append(f"{where}: gpu {card} is already used by step {used_cards[card]} (steps must not share a GPU; 'both' uses every GPU)")
                used_cards.setdefault(card, n)
            continue                                   # the model, the engine and the memory of a free step are checked against the node when it is saved or loaded
        preset = presets.get(step.preset)
        if preset is None:
            problems.append(f"{where}: unknown preset (available: {', '.join(sorted(presets)) or 'none'})")
            continue
        try:
            cards = cards_for(step.gpu, gpu_keys)
        except BadRequest as e:
            problems.append(f"{where}: {e}")
            cards = ()
        if config is not None and cards and not preset.is_command:
            try:
                preset.image_for(config.backend_of(cards))
            except ConfigError as e:
                problems.append(f"{where}: {e}")
            except KeyError as e:
                problems.append(f"{where}: {e.args[0]}")
        if preset.is_command and step.context is not None:
            problems.append(f"{where}: a command preset has no context to choose")
        if step.gpu == "cpu" and not preset.allows_cpu:
            problems.append(f"{where}: the preset cannot run on the cpu (it needs \"cpu\" under gpus and an image for the cpu)")
        if preset.gpus and step.gpu not in preset.gpus:
            problems.append(f"{where}: the preset does not allow gpu '{step.gpu}' (allowed: {', '.join(sorted(preset.gpus))})")
        if step.context is not None and not preset.is_command and not 512 <= step.context <= preset.context_limit:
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
    data = profile.model_dump(exclude_none=True, exclude_defaults=True)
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


def write_profile(directory: Path, profile: Profile, replace: bool = False) -> Path | None:
    """Write `<id>.yaml`. An existing file is never overwritten: with `replace` it is set aside and its new place returned, without it this refuses. The new text is on the disk before the
    old file moves, so a full disk leaves the old profile where it was."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    target = directory / f"{profile.id}.yaml"
    if target.exists() and not replace:
        raise ProfileError(f"{target.name} exists: set it aside first")
    tmp = directory / f".{profile.id}.yaml.tmp"
    try:
        tmp.write_text(profile_text(profile), encoding="utf-8")
        before = set_aside(directory, profile.id) if replace else None
        os.rename(tmp, target)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return before

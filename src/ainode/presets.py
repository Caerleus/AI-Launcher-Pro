"""Model presets: one YAML file per model, validated when the node starts.

Launch arguments come ONLY from the preset. A client may pick a preset, a GPU combination and a context
size within the preset's limits, nothing else.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .inventory import LEVELS

_ID = r"^[a-z0-9][a-z0-9_-]{0,31}$"
_IMAGE = r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}$"
_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
IMAGE_KEY = {"rocm": "rocm", "nvidia": "cuda", "vulkan": "vulkan", "intel": "intel", "cpu": "cpu"}    # backend -> key in `images`


class PresetError(Exception):
    """One or more preset files are invalid. The message lists each problem."""


class CacheTypes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k: str = Field("f16", pattern=r"^[a-z0-9_]{2,8}$")
    v: str = Field("f16", pattern=r"^[a-z0-9_]{2,8}$")


class GpuVariant(BaseModel):
    """Overrides for one GPU combination (for example when using both cards)."""
    model_config = ConfigDict(extra="forbid")
    context: int | None = Field(None, ge=512, le=1_048_576)
    cache: CacheTypes | None = None


def check_env(v: dict[str, str]) -> dict[str, str]:
    for name, value in v.items():
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"environment name {name!r} must be capital letters, digits and '_' (at most 64 characters)")
        if not isinstance(value, str) or len(value) > 512 or "\x00" in value or "\n" in value or "\r" in value:
            raise ValueError(f"the value of {name} must be a single line of text (at most 512 characters)")
    return v


class BackendExtras(BaseModel):
    """Extras for one backend, still only from the preset file: engine arguments and container environment."""
    model_config = ConfigDict(extra="forbid")
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("args")
    @classmethod
    def _args_text(cls, v: list[str]) -> list[str]:
        if any("\x00" in a for a in v):
            raise ValueError("arguments cannot contain NUL characters")
        return v

    @field_validator("env")
    @classmethod
    def _env_names(cls, v: dict[str, str]) -> dict[str, str]:
        return check_env(v)


class CommandSpec(BaseModel):
    """A preset that is not a container of llama-server but a server the owner starts with a command (for example one that needs a Python server and its own engine).
    The commands come only from the preset file, as arguments of a list (never a shell string). `start` must return at once (it starts the server in the background:
    the node never holds its output); `stop` must end it, and the node runs it before it frees the cards for another model. The node says the server is ready when
    GET `health_path` on the preset's port answers 200, and running when it still does."""
    model_config = ConfigDict(extra="forbid")
    start: list[str] = Field(min_length=1)
    stop: list[str] = Field(min_length=1)
    workdir: str | None = None                       # absolute path the commands run in (default: the node's own)
    env: dict[str, str] = Field(default_factory=dict)
    host: str | None = None                          # where the server listens when it is not the node's own model address (an IPv4 of this machine: loopback, docker's bridge)
    health_path: str = Field("/v1/models", pattern=r"^/[A-Za-z0-9._~/-]{0,200}$")
    timeout_seconds: int | None = Field(None, ge=10, le=3600)      # how long to wait for health (default: the node's load_timeout_seconds)
    log: str | None = None                           # absolute path of the server's own log file: preset_log shows its last lines

    @field_validator("start", "stop")
    @classmethod
    def _argv(cls, v: list[str]) -> list[str]:
        if any(not isinstance(a, str) or "\x00" in a for a in v):
            raise ValueError("arguments must be text without NUL characters")
        if not v[0].startswith("/"):
            raise ValueError("the first argument must be the absolute path of a program or script")
        return v

    @field_validator("host")
    @classmethod
    def _host(cls, v: str | None) -> str | None:
        try:
            if v is None or ((a := ipaddress.IPv4Address(v)).is_private and not a.is_unspecified):
                return v
        except ValueError:
            pass
        raise ValueError("must be a private IPv4 address of this machine, like 127.0.0.1 or 172.17.0.1")

    @field_validator("workdir", "log")
    @classmethod
    def _workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or ".." in Path(v).parts or "\x00" in v):
            raise ValueError("must be an absolute path without '..'")
        return v

    @field_validator("env")
    @classmethod
    def _env(cls, v: dict[str, str]) -> dict[str, str]:
        return check_env(v)


class Preset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=_ID)
    description: str = ""
    file: str | None = None                      # model file name, no directories (not for a command preset)
    folders: list[str] = Field(default_factory=list)     # where to look for the file (absolute paths)
    command: CommandSpec | None = None           # instead of file / image / context: a server the owner starts with commands (see CommandSpec)
    image: str | None = Field(None, pattern=_IMAGE)         # one image for every backend ... (exactly one of image / images)
    images: dict[str, Any] = Field(default_factory=dict)    # ... or one per backend: rocm, cuda (nvidia), vulkan, intel, cpu
    #                                                       (cpu may itself be a map CPU level -> image: baseline, avx, avx2, avx512, amx)
    requires_cpu: str | None = None                         # the lowest CPU instruction-set level the image(s) need (checked for every backend)
    cpu_exclusive: bool = True                              # on the cpu, load this preset only when no other cpu container runs (it frees them)
    port: int = Field(ge=1024, le=65535)
    context: int | None = Field(None, ge=512, le=1_048_576)
    context_max: int | None = Field(None, ge=512, le=1_048_576)   # largest context a client may ask for (default: the largest listed here)
    cache: CacheTypes = CacheTypes()
    gpus: dict[str, GpuVariant] = Field(default_factory=dict)   # keys: "0", "1", ..., "both"
    args: list[str] = Field(default_factory=list)               # engine arguments, from the preset only
    backends: dict[str, BackendExtras] = Field(default_factory=dict)   # per-backend extras: backends.nvidia.args / env

    @property
    def is_command(self) -> bool:
        return self.command is not None

    @property
    def allows_cpu(self) -> bool:
        """It can run on the cpu: it lists "cpu" under gpus, or lists nothing (any card) and has an image for the cpu."""
        return "cpu" in self.gpus or (not self.gpus and "cpu" in self.images)

    def image_for(self, backend: str, cpu_level: str | None = None) -> str:
        """The image to run on a backend; raises KeyError(message) when the preset has none for it.
        For the cpu with an image per CPU level, the best image NOT ABOVE `cpu_level` is chosen; without a level any image proves there is one."""
        if self.image:
            return self.image
        key = IMAGE_KEY[backend]
        if key not in self.images:
            raise KeyError(f"preset '{self.id}' has no image for backend {backend} (images: {', '.join(sorted(self.images))})")
        value = self.images[key]
        if isinstance(value, str):
            return value
        if cpu_level is None:
            return next(iter(value.values()))
        for level in reversed(LEVELS[:LEVELS.index(cpu_level) + 1]):
            if level in value:
                return value[level]
        lowest = next(lv for lv in LEVELS if lv in value)
        raise KeyError(f"this CPU is {cpu_level}; preset '{self.id}' needs {lowest} or an image for the {cpu_level} level")

    def extras_for(self, backend: str) -> "BackendExtras":
        return self.backends.get(backend) or BackendExtras()

    @property
    def context_limit(self) -> int:
        return self.context_max or max([self.context or 0] + [v.context for v in self.gpus.values() if v.context])

    @model_validator(mode="after")
    def _cpu_rules(self) -> "Preset":
        if self.requires_cpu is not None and self.requires_cpu not in LEVELS:
            raise ValueError(f"requires_cpu must be one of: {', '.join(LEVELS)}")
        if self.command is None and "cpu" in self.gpus and not self.image and "cpu" not in self.images:
            raise ValueError("it lists the gpu 'cpu' but has no image for the cpu (images: {cpu: ...})")
        return self

    @model_validator(mode="after")
    def _kind(self) -> "Preset":
        if self.command is not None:
            extra = [n for n, v in (("file", self.file), ("folders", self.folders), ("image", self.image), ("images", self.images), ("context", self.context),
                                    ("args", self.args), ("backends", self.backends), ("requires_cpu", self.requires_cpu)) if v]
            if extra:
                raise ValueError(f"a command preset does not take {', '.join(extra)}: the commands do all of it")
            if not self.gpus or "cpu" in self.gpus:
                raise ValueError("a command preset must list the cards it occupies under gpus (for example \"1,2\": {}), never cpu")
        elif not self.file or not self.folders or self.context is None:
            raise ValueError("a preset needs file, folders and context (or a command)")
        return self

    @model_validator(mode="after")
    def _one_image_form(self) -> "Preset":
        if self.command is not None:
            return self
        if self.image and self.images:
            raise ValueError("use either 'image' (one image for every backend) or 'images' (one per backend), not both")
        if not self.image and not self.images:
            raise ValueError("an 'image' or an 'images' mapping is required")
        return self

    @field_validator("images")
    @classmethod
    def _images_keys(cls, v: dict[str, str]) -> dict[str, str]:
        for key, image in v.items():
            if key not in IMAGE_KEY.values():
                raise ValueError(f"images key {key!r} must be one of: {', '.join(IMAGE_KEY.values())}")
            if isinstance(image, dict) and key == "cpu":
                if not image or any(level not in LEVELS or not isinstance(img, str) or not re.fullmatch(_IMAGE, img) for level, img in image.items()):
                    raise ValueError(f"images.cpu as a map needs CPU levels ({', '.join(LEVELS)}) as keys and image names as values")
            elif not isinstance(image, str) or not re.fullmatch(_IMAGE, image):
                raise ValueError(f"images.{key}: {image!r} is not a valid image name")
        return v

    @field_validator("backends")
    @classmethod
    def _backend_names(cls, v: dict[str, "BackendExtras"]) -> dict[str, "BackendExtras"]:
        for k in v:
            if k not in IMAGE_KEY:
                raise ValueError(f"backends key {k!r} must be one of: {', '.join(IMAGE_KEY)}")
        return v

    @field_validator("file")
    @classmethod
    def _file_is_a_name(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not v or "/" in v or "\\" in v or v in (".", "..") or "\x00" in v:
            raise ValueError("must be a plain file name (no directories)")
        return v

    @field_validator("folders")
    @classmethod
    def _folders_absolute(cls, v: list[str]) -> list[str]:
        for f in v:
            if not f.startswith("/") or ".." in Path(f).parts or "\x00" in f:
                raise ValueError(f"{f!r} must be an absolute path without '..'")
        return v

    @field_validator("gpus")
    @classmethod
    def _gpu_keys(cls, v: dict[str, GpuVariant]) -> dict[str, GpuVariant]:
        for k in v:
            if not re.fullmatch(r"\d+|\d+(,\d+)+|both|cpu", k):
                raise ValueError(f"GPU key {k!r} must be a card number, a list of cards ('1,2'), 'both' or 'cpu'")
        return v

    @field_validator("args")
    @classmethod
    def _args_text(cls, v: list[str]) -> list[str]:
        if any("\x00" in a for a in v):
            raise ValueError("arguments cannot contain NUL characters")
        return v


def adhoc_id(file: str) -> str:
    """The id of the preset the node builds for a model file (its name or its path) chosen from the page or a profile: `adhoc-<model name>`.
    A name cut to fit gets a short hash of the whole name, so two quantisations of one model ('...-IQ2_XS' and '...-IQ3_S') never share a container or a port."""
    name = file.rsplit("/", 1)[-1]
    stem = re.sub(r"[^a-z0-9]+", "-", name.lower().removesuffix(".gguf")).strip("-")
    short = stem[:22].strip("-")
    if len(stem) > 22:
        short = f"{short[:16].strip('-')}-{hashlib.sha1(name.encode()).hexdigest()[:6]}"
    return f"adhoc-{short or 'model'}"


def load_presets(directory: Path) -> dict[str, Preset]:
    presets: dict[str, Preset] = {}
    problems: list[str] = []
    for path in sorted(Path(directory).glob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            preset = Preset.model_validate(raw)
        except (OSError, yaml.YAMLError) as e:
            problems.append(f"{path.name}: cannot be read ({e})")
            continue
        except ValidationError as e:
            for err in e.errors():
                problems.append(f"{path.name}: {'.'.join(str(p) for p in err['loc']) or 'file'}: {err['msg']}")
            continue
        if preset.id != path.stem:
            problems.append(f"{path.name}: id '{preset.id}' must match the file name")
        elif preset.id in presets:
            problems.append(f"{path.name}: duplicate id '{preset.id}'")
        else:
            presets[preset.id] = preset
    if problems:
        raise PresetError("invalid preset(s):\n - " + "\n - ".join(problems))
    return presets

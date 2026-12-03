"""Where llama-server lives inside each Docker image.

Images do not agree: the node's own images keep it in /workspace/llama.cpp/build/bin, the public ggml-org images in /app. Instead of the owner
typing `engine_paths` in config.yaml, the node can look for the binary inside the image, check that it is there and remember it in a small
JSON file next to the config (`engines.json`). Nothing here runs a shell and no text from a client reaches a command except the image name
and the path, both validated first (see `service.image_engine_register`).

`engine_paths` in config.yaml still wins: it is the owner's own word, and the file only fills in what the owner did not say.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from .config import engine_path_ok
from .executor import Executor

PROBE_TIMEOUT_SECONDS = 60.0
# where the known llama.cpp images keep the server, tried in this order after the node's own default
KNOWN_ENGINE_PATHS = ("/app/llama-server", "/app/build/bin/llama-server", "/usr/local/bin/llama-server")


def looks_like_a_server(path: str) -> bool:
    """The file name must say it is a server (llama-server, tandem-server ...): a path to a shell or an interpreter is never registered."""
    return "server" in path.rsplit("/", 1)[-1].lower()


class EngineStore:
    """image name -> path of the engine binary inside it. A tiny JSON file; a damaged or missing file is an empty one."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path, self._clock = Path(path), clock
        self._lock = threading.Lock()

    def all(self) -> dict[str, str]:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(saved, dict):
            return {}
        return {image: entry["path"] for image, entry in saved.items()
                if isinstance(image, str) and isinstance(entry, dict) and engine_path_ok(entry.get("path"))}

    def get(self, image: str) -> str | None:
        return self.all().get(image)

    def _write(self, entries: dict) -> None:
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".engines-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def _raw(self) -> dict:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def set(self, image: str, path: str) -> str | None:
        """Remember where `image` keeps its engine; returns the path it had before, if any."""
        with self._lock:
            entries = self._raw()
            before = self.get(image)
            entries[image] = {"path": path, "registered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock()))}
            self._write(entries)
        return before

    def remove(self, image: str) -> bool:
        with self._lock:
            entries = self._raw()
            if image not in entries:
                return False
            del entries[image]
            self._write(entries)
        return True


def probe(executor: Executor, image: str, path: str) -> tuple[bool | None, str]:
    """Is `path` an executable file inside `image`? (True, "") yes; (False, "") no; (None, why) it could not be checked.
    It starts the image for an instant with its own entrypoint replaced by `test`, no network, no GPU, no volume, and never downloads the image."""
    r = executor.run(["docker", "run", "--rm", "--pull=never", "--network=none", "--entrypoint", "test", image, "-x", path], timeout=PROBE_TIMEOUT_SECONDS)
    if r.ok:
        return True, ""
    why = r.stderr.strip()
    if r.returncode == 1 and not why:
        return False, ""
    return None, why or f"exit code {r.returncode}"


def detect(executor: Executor, image: str, candidates: tuple[str, ...]) -> tuple[str | None, str | None]:
    """The first of `candidates` that exists inside `image`: (path, None); (None, None) when none does; (None, why) when the image could not be checked."""
    for path in candidates:
        found, why = probe(executor, image, path)
        if found:
            return path, None
        if found is None:
            return None, why
    return None, None


def images_of(preset) -> list[str]:
    """Every image a preset can run with: its single image, or one for each backend (and each CPU level)."""
    found = [preset.image] if preset.image else []
    for value in preset.images.values():
        found += list(value.values()) if isinstance(value, dict) else [value]
    return [i for i in dict.fromkeys(found) if isinstance(i, str)]


# ── what each image can run: the GPU families its engine was built for, and its version ───────────────────────────────────────────────
IMAGE_NAME_OK = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,254}$")
SCAN_TIMEOUT_SECONDS = 120.0
# One fixed script, run inside the image with its entrypoint replaced by `sh`. The only thing passed to it is the engine's path (`$1`), already validated.
# It prints lines `VERSION=`, `BACKEND=`, `TARGET=` and `MTP=`; the node reads nothing else. Targets are looked for in the engine and in the ggml libraries
# beside it (a build may link ggml in or keep it in .so files).
SCAN_SCRIPT = r'''p="$1"; d=$(dirname "$p")
echo "VERSION=$("$p" --version 2>&1 | grep -m1 -i version | cut -c1-80)"
h=$("$p" --help 2>&1); case "$h" in *draft-mtp*) echo "MTP=yes";; *--ctx-size*) echo "MTP=no";; esac
for l in hip cuda vulkan sycl; do ls "$d"/libggml-$l.so* >/dev/null 2>&1 && echo "BACKEND=$l"; done
for f in "$p" "$d"/libggml-hip.so* "$d"/libggml-cuda.so*; do [ -f "$f" ] && grep -ao -E "gfx[0-9a-f]{3,4}|sm_[0-9]{2,3}" "$f"; done | sort -u | sed "s/^/TARGET=/"'''
SCAN_LEVEL = 2                                  # what a scan looks at: 1 = version, backend, targets; 2 adds MTP support. An older answer is looked up again.
BACKEND_NAMES = {"hip": "rocm", "cuda": "cuda", "vulkan": "vulkan", "sycl": "intel"}


def local_images(executor: Executor) -> dict[str, str]:
    """image name -> image id, for every tagged image on this machine (one `docker images`). Untagged images and odd names are left out."""
    r = executor.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}} {{.ID}}"], timeout=30.0)
    if not r.ok:
        return {}
    found: dict[str, str] = {}
    for line in r.stdout.splitlines():
        name, _, image_id = line.strip().rpartition(" ")
        if name and image_id and "<none>" not in name and IMAGE_NAME_OK.match(name):
            found[name] = image_id
    return found


def parse_caps(text: str) -> dict:
    """The lines of SCAN_SCRIPT -> {"version": str|None, "backend": rocm|cuda|vulkan|intel|cpu, "targets": [gfx906, ...], "mtp": True|False|None}.
    A `gfx` target means rocm and an `sm_` target means cuda, whatever libraries were found; no library and no target means cpu."""
    version, backends, targets, mtp = None, [], set(), None
    for line in text.splitlines():
        key, _, value = line.strip().partition("=")
        value = value.strip()
        if key == "VERSION" and value:
            version = value
        elif key == "MTP" and value in ("yes", "no"):
            mtp = value == "yes"                                       # None = the engine's help could not be read: unknown
        elif key == "BACKEND" and value in BACKEND_NAMES and BACKEND_NAMES[value] not in backends:
            backends.append(BACKEND_NAMES[value])
        elif key == "TARGET" and value[:3] in ("gfx", "sm_"):
            targets.add(value)
    if any(t.startswith("gfx") for t in targets) and "rocm" not in backends:
        backends.append("rocm")
    if any(t.startswith("sm_") for t in targets) and "cuda" not in backends:
        backends.append("cuda")
    return {"version": version, "backend": backends[0] if backends else "cpu", "targets": sorted(targets), "mtp": mtp, "scan": SCAN_LEVEL}


def scan(executor: Executor, image: str, engine: str) -> tuple[dict | None, str]:
    """Look inside `image` once: the engine's version, the backend and the GPU families it was built for. (caps, "") or (None, why).
    The image runs for a moment with no network, no GPU, no volume, a read-only file system, no extra rights and small limits; nothing is downloaded."""
    argv = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=64", "--memory=1g", "--entrypoint", "sh", image, "-c", SCAN_SCRIPT, "sh", engine]
    r = executor.run(argv, timeout=SCAN_TIMEOUT_SECONDS)
    if not r.ok:
        return None, r.stderr.strip() or f"exit code {r.returncode}"
    return parse_caps(r.stdout), ""


class CapsStore:
    """image name -> what `scan` found, with the image id it was found in (a rebuilt image under the same tag has a new id, so its old answer is not shown)."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path, self._clock = Path(path), clock
        self._lock = threading.Lock()

    def _raw(self) -> dict:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def get(self, image: str, image_id: str | None) -> dict | None:
        entry = self._raw().get(image)
        if not isinstance(entry, dict) or not image_id or entry.get("image_id") != image_id or "backend" not in entry:
            return None                                                  # no entry, a rebuilt image, or only what real loads taught (no scan yet)
        return {k: entry.get(k) for k in ("engine", "version", "backend", "targets", "mtp", "scan", "scanned_at")}

    def architectures(self, image: str, image_id: str | None) -> dict[str, str]:
        """{model architecture: "ok" | "unsupported"} as learned from real loads with this image (an engine has no list of the architectures it knows)."""
        entry = self._raw().get(image)
        if not isinstance(entry, dict) or not image_id or entry.get("image_id") != image_id or not isinstance(entry.get("architectures"), dict):
            return {}
        return {a: v for a, v in entry["architectures"].items() if v in ("ok", "unsupported")}

    def file_failures(self, image: str, image_id: str | None) -> dict[str, str]:
        """{"<file>:<size>": reason} for model files that stopped on their own with this image (a missing tensor ...): a file the engine cannot read does not become readable by trying again."""
        entry = self._raw().get(image)
        if not isinstance(entry, dict) or not image_id or entry.get("image_id") != image_id or not isinstance(entry.get("files"), dict):
            return {}
        return {k: v for k, v in entry["files"].items() if isinstance(v, str)}

    def note_file(self, image: str, image_id: str, key: str, reason: str | None) -> None:
        """Remember why a file did not load with this image, or (reason None) forget it because it loaded."""
        if not image_id:
            return
        with self._lock:
            entries = self._raw()
            entry = entries.get(image) if isinstance(entries.get(image), dict) and entries[image].get("image_id") == image_id else {"image_id": image_id}
            files = entry.get("files") if isinstance(entry.get("files"), dict) else {}
            if reason is None:
                if key not in files:
                    return
                files.pop(key)
            else:
                files[key] = reason[:200]
            entry["files"] = files
            entries[image] = entry
            self._write(entries)

    def _write(self, entries: dict) -> None:
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".engcaps-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def set(self, image: str, image_id: str, engine: str, caps: dict) -> None:
        with self._lock:
            entries = self._raw()
            old = entries.get(image) if isinstance(entries.get(image), dict) else {}
            same = old.get("image_id") == image_id
            kept = old.get("architectures") if same and isinstance(old.get("architectures"), dict) else {}
            files = old.get("files") if same and isinstance(old.get("files"), dict) else {}
            entries[image] = {"image_id": image_id, "engine": engine, **caps, "architectures": kept, "files": files,
                              "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock()))}
            self._write(entries)

    def note_architecture(self, image: str, image_id: str, architecture: str, status: str) -> None:
        """Remember that a model of this architecture loaded ("ok") or that the engine did not know it ("unsupported") with this image."""
        if status not in ("ok", "unsupported") or not image_id:
            return
        with self._lock:
            entries = self._raw()
            entry = entries.get(image) if isinstance(entries.get(image), dict) and entries[image].get("image_id") == image_id else {"image_id": image_id}
            known = entry.get("architectures") if isinstance(entry.get("architectures"), dict) else {}
            known[architecture] = status
            entry["architectures"] = known
            entries[image] = entry
            self._write(entries)

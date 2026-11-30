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

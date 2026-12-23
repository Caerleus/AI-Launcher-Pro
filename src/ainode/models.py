"""The model files on this machine, as far as the presets show them.

The node does not search the disk: it looks only in the folders the owner wrote in the presets (`folders`), directly inside each one (a model
file never sits in a sub-folder, a preset's `file` has no directories). For each `.gguf` it says how big it is and what uses it, so
"what can I clean up?" has an answer. A model split in shards (`name-00001-of-00003.gguf`) is one model. `uses` says what counts as a use: a preset's model, every
other file its arguments name (a projector, a draft model, a LoRA), the files a command preset names, and the models chosen directly in a profile. A file nothing uses is `used_by: []`, never a reason by itself to remove it (it may be something the owner
loads by hand).

Nothing here changes a file. Putting an unused model aside is the recipe `model_trash` (it moves, it never deletes). A model on its way in is a file called
`<name>.gguf.part` (written by `model_copy_ssh` and the other ways in, renamed only after the copy was checked): `downloading` lists them with their growing size.
`checksum` hashes one finished model file (SHA-256) so it can be compared with the one on the model's page. `HashCache` remembers each result (with the file's size and time, so a
changed file is hashed again): it is how the node's own door tells a neighbour the hash of a file without reading 25 GB at every request. `share_files` lists the files that door may serve:
regular `.gguf` files directly inside the preset folders, never a link, never a `.part`, never anything in `_to_delete`.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shutil
import threading
import time
from pathlib import Path

from .presets import Preset
from .statefile import write_json

PART_SUFFIX = ".part"                           # a model file still being copied in: `<name>.gguf.part`
TRASH_DIR = "_to_delete"                         # inside a model folder: where `model_trash` puts a file the owner may delete by hand
_SHARD = re.compile(r"^(?P<stem>.+)-(?P<n>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)
MODEL_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+()-]{0,200}\.gguf", re.I)       # a plain file name: no directories, no spaces


CONTAINER_MODELS = "/models/"                    # where a model container sees the preset's model folder


def _paths_in(words) -> list[str]:
    """The absolute paths among some words: a word of its own (`--mmproj /models/x.gguf`), or what follows its `=` (`--model-draft=/models/x.gguf`)."""
    return [v for v in (w.partition("=")[2] if w.startswith("-") and "=" in w else w for w in words) if v.startswith("/")]


def link_volumes(model_dir: str | Path, words) -> list[str]:
    """The extra `--volume` values a model container needs for files of the model folder that are links. The container sees the folder as /models, and a link keeps pointing at
    a path that does not exist in there (a model moved to another disk). For each file that `words` names under /models (and every shard of a split model) the real file alone
    is mounted, read-only, at the place the link points to. A link that stays inside the folder needs nothing."""
    root, names, volumes = Path(model_dir), [], {}
    for path in _paths_in(words):
        if not path.startswith(CONTAINER_MODELS):
            continue
        name = path[len(CONTAINER_MODELS):]
        shard = _SHARD.match(name)
        names += [f"{shard['stem']}-{n:05d}-of-{shard['total']}.gguf" for n in range(1, int(shard["total"]) + 1)] if shard else [name]
    for name in dict.fromkeys(names):
        inside, seen = posixpath.normpath(CONTAINER_MODELS + name), set()
        while inside.startswith(CONTAINER_MODELS) and inside not in seen:
            seen.add(inside)
            host = root / inside[len(CONTAINER_MODELS):]
            if not host.is_symlink():
                break
            inside = posixpath.normpath(posixpath.join(posixpath.dirname(inside), os.readlink(host)))
        real = os.path.realpath(root / name)
        if not inside.startswith(CONTAINER_MODELS) and os.path.isfile(real):
            volumes[inside] = f"{real}:{inside}:ro"
    return list(volumes.values())


def uses(presets: dict[str, Preset], profiles: dict | None = None) -> dict[str, set[str]]:
    """{real path of a file: who uses it} for every file a preset or a profile names. Whatever the option is called, a file named in the arguments is a use: a list of known
    options would miss the next one. Real paths, so a model kept elsewhere and linked into a model folder is in use in both places."""
    found: dict[str, set[str]] = {}

    def add(path: str | Path, who: str) -> None:
        found.setdefault(os.path.realpath(path), set()).add(who)

    for p in presets.values():
        if p.command is not None:                       # no container: its words are paths of this machine
            for path in _paths_in([*p.command.start, *p.command.env.values()]):
                add(path, p.id)
            continue
        home = next((f for f in p.folders if (Path(f) / p.file).is_file()), None)
        if home is None:
            continue
        add(Path(home) / p.file, p.id)
        for path in _paths_in([*p.args, *(a for extra in p.backends.values() for a in extra.args)]):
            name = path.removeprefix(CONTAINER_MODELS)
            if path.startswith(CONTAINER_MODELS) and "/" not in name:      # anything else is not in the model folder
                add(Path(home) / name, p.id)
    for profile in (profiles or {}).values():
        for step in profile.steps:
            if step.free:
                add(step.file, f"profile {profile.id}")
    return found


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _listing(folder: Path) -> tuple[bool, dict[str, tuple[int, float]]]:
    """(the folder can be read, {file name: (size, mtime)}) for the regular files directly inside it."""
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False, {}
    out = {}
    for p in entries:
        try:
            if p.is_file():
                st = p.stat()
                out[p.name] = (st.st_size, st.st_mtime)
        except OSError:
            continue
    return True, out


def scan(presets: dict[str, Preset], profiles: dict | None = None) -> dict:
    folders = list(dict.fromkeys(f for p in presets.values() for f in p.folders))
    used = uses(presets, profiles)
    missing = [{"preset": p.id, "file": p.file, "folders": list(p.folders)} for p in presets.values()
               if not p.is_command and not any((Path(f) / p.file).is_file() for f in p.folders)]

    rows, folder_rows, downloading = [], [], []
    for folder in folders:
        readable, files = _listing(Path(folder))
        for name in sorted(files):
            if name.lower().endswith(".gguf" + PART_SUFFIX):
                downloading.append({"folder": folder, "file": name[:-len(PART_SUFFIX)], "part": name, "size_bytes": files[name][0], "size_gb": round(files[name][0] / 1e9, 2),
                                    "modified": _iso(files[name][1])})
        groups: dict[tuple[str, str], list[str]] = {}
        for name in files:
            if not name.lower().endswith(".gguf"):
                continue
            m = _SHARD.match(name)
            groups.setdefault((m["stem"], m["total"]) if m else (name, ""), []).append(name)
        total = unused = 0
        for key, names in sorted(groups.items()):
            names.sort()
            size = sum(files[n][0] for n in names)
            users = sorted({pid for n in names for pid in used.get(os.path.realpath(Path(folder) / n), ())})
            row = {"folder": folder, "file": names[0], "kind": "mmproj" if "mmproj" in names[0].lower() else "model",
                   "size_bytes": size, "size_gb": round(size / 1e9, 2), "shards": len(names), "used_by": users,
                   "modified": _iso(max(files[n][1] for n in names))}
            if len(names) > 1:
                row["files"] = names
            rows.append(row)
            total += size
            unused += 0 if users else size
        trash_listed, trash_files = _listing(Path(folder) / TRASH_DIR)
        trash = sum(s for s, _ in trash_files.values()) if trash_listed else 0
        try:
            usage = shutil.disk_usage(folder)
            free, volume = usage.free, usage.total
        except OSError:
            free = volume = None
        folder_rows.append({"path": folder, "readable": readable, "models_bytes": total, "unused_bytes": unused,
                            "trash_bytes": trash, "trash_files": len(trash_files) if trash_listed else 0, "free_bytes": free, "volume_bytes": volume})
    return {"folders": folder_rows, "models": rows, "downloading": downloading, "missing": missing}


def folder_of(presets: dict[str, Preset], folder: str) -> Path | None:
    """The folder as the node knows it, only when one of the presets lists it: nothing outside them is ever read or written by a model recipe or job."""
    return Path(folder) if any(folder == f for p in presets.values() for f in p.folders) else None


def checksum(path: Path, progress=lambda done, total: None, chunk: int = 8 * 1024 * 1024) -> str:
    """SHA-256 of a file, read in chunks (a model is many GB); `progress(done, total)` is called about every 512 MB."""
    total = path.stat().st_size
    h, done, mark = hashlib.sha256(), 0, 0
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
            done += len(block)
            if done - mark >= 512 * 1024 * 1024:
                mark = done
                progress(done, total)
    return h.hexdigest()


class HashCache:
    """`{path: {size, mtime_ns, sha256}}` in one JSON file (the node's own state, never inside a model folder). A file that changed size or time has no entry any more."""

    def __init__(self, path: Path | None):
        self.path, self._lock = path, threading.Lock()
        self._data: dict = {}
        if path is not None:
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                self._data = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                self._data = {}

    def get(self, file: Path) -> str | None:
        try:
            st = file.stat()
        except OSError:
            return None
        with self._lock:
            e = self._data.get(str(file))
        if isinstance(e, dict) and e.get("size") == st.st_size and e.get("mtime_ns") == st.st_mtime_ns and re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256"))):
            return e["sha256"]
        return None

    def put(self, file: Path, sha256: str) -> None:
        if self.path is None:
            return
        try:
            st = file.stat()
        except OSError:
            return
        with self._lock:
            self._data[str(file)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256}
            try:                                                        # a failed write only means the hash is computed again next time
                write_json(self.path, self._data)
            except OSError:
                pass


def share_files(presets: dict[str, Preset]) -> list[dict]:
    """The model files the node's own door may serve: `[{folder, file, path, size_bytes}]`, one per file name (the first folder wins)."""
    out, seen = [], set()
    for folder in dict.fromkeys(f for p in presets.values() for f in p.folders):
        try:
            entries = sorted(Path(folder).iterdir())
        except OSError:
            continue
        for p in entries:
            try:
                if p.is_symlink() or not p.is_file() or not MODEL_FILE.fullmatch(p.name) or p.name in seen:
                    continue
                out.append({"folder": folder, "file": p.name, "path": p, "size_bytes": p.stat().st_size})
                seen.add(p.name)
            except OSError:
                continue
    return out

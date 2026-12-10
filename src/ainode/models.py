"""The model files on this machine, as far as the presets show them.

The node does not search the disk: it looks only in the folders the owner wrote in the presets (`folders`), directly inside each one (a model
file never sits in a sub-folder, a preset's `file` has no directories). For each `.gguf` it says how big it is and which presets use it, so
"what can I clean up?" has an answer. A model split in shards (`name-00001-of-00003.gguf`) is one model; a `--mmproj /models/<file>` in a preset's
`args` counts as a use of that file. A file no preset uses is `used_by: []`, never a reason by itself to remove it (it may be something the owner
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
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from .presets import Preset

PART_SUFFIX = ".part"                           # a model file still being copied in: `<name>.gguf.part`
TRASH_DIR = "_to_delete"                         # inside a model folder: where `model_trash` puts a file the owner may delete by hand
_SHARD = re.compile(r"^(?P<stem>.+)-(?P<n>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)
MODEL_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+()-]{0,200}\.gguf", re.I)       # a plain file name: no directories, no spaces


def _mmproj_files(args: list[str]) -> list[str]:
    """The file names a preset gives to --mmproj (`/models/<name>`; anything else is not in the model folder and is ignored)."""
    found = []
    for i, a in enumerate(args):
        value = a.split("=", 1)[1] if a.startswith("--mmproj=") else (args[i + 1] if a == "--mmproj" and i + 1 < len(args) else None)
        if value and value.startswith("/models/") and "/" not in value[len("/models/"):]:
            found.append(value[len("/models/"):])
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


def scan(presets: dict[str, Preset]) -> dict:
    folders = list(dict.fromkeys(f for p in presets.values() for f in p.folders))
    used: dict[tuple[str, str], set[str]] = {}          # (folder, file name) -> presets that use it
    missing = []
    for p in (p for p in presets.values() if not p.is_command):
        home = next((f for f in p.folders if (Path(f) / p.file).is_file()), None)
        if home is None:
            missing.append({"preset": p.id, "file": p.file, "folders": list(p.folders)})
            continue
        for name in [p.file, *_mmproj_files(p.args)]:
            used.setdefault((home, name), set()).add(p.id)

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
            users = sorted({pid for n in names for pid in used.get((folder, n), ())})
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
                fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".")
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self._data, f)
                os.replace(tmp, self.path)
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

"""Looking for model files: every `.gguf` under the folders the owner named, with what its header says about it.

The folders are the ones the presets list plus `model_folders` in config.yaml; the walk goes `depth` levels down (a model kept in `llama/qwen/` is found), never
into a link to another folder, a hidden folder or `_to_delete`. Nothing outside those folders is read, and nothing is changed. Each file's header (architecture,
quantisation, context length ...) is read once and remembered with the file's size and time in a small JSON file, so asking again costs nothing; a changed file is read again.
A model split in shards (`name-00001-of-00003.gguf`) is one entry, described by its first part.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Callable

from . import gguf
from .models import PART_SUFFIX, TRASH_DIR

MAX_FILES = 2000                              # a search that finds more is cut here and says so (`truncated`)
_SHARD = re.compile(r"^(?P<stem>.+)-(?P<n>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


_QUANT_IN_NAME = re.compile(r"(?<![A-Za-z0-9])(IQ[1-4]_[A-Z]{1,3}|Q[2-8]_K(?:_[SML]|_XL)?|Q[2-8]_[01]|BF16|F16|F32|MXFP4|TQ[12]_0)(?![A-Za-z0-9])", re.I)


def quant_in_name(file: str) -> str | None:
    """The quantisation the file name states (`...-IQ3_S-mtp.gguf` -> IQ3_S), or None. Names are what people read; the header's own `file_type` can be a generic
    one (a custom quantisation often says BF16 there), so the name wins when it says something."""
    m = _QUANT_IN_NAME.search(file)
    return m.group(1).upper() if m else None


class HeaderCache:
    """path -> the header read from it, valid while the file keeps its size and time. A missing or damaged file is an empty cache."""

    def __init__(self, path: Path | None, reader: Callable[[str], dict] = gguf.read_header):
        self.path, self._reader = Path(path) if path else None, reader
        self._lock = threading.Lock()
        self._entries: dict | None = None
        self.dirty = False

    def _load(self) -> dict:
        if self._entries is None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8")) if self.path else {}
            except (OSError, ValueError):
                data = {}
            self._entries = data if isinstance(data, dict) else {}
        return self._entries

    def header(self, path: str, size: int, mtime: float) -> dict:
        with self._lock:
            entries = self._load()
            hit = entries.get(path)
            if isinstance(hit, dict) and hit.get("size") == size and hit.get("mtime") == mtime and isinstance(hit.get("header"), dict) \
                    and hit.get("v") == gguf.READER_VERSION:                  # an entry written by an older reader (it missed keys) is read again
                return hit["header"]
        header = self._reader(path)
        with self._lock:
            self._load()[path] = {"size": size, "mtime": mtime, "header": header, "v": gguf.READER_VERSION}
            self.dirty = True
        return header

    def save(self, keep: set[str]) -> None:
        """Write the cache (only the files seen in this search, so a removed model does not stay in it forever); memory only when there is no file."""
        with self._lock:
            if not self.path:
                return
            entries = {p: e for p, e in self._load().items() if p in keep}
            if not self.dirty and len(entries) == len(self._load()):
                return                                                  # nothing new and nothing to forget
            try:
                fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".modelheaders-")
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(entries, f)
                os.replace(tmp, self.path)
                self._entries, self.dirty = entries, False
            except OSError:
                pass                                                   # the answers are still right in memory


def _walk(root: Path, depth: int):
    """(directory, [(name, size, mtime)]) for `root` and the folders under it, `depth` levels down."""
    stack = [(root, 0)]
    while stack:
        folder, level = stack.pop()
        files, subs = [], []
        try:
            with os.scandir(folder) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if level < depth and not e.name.startswith(".") and e.name != TRASH_DIR:
                                subs.append(Path(e.path))
                        elif e.is_file():
                            st = e.stat()
                            files.append((e.name, st.st_size, st.st_mtime))
                    except OSError:
                        continue
        except OSError:
            yield folder, None
            continue
        yield folder, files
        stack.extend((s, level + 1) for s in sorted(subs, reverse=True))


def search(roots: list[tuple[str, str]], depth: int, cache: HeaderCache, used: dict[tuple[str, str], set[str]]) -> dict:
    """roots: [(folder, "preset" | "config")]. `used` maps (folder, file name) to the presets that use that file.
    {"folders": [{path, from, readable}], "models": [...], "truncated": bool}."""
    folder_rows, models, seen, keep, truncated = [], [], set(), set(), False
    for root, origin in roots:
        readable = False
        for folder, files in _walk(Path(root), depth):
            if str(folder) == root:
                readable = files is not None
            if files is None:
                continue
            groups: dict[tuple[str, str], list[tuple[str, int, float]]] = {}
            for name, size, mtime in files:
                if not name.lower().endswith(".gguf") or name.lower().endswith(".gguf" + PART_SUFFIX):
                    continue
                m = _SHARD.match(name)
                groups.setdefault((m["stem"], m["total"]) if m else (name, ""), []).append((name, size, mtime))
            for _key, parts in sorted(groups.items()):
                parts.sort()
                first = parts[0]
                full = str(folder / first[0])
                if full in seen:
                    continue
                seen.add(full)
                if len(models) >= MAX_FILES:
                    truncated = True
                    continue
                keep.add(full)
                head = cache.header(full, first[1], first[2])
                size = sum(p[1] for p in parts)
                users = sorted({pid for p in parts for pid in used.get((str(folder), p[0]), ())})
                row = {"path": full, "folder": str(folder), "file": first[0], "kind": "mmproj" if "mmproj" in first[0].lower() else "model",
                       "size_bytes": size, "size_gb": round(size / 1e9, 2), "shards": len(parts), "used_by": users, "in_preset_folder": str(folder) == root and origin == "preset",
                       "header_ok": bool(head.get("ok")), "header_why": head.get("why")}
                for k in ("architecture", "name", "size_label", "quant", "context_length", "layers", "experts", "mtp_layers"):
                    row[k] = head.get(k)
                named = quant_in_name(first[0])
                if named:
                    row["quant_header"], row["quant"] = head.get("quant"), named
                models.append(row)
        folder_rows.append({"path": root, "from": origin, "readable": readable})
    cache.save(keep)
    return {"folders": folder_rows, "models": models, "truncated": truncated}

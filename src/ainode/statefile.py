"""The small files the node keeps next to config.yaml, written so that a power cut leaves the old file or the new one, never half of one; the end of a log, read without reading all of it;
and the archive, the folder where a log that has grown goes to stay: the node only ever adds files to it."""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

PRIVATE = 0o600                                 # the node's own state: nobody else needs it
READABLE = 0o644
SET_ASIDE = "_to_delete"                         # inside the archive: files the owner agreed to give up and may delete by hand
_BLOCK = 64 * 1024


def write_text(path: Path | str, text: str, mode: int = PRIVATE, encoding: str = "utf-8") -> None:
    """Through a temporary file in the same folder and a rename. Raises OSError, and then nothing has changed and no temporary file is left."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path | str, data, mode: int = PRIVATE, **dumps) -> None:
    write_text(path, json.dumps(data, **dumps), mode)


def archived(path: Path | str, folder: Path | str) -> list[Path]:
    """The earlier parts of `path` in the archive, oldest first: by their number, because the date in the name is only as right as the clock was."""
    path = Path(path)
    name = re.compile(rf"{re.escape(path.stem)}-(\d+)-[\d-]+{re.escape(path.suffix)}")
    try:
        found = [(int(m[1]), p) for p in Path(folder).iterdir() if (m := name.fullmatch(p.name))]
    except OSError:                                          # no archive yet, or one that cannot be read
        return []
    return [p for _, p in sorted(found)]


def archive(path: Path | str, folder: Path | str) -> Path:
    """Move `path` into the archive as `<name>-<number>-<date>`, never over another file. Raises OSError."""
    path, folder = Path(path), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    before = [*archived(path, folder), *archived(path, folder / SET_ASIDE)]        # a number is never used twice: a file set aside can come back
    n = max((int(p.stem[len(path.stem) + 1:].split("-")[0]) for p in before), default=0) + 1
    target = folder / f"{path.stem}-{n:04d}-{time.strftime('%Y-%m-%d')}{path.suffix}"
    if target.exists():
        raise FileExistsError(errno.EEXIST, "already in the archive", str(target))
    shutil.move(str(path), str(target))                      # the archive may be on another disk
    return target


def _row_time(line: str) -> str | None:
    """When a line of a log was written: `ts` in the audit log, `time` in the speed tests."""
    try:
        row = json.loads(line)
    except ValueError:
        return None
    found = (row.get("ts") or row.get("time")) if isinstance(row, dict) else None
    return found if isinstance(found, str) else None


def describe(path: Path) -> dict:
    """Name, size and the first and last date of a log, read from its two ends."""
    with path.open(encoding="utf-8", errors="replace") as f:
        first = f.readline()
    return {"file": path.name, "size_bytes": path.stat().st_size, "from": _row_time(first), "to": next((t for x in reversed(last_lines(path, 5)) if (t := _row_time(x))), None)}


def archive_files(folder: Path | str) -> list[dict]:
    """What a folder of the archive holds, by name; files only, links left out."""
    try:
        return [describe(p) for p in sorted(Path(folder).iterdir()) if p.is_file() and not p.is_symlink()]
    except FileNotFoundError:
        return []


def set_aside(name: str, folder: Path | str) -> Path:
    """Move one file of the archive into its `_to_delete`: nothing is deleted, and moving it back undoes it. Raises ValueError for a name that is not a file there, OSError."""
    folder = Path(folder)
    source = folder / name
    if not name or name != Path(name).name or name in (".", "..") or source.is_symlink() or not source.is_file():
        raise ValueError(f"{name!r} is not a file of the archive")
    target = folder / SET_ASIDE / name
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(errno.EEXIST, "already set aside", str(target))
    os.rename(source, target)
    return target


def ends_with_newline(path: Path | str) -> bool:
    """False when the last line was cut short by a power loss: what is added next must start on a line of its own. True for no file or an empty one."""
    try:
        with open(path, "rb") as f:
            if not f.seek(0, os.SEEK_END):
                return True
            f.seek(-1, os.SEEK_END)
            return f.read(1) == b"\n"
    except FileNotFoundError:
        return True


def append_line(path: Path | str, text: str) -> None:
    """Add one line (without its newline) to a log. After a line cut short by a power loss it starts on a line of its own, so only the cut one is lost. Raises OSError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = "" if ends_with_newline(path) else "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{start}{text}\n")


def last_lines(path: Path | str, n: int) -> list[str]:
    """The last `n` lines, oldest first, reading only the end of the file; [] when there is no file."""
    try:
        with open(path, "rb") as f:
            at, data = f.seek(0, os.SEEK_END), b""
            while at > 0 and data.count(b"\n") <= n:
                step = min(_BLOCK, at)
                at -= step
                f.seek(at)
                data = f.read(step) + data
    except FileNotFoundError:
        return []
    lines = data.decode("utf-8", "replace").split("\n")                       # not splitlines(): it also cuts at U+2028 and others, which JSON leaves inside a line
    return (lines if lines[-1] else lines[:-1])[-n:] if n > 0 else []

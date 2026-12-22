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
    before = archived(path, folder)
    n = int(before[-1].stem[len(path.stem) + 1:].split("-")[0]) + 1 if before else 1
    target = folder / f"{path.stem}-{n:04d}-{time.strftime('%Y-%m-%d')}{path.suffix}"
    if target.exists():
        raise FileExistsError(errno.EEXIST, "already in the archive", str(target))
    shutil.move(str(path), str(target))                      # the archive may be on another disk
    return target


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
    return data.decode("utf-8", "replace").splitlines()[-n:] if n > 0 else []

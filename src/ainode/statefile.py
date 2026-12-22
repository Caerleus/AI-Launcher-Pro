"""The small files the node keeps next to config.yaml, written so that a power cut leaves the old file or the new one, never half of one; and the end of a log, read without reading all of it."""
from __future__ import annotations

import json
import os
import tempfile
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

"""Append-only record of every call, whichever door it came through (MCP, REST, CLI).

The file is moved to the archive when it passes `max_bytes` and a new one starts; nothing in the archive is ever deleted by the node. A line that cannot be read (a power cut in the
middle of a write) is left out of `tail`, never an error. A line that cannot be written (a full disk) goes to the process's own log instead, and `problem` says so: stopping a model or
turning the machine off must work on a full disk too.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

from .statefile import archive, archived, last_lines

log = logging.getLogger(__name__)
_SECRET_WORDS = ("token", "password", "secret", "key", "authorization")
MAX_TAIL = 500


def _redact(value):
    if isinstance(value, dict):
        return {k: ("***" if any(w in str(k).lower() for w in _SECRET_WORDS) else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


class AuditLog:
    def __init__(self, path: Path, max_bytes: int = 0, archive_dir: Path | None = None):
        """`max_bytes` 0, or no archive = one file for ever."""
        self.path, self.max_bytes, self.archive_dir = Path(path), max_bytes, archive_dir
        self.problem: str | None = None                      # why the last line could not be written (None: it was)
        self._lock = threading.Lock()
        self._checked_end = False                            # the first line written looks whether the last one of an earlier run was cut short

    def _rotate(self) -> None:
        if not self.max_bytes or self.archive_dir is None or not self.path.exists() or self.path.stat().st_size < self.max_bytes:
            return
        try:
            archive(self.path, self.archive_dir)
        except OSError as e:                                 # the line matters more than the size of the file
            log.warning("the audit log could not be moved to the archive %s: %s", self.archive_dir, e.strerror or e)

    def _append(self, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rotate()
        with self.path.open("ab+") as f:
            if not self._checked_end:
                if f.seek(0, os.SEEK_END):
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        text = "\n" + text                   # the cut line stays by itself: this one must be readable
                self._checked_end = True
            f.write(text.encode("utf-8"))

    def record(self, *, source: str, action: str, args: dict, ok: bool, error: str | None = None, client: str | None = None) -> None:
        line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source": source, "action": action}
        if client:
            line["client"] = client                     # the address the call came from (REST and MCP over HTTP)
        line.update({"args": _redact(args), "ok": ok})
        if error:
            line["error"] = error
        text = json.dumps(line, ensure_ascii=False, default=str)
        with self._lock:
            try:
                self._append(text + "\n")
                self.problem = None
            except OSError as e:
                self.problem, self._checked_end = f"the audit log {self.path} cannot be written ({e.strerror or e}): the lines go to the node's own log", False
                log.error("audit log not written (%s): %s", e.strerror or e, text)

    def warnings(self) -> list[str]:
        return [self.problem] if self.problem else []

    def tail(self, n: int = 50) -> list[dict]:
        n = max(1, min(n, MAX_TAIL))
        lines = last_lines(self.path, n)
        if len(lines) < n and self.archive_dir is not None and (before := archived(self.path, self.archive_dir)):       # the file was archived a moment ago
            lines = last_lines(before[-1], n - len(lines)) + lines
        out = []
        for text in lines:
            try:
                row = json.loads(text)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
        return out

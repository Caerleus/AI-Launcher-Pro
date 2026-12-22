"""Append-only record of every call, whichever door it came through (MCP, REST, CLI).

The file is moved to the archive when it passes `max_bytes` and a new one starts; nothing in the archive is ever deleted by the node. A line that cannot be read (a power cut in the
middle of a write) is left out of `tail`, never an error. A line that cannot be written (a full disk) goes to the process's own log instead, and `problem` says so: stopping a model or
turning the machine off must work on a full disk too.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Iterator

from .statefile import archive, archived, ends_with_newline, last_lines

log = logging.getLogger(__name__)
_SECRET_WORDS = ("token", "password", "secret", "key", "authorization")
MAX_TAIL = 500
PERIODS = {"day": 10, "month": 7, "year": 4}                # how much of a timestamp names the period


def _redact(value):
    if isinstance(value, dict):
        return {k: ("***" if any(w in str(k).lower() for w in _SECRET_WORDS) else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _kind(name: str, source: str | None) -> str:
    """What a line is counted under: the action, or the action with (job) for the end of a job and (step) for one step of it; the job's own id never makes a kind of its own."""
    base = name.split(".")[0]
    return f"{base} (step)" if re.search(r"\.step\d+$", name) else f"{base} (job)" if source == "job" else name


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
        if not self._checked_end:
            text = text if ends_with_newline(self.path) else "\n" + text       # a cut line stays by itself: this one must be readable
            self._checked_end = True
        with self.path.open("ab") as f:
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

    def _every_line(self) -> Iterator[str]:
        files = [*(archived(self.path, self.archive_dir) if self.archive_dir is not None else []), self.path]
        for path in files:
            try:
                with path.open(encoding="utf-8", errors="replace") as f:
                    yield from f
            except FileNotFoundError:
                continue

    def history(self, *, since: str = "", until: str = "", action: str = "", contains: str = "", failed_only: bool = False, by: str = "month",
                skip: Callable[[dict], bool] = lambda row: False, limit: int = 50) -> dict:
        """The whole log, archive included: how many calls of each action in each period, and the newest rows that match. `since` and `until` are the beginning of a timestamp
        ("2026-12", "2026-12-05"), both included; `action` also finds the results of its jobs ("preset_load_start" finds "preset_load_start.<job>")."""
        counts: dict[str, dict[str, dict[str, int]]] = {}
        rows: deque[dict] = deque(maxlen=max(1, min(limit, MAX_TAIL)))
        matched, first, last = 0, None, None
        needle = contains.lower()
        for text in self._every_line():
            if (action and action not in text) or (needle and needle not in text.lower()):      # cheap, before the line is read as JSON
                continue
            try:
                row = json.loads(text)
            except ValueError:
                continue
            if not isinstance(row, dict) or not isinstance(ts := row.get("ts"), str) or not isinstance(name := row.get("action"), str):
                continue
            base = name.split(".")[0]
            if ts[:len(since)] < since or (until and ts[:len(until)] > until) or (action and action not in (name, base)) or (failed_only and row.get("ok")) or skip(row):
                continue
            matched, first, last = matched + 1, first or ts, ts
            entry = counts.setdefault(ts[:PERIODS[by]], {}).setdefault(_kind(name, row.get("source")), {"calls": 0, "failed": 0})
            entry["calls"] += 1
            entry["failed"] += not row.get("ok")
            rows.append(row)
        return {"matched": matched, "first": first, "last": last, "counts": counts, "rows": list(rows)}

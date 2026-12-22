"""A short memory of the machine for the page's curves: a few numbers every few seconds.

The readings live in RAM; with a `path` each one is also appended to a JSON-lines file, so a restart of the node (or of the machine) finds the recent past again.
Only the last `max_points` readings are kept, in RAM and in the file (which is rewritten from time to time to drop the older ones). A line that cannot be read is skipped
and a failing write is ignored: the history is a convenience and never stops the node. Nothing leaves the machine.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from .statefile import READABLE, write_text
from .trend import Trend

MAX_POINTS = 720                           # one hour at 5 s, five hours at 25 s: the oldest points are dropped


class History:
    def __init__(self, interval: float, max_points: int = MAX_POINTS, clock: Callable[[], float] = time.time, path: Path | str | None = None, trend: Trend | None = None):
        self.interval, self._clock = interval, clock
        self.max_points = max_points
        self.trend = trend                                  # the hourly summary, kept for good
        self.path = Path(path) if path else None
        self._points: deque[tuple[float, dict]] = deque(maxlen=max_points)
        self._lock = threading.Lock()
        self._waiting_for: float | None = None              # the clock is behind the readings of the file (a board without a battery, before NTP): the time of the last one
        self._appended = 0                                  # lines added to the file since it was last rewritten
        if self.path:
            self._load()

    def _load(self) -> None:
        """Read the file back: only the readings still inside the window (max_points readings long), then rewrite it so it holds just those. When the last reading is later than now it is
        the clock that is wrong, not the file: nothing is loaded or rewritten, and `record` comes back here once the clock has passed it."""
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        cutoff = self._clock() - self.max_points * self.interval
        now, last = self._clock(), None
        self._points.clear()
        for line in lines:
            try:
                row = json.loads(line)
                t, values = float(row["t"]), row["v"]
            except (ValueError, KeyError, TypeError):
                continue
            last = t
            if isinstance(values, dict) and cutoff <= t <= now and (not self._points or t >= self._points[-1][0]):
                self._points.append((t, {k: v for k, v in values.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}))
        self._waiting_for = last if last is not None and last > now else None
        if self._waiting_for is not None:
            self._points.clear()
        elif len(self._points) != len(lines):
            self._rewrite()

    def _rewrite(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_text(self.path, "".join(json.dumps({"t": round(t, 1), "v": v}, separators=(",", ":")) + "\n" for t, v in self._points), READABLE)
            self._appended = 0
        except OSError:
            pass

    def record(self, values: dict) -> None:
        clean = {k: v for k, v in values.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        with self._lock:
            now = self._clock()
            if self._waiting_for is not None and now >= self._waiting_for:
                self._load()                                # the clock is right again
            self._points.append((now, clean))
            if self.trend is not None and self._waiting_for is None and self.trend.due(now):
                self.trend.update(self._points, now)
            if self.path:
                if self._appended >= self.max_points and self._waiting_for is None:       # the file holds about twice the window: rewrite it with the window only
                    self._rewrite()
                else:
                    try:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        with self.path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"t": round(now, 1), "v": clean}, separators=(",", ":")) + "\n")
                        self._appended += 1
                    except OSError:
                        pass

    def series(self, minutes: int = 60) -> dict:
        """{"interval": seconds between samples, "t": [timestamps], "series": {name: [value or None per timestamp]}}"""
        cutoff = self._clock() - max(1, minutes) * 60
        with self._lock:
            points = [p for p in self._points if p[0] >= cutoff]
        names = sorted({k for _, v in points for k in v})
        return {"interval": self.interval, "t": [round(t, 1) for t, _ in points], "series": {n: [v.get(n) for _, v in points] for n in names}}


class Sampler:
    """Calls `read()` every `interval` seconds on a daemon thread and records what it returns. A failing read is skipped, never fatal."""

    def __init__(self, read: Callable[[], dict], history: History, sleep: Callable[[float], None] | None = None):
        self.read, self.history = read, history
        self._stop = threading.Event()
        self._sleep = sleep
        self._thread: threading.Thread | None = None

    def step(self) -> None:
        try:
            self.history.record(self.read())
        except Exception:
            pass

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="ainode-history", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.step()
            if self._sleep:
                self._sleep(self.history.interval)
            else:
                self._stop.wait(self.history.interval)

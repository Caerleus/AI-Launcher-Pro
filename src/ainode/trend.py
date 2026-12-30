"""The long memory of the machine: one line per hour, kept for good, so that a change over weeks or years can be seen.

The history (history.py) keeps every reading, but only for some hours. When an hour is over, its readings become the lowest, average and highest value of each series, in one JSON line.
The line is made from the history itself, so an hour cut in two by a restart is still whole, and the hours the node was off have no line. An hour that does not come after the last
line written is never written again: a clock that has gone back adds nothing. Lines written while the clock was ahead stop this only for `doubt_hours`: then
the hours since are written, and those lines are left out of what is read.
`cards` says which card (its own serial) was behind each GPU number, because a card can move to another slot or another machine; null when the node started during that hour.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable

from .clockdoubt import ClockDoubt
from .statefile import ends_with_newline, last_lines

HOUR = 3600
PERIODS = {"hour": 13, "day": 10, "month": 7, "year": 4}                # how much of the line's date names the period


class Trend:
    def __init__(self, path: Path | str, cards: Callable[[], dict] = dict, clock: Callable[[], float] = time.time, doubt_hours: float = 6):
        self.path, self._cards, self._started = Path(path), cards, clock()
        self._clock, self._doubt = clock, ClockDoubt(doubt_hours)
        self._seen: int | None = None                                    # the hour of the last look: one look per hour is enough

    def due(self, now: float) -> bool:
        return self._seen != int(now // HOUR)

    def _last_written(self) -> int:
        for line in reversed(last_lines(self.path, 5)):
            if (row := _row(line)) is not None:
                return int(row["t"] // HOUR)
        return -1

    def _last_before(self, hour: int) -> int:
        """The latest hour in the whole file that is not after `hour`."""
        with self.path.open(encoding="utf-8", errors="replace") as f:
            return max((h for line in f if (row := _row(line)) is not None and (h := int(row["t"] // HOUR)) <= hour), default=-1)

    def update(self, points: Iterable[tuple[float, dict]], now: float) -> None:
        """Write the hours that are over and not written yet. A failed write is tried again at the next hour: the readings are still in the history."""
        self._seen = int(now // HOUR)
        try:
            after, hours = self._last_written(), {}
            if self._doubt.waiting(self._seen * HOUR, after * HOUR):
                return
            if after > self._seen:
                after = self._last_before(self._seen)
            for t, values in points:
                if after < (hour := int(t // HOUR)) < self._seen:
                    hours.setdefault(hour, []).append(values)
            if not hours:
                return
            cut = not ends_with_newline(self.path)                       # half a line, from a power cut: it stays by itself
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(("\n" if cut else "") + "".join(self._line(h, hours[h]) for h in sorted(hours)))
        except OSError:
            pass

    def _line(self, hour: int, rows: list[dict]) -> str:
        found: dict[str, list[float]] = {}
        for values in rows:
            for name, value in values.items():
                found.setdefault(name, []).append(value)
        row = {"t": hour * HOUR, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(hour * HOUR)), "n": len(rows),
               "cards": self._cards() if hour * HOUR >= self._started else None,
               "v": {k: [min(v), round(sum(v) / len(v), 2), max(v), len(v)] for k, v in found.items()}}
        return json.dumps(row, separators=(",", ":")) + "\n"

    def read(self, since: str = "", until: str = "", series: str = "", by: str = "day", limit: int = 100) -> dict:
        """`periods` (the newest `limit`), `hours` with readings in each, and for every series whose name contains `series` its min, avg and max per period (null: no reading).
        `cards`: the serial behind each GPU number, one entry each time it changed."""
        periods: dict[str, dict] = {}
        cards: list[dict] = []
        now = self._clock()
        try:
            lines = self.path.open(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            lines = None
        if lines is not None:
            with lines:
                for line in lines:
                    if (row := _row(line)) is None or row["t"] > now:
                        continue
                    when = row["time"]
                    if when[:len(since)] < since or (until and when[:len(until)] > until):
                        continue
                    if row.get("cards") and (not cards or cards[-1]["cards"] != row["cards"]):
                        cards.append({"from": when, "cards": row["cards"]})
                    period = periods.setdefault(when[:PERIODS[by]], {"hours": 0, "v": {}})
                    period["hours"] += 1
                    for name, (low, mean, high, n) in row["v"].items():
                        if series in name:
                            old = period["v"].setdefault(name, [low, 0.0, high, 0])
                            old[0], old[1], old[2], old[3] = min(old[0], low), old[1] + mean * n, max(old[2], high), old[3] + n
        shown = sorted(periods)[-limit:]
        names = sorted({n for p in shown for n in periods[p]["v"]})
        cell = lambda p, n: periods[p]["v"].get(n)                                      # noqa: E731
        return {"by": by, "total_periods": len(periods), "periods": shown, "hours": [periods[p]["hours"] for p in shown], "cards": cards,
                "series": {n: {"min": [c[0] if (c := cell(p, n)) else None for p in shown], "avg": [round(c[1] / c[3], 1) if (c := cell(p, n)) else None for p in shown],
                               "max": [c[2] if (c := cell(p, n)) else None for p in shown]} for n in names}}


def _row(line: str) -> dict | None:
    """A line of the file, or None when it is not one (cut by a power loss)."""
    try:
        row = json.loads(line)
        ok = isinstance(row["t"], (int, float)) and isinstance(row["time"], str) and all(len(v) == 4 and v[3] > 0 for v in row["v"].values())
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return row if ok else None

"""Cards that get too hot, and alarms that must not be forgotten.

`HeatWatch` judges the readings the history takes anyway (every few seconds), so a peak is seen even when nobody is looking at that moment:
  * `hot`: a card at `hot_c` or more in `hot_readings` readings of the last `window_s` seconds, whatever cools it. A short job heats a card in peaks: they do not have to be in a row;
  * `fan_low`: a card at `fan_low_temp_c` or more while its OWN fan stays under `fan_low_duty_pct` for `fan_low_for_s` seconds (a driver's automatic mode that lets it cook). Only for
    the cards named in `own_fan`: a passive card reports a fan too, which is not there.

`AlertMemory` keeps every critical alarm for some hours after it is over, with when it was and how high it went, and writes its beginning and its end in the audit log (it reads them back
after a restart). An alarm that comes and goes is one alarm until it has been quiet for `quiet_s`.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, fields
from typing import Callable, Iterable

from .alerts import warning

AUDIT_ACTION = "node_alert"
_LIMITS = {"hot_c": (40, 120), "hot_readings": (1, 100), "window_s": (30, 86400), "fan_low_temp_c": (30, 120), "fan_low_duty_pct": (1, 100), "fan_low_for_s": (0, 3600), "fan_low_crit_c": (30, 120)}


@dataclass(frozen=True)
class HeatSettings:
    hot_c: int = 90
    hot_readings: int = 3
    window_s: int = 600
    fan_low_temp_c: int = 70
    fan_low_duty_pct: int = 30
    fan_low_for_s: int = 60
    fan_low_crit_c: int = 85                 # a card this hot with its fan low is critical, below it a warning
    own_fan: tuple[str, ...] = ()            # numbers of `gpus:` that have a fan of their own


def parse_settings(raw, gpus: Iterable[str]) -> HeatSettings:
    """The `gpu_heat:` block of config.yaml; ValueError says what to fix. None = every default."""
    if raw is None:
        return HeatSettings()
    if not isinstance(raw, dict) or (unknown := sorted(set(map(str, raw)) - {f.name for f in fields(HeatSettings)})):
        raise ValueError(f"gpu_heat: unknown key(s) {', '.join(unknown)}" if isinstance(raw, dict) else "gpu_heat must be a mapping (hot_c, own_fan, ...)")
    values = dict(raw)
    for key, (low, high) in _LIMITS.items():
        v = values.get(key, low)
        if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
            raise ValueError(f"gpu_heat.{key} must be a whole number between {low} and {high}")
    own, known = values.pop("own_fan", []), set(gpus)
    if not isinstance(own, list) or any(str(g) not in known for g in own):
        raise ValueError(f"gpu_heat.own_fan must be a list of the numbers in gpus: ({', '.join(sorted(known)) or 'none here'})")
    return HeatSettings(**values, own_fan=tuple(str(g) for g in own))


@dataclass(frozen=True)
class Alarm:
    level: str
    text: str
    value: float | None = None               # what the text is about, to keep the worst one


class HeatWatch:
    def __init__(self, settings: HeatSettings):
        self.s = settings
        self._temps: dict[str, deque[tuple[float, float]]] = {}
        self._low_since: dict[str, float] = {}

    def judge(self, t: float, cards: dict[str, dict]) -> dict[str, Alarm]:
        """`cards`: GPU number -> {temp_c, fan_pct, fan_auto} of this moment; a value nobody could read is None."""
        s, out = self.s, {}
        for card, now in cards.items():
            temp, duty = now.get("temp_c"), now.get("fan_pct")
            seen = self._temps.setdefault(card, deque())
            if seen and t < seen[-1][0]:                          # the clock went back: the older readings mean nothing now
                seen.clear()
                self._low_since.pop(card, None)
            if temp is not None:
                seen.append((t, temp))
            while seen and seen[0][0] < t - s.window_s:
                seen.popleft()
            fan = f"; its own fan is at {duty:.0f} %" + (", left to the driver" if now.get("fan_auto") else "") if duty is not None else ""
            hot = [v for _, v in seen if v >= s.hot_c]
            if len(hot) >= s.hot_readings:
                out[f"gpu{card}.hot"] = Alarm("crit", f"GPU {card} was at {s.hot_c} C or more in {len(hot)} of the last {len(seen)} readings, highest {max(hot):.0f} C{fan}", max(hot))
            if temp is None or duty is None or temp < s.fan_low_temp_c or duty >= s.fan_low_duty_pct:
                self._low_since.pop(card, None)
            elif t - self._low_since.setdefault(card, t) >= s.fan_low_for_s:
                out[f"gpu{card}.fan_low"] = Alarm("crit" if temp >= s.fan_low_crit_c else "warn", f"GPU {card} is at {temp:.0f} C{fan}: it needs a faster fan (fans/README.md)", temp)
        return out


def _is_event(e) -> bool:
    """A line of the audit log as `_write` made it: anything else is left out, it must never keep the node from starting."""
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)                     # noqa: E731
    return (isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("alarm", "level", "text")) and all(number(e.get(k)) for k in ("first", "last", "times"))
            and (e.get("value") is None or number(e["value"])))


class AlertMemory:
    def __init__(self, keep_s: float, quiet_s: float, write: Callable[[dict, bool], None], clock: Callable[[], float] = time.time):
        """`write(event, over)` puts a line in the audit log; `keep_s` 0 = nothing is remembered."""
        self.keep_s, self.quiet_s, self._write, self._clock = keep_s, quiet_s, write, clock
        self._events: dict[str, dict] = {}
        self._now: dict[str, Alarm] = {}
        self._lock = threading.Lock()

    def see(self, alarms: dict[str, Alarm]) -> None:
        """Every alarm there is at this moment."""
        t, lines = self._clock(), []
        with self._lock:
            self._now = dict(alarms)
            for key, a in alarms.items():
                e = self._events.get(key)
                if e is None or not e["open"]:
                    old = e if e is not None and t - e["last"] <= self.keep_s else None
                    e = self._events[key] = {"alarm": key, "level": a.level, "text": a.text, "value": a.value, "first": old["first"] if old else t, "last": t, "times": (old["times"] if old else 0) + 1, "open": True}
                    if old and old["value"] is not None and (a.value is None or old["value"] > a.value):
                        e.update(text=old["text"], value=old["value"], level=old["level"])
                    lines.append((dict(e), False))
                e["last"] = t
                if a.value is None or e["value"] is None or a.value >= e["value"]:
                    e.update(text=a.text, value=a.value)
                if a.level == "crit":
                    e["level"] = "crit"
            for key, e in list(self._events.items()):
                if e["open"] and not 0 <= t - e["last"] <= self.quiet_s:              # also when the clock went back
                    e["open"] = False
                    lines.append((dict(e), True))
                if not e["open"] and not 0 <= t - e["last"] <= max(self.keep_s, self.quiet_s):
                    del self._events[key]
        for line in lines:
            self._write(*line)

    def restore(self, events: Iterable[dict]) -> None:
        """What the audit log says of the last hours, oldest first, after a restart."""
        with self._lock:
            for e in events:
                if _is_event(e) and 0 <= self._clock() - e["last"] <= self.keep_s and e["alarm"] not in self._now:
                    self._events[e["alarm"]] = {"value": None, **e, "open": False}

    def recent(self) -> list[dict]:
        """The alarms of the last `keep_s`, newest first; `now` says whether one is there at this moment."""
        t = self._clock()
        with self._lock:
            kept = [{**{k: v for k, v in e.items() if k != "open"}, "now": key in self._now} for key, e in self._events.items() if 0 <= t - e["last"] <= self.keep_s]
        return sorted(kept, key=lambda e: -e["last"])

    def warnings(self, now_of: Callable[[str], bool] = lambda key: True) -> list[str]:
        """What is there now (only the keys `now_of` accepts: the others are said by whoever found them), and what is over but not to be forgotten."""
        with self._lock:
            out = [warning(a.text, a.level) for key, a in self._now.items() if now_of(key)]
        at = lambda s: time.strftime("%d/%m %H:%M", time.localtime(s))                              # noqa: E731
        return out + [f"over now, seen between {at(e['first'])} and {at(e['last'])}: {e['text']}" for e in self.recent() if not e["now"] and e["level"] == "crit"]

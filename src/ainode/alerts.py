"""How serious a warning is. A warning stays plain text for whoever reads it; the ones that cannot wait are `Critical`, so nobody has to guess it from the words."""
from __future__ import annotations

from typing import Iterable


class Critical(str):
    """A warning that needs attention now (a fan that stands still, a card stuck at low clocks, a disk almost full)."""


def warning(text: str, level: str) -> str:
    return Critical(text) if level == "crit" else text


def level_of(warnings: Iterable[str], alarms: Iterable[str] = ()) -> str:
    """`ok`, `warn` or `crit` for a whole list. `alarms` are the sensors' own (a fan at 0 RPM): always critical."""
    warnings = list(warnings)
    if any(isinstance(w, Critical) for w in warnings) or any(True for _ in alarms):
        return "crit"
    return "warn" if warnings else "ok"

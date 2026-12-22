"""The fans, as the node sees them: it only READS the state file the fan daemon (fans/ainode-fans, installed with `install.sh --with-fans`) writes.

The node never sets a fan. The daemon runs as root on its own and the node's user cannot make it write anywhere: the node reads one JSON file
and reports it. No daemon (the default) is not an error: nothing is reported and nothing warns. A daemon that has stopped updating its file,
a fan that is told to run and does not turn (or far slower than the speed it measured at 100 %), a sensor that cannot be read: these warn.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from .alerts import Critical, warning


class FansReader:
    def __init__(self, path: Path | None, max_age_s: float, clock: Callable[[], float] = time.time):
        self.path, self.max_age_s, self.clock = path, max_age_s, clock

    def _load(self) -> tuple[dict[str, Any] | None, str | None]:
        """(state, why not): the daemon's last state, or the reason there is none."""
        if self.path is None:
            return None, "fan state reading is turned off in config.yaml (fans_state_file is empty)"
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None, "no fan daemon is running on this node (install it with install.sh --with-fans, see fans/README.md)"
        except (OSError, ValueError) as e:
            return None, f"the fan state file cannot be read: {e}"
        if not isinstance(raw, dict) or not isinstance(raw.get("fans"), list) or not isinstance(raw.get("time"), (int, float)):
            return None, "the fan state file is not in the format of this node's daemon"
        return raw, None

    def report(self) -> dict[str, Any]:
        """What node_fans returns: the sensors, every fan with its duty and speed, the alerts, and whether the daemon is alive."""
        state, why = self._load()
        if state is None:
            return {"available": False, "note": why, "fans": [], "sensors": {}, "alerts": []}
        age = max(0.0, self.clock() - state["time"])
        stale = age > self.max_age_s
        alerts = [a for a in state.get("alerts", []) if isinstance(a, dict) and isinstance(a.get("message"), str)]
        return {"available": True, "stale": stale, "age_s": round(age, 1), "dry_run": bool(state.get("dry_run")), "interval_s": state.get("interval_s"),
                "fans": state["fans"], "sensors": state.get("sensors", {}), "alerts": alerts,
                "level": "crit" if stale or any(a.get("level") == "crit" for a in alerts) else "warn" if alerts else "ok"}

    def warnings(self) -> list[str]:
        """For node_status: nothing without a daemon; a line when the daemon stopped updating, and one per alert it raised."""
        state, _ = self._load()
        if state is None:
            return []
        out = []
        age = self.clock() - state["time"]
        if age > self.max_age_s:
            out.append(Critical(f"fan daemon: its state is {age:.0f} s old (more than {self.max_age_s:.0f} s): it has stopped and the fans are not being controlled by it"))
        out += [warning(f"fan daemon: {a['message']}", a.get("level", "warn")) for a in state.get("alerts", []) if isinstance(a, dict) and isinstance(a.get("message"), str)]
        return out

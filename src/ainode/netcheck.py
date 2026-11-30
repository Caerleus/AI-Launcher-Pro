"""A slow, honest check of the network: is the LAN reachable, and does the internet (with DNS) work, and WHEN was that last true.

Two separate checks, because some nodes are deliberately not connected to the internet. Each can be switched off from the page (it then stops
measuring) and back on in the page's settings. One reading every `interval` seconds (15 minutes by default), never more often.
"""
from __future__ import annotations

import json
import os
import re
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

NAMES = ("lan", "internet")
HOST_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")       # no leading "-": it would be read as an option by ping


def valid_host(value: object) -> bool:
    return isinstance(value, str) and bool(HOST_RE.match(value))


def gateway_from_route(text: str) -> str | None:
    """The default gateway in the text of /proc/net/route (little-endian hex), or None."""
    for line in text.splitlines()[1:]:
        f = line.split()
        if len(f) >= 3 and f[1] == "00000000" and int(f[3], 16) & 2:
            try:
                return socket.inet_ntoa(bytes.fromhex(f[2])[::-1])
            except (ValueError, OSError):
                return None
    return None


class Prefs:
    """The owner's on/off choices made on the page (a tiny JSON file next to the config; the config gives the defaults)."""

    def __init__(self, path: Path, defaults: dict[str, bool]):
        self.path, self.defaults = Path(path), dict(defaults)
        self._lock = threading.Lock()

    def get(self) -> dict[str, bool]:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        return {k: saved[k] if isinstance(saved, dict) and isinstance(saved.get(k), bool) else v for k, v in self.defaults.items()}

    def set(self, changes: dict) -> dict[str, bool]:
        bad = [k for k, v in changes.items() if k not in self.defaults or not isinstance(v, bool)]
        if bad or not changes:
            raise ValueError("settings can only be true or false, for: " + ", ".join(self.defaults))
        with self._lock:
            now = {**self.get(), **changes}
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".prefs-")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(now, f)
            os.replace(tmp, self.path)
        return now


class NetworkMonitor:
    def __init__(self, interval: int, prefs: Prefs, check_lan: Callable[[], tuple[bool, str, str]], check_internet: Callable[[], tuple[bool, str, str]],
                 clock: Callable[[], float] = time.time):
        self.interval, self.prefs, self._clock = interval, prefs, clock
        self._checks = {"lan": check_lan, "internet": check_internet}
        self._state: dict[str, dict] = {n: {"target": None, "checked_at": None, "ok": None, "reason": None, "last_ok_at": None, "last_fail_at": None, "fails_in_a_row": 0} for n in NAMES}
        self._lock = threading.Lock()
        self._stop, self._wake = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None

    def step(self, only: tuple[str, ...] = NAMES) -> None:
        enabled = self.prefs.get()
        for name in only:
            if not enabled.get(f"network_{name}"):
                continue
            try:
                ok, target, reason = self._checks[name]()
            except Exception as e:                                       # a broken check must not stop the others
                ok, target, reason = False, "", f"the check itself failed: {e}"
            now = self._clock()
            with self._lock:
                s = self._state[name]
                s.update(target=target, checked_at=now, ok=ok, reason=None if ok else reason)
                s["last_ok_at" if ok else "last_fail_at"] = now
                s["fails_in_a_row"] = 0 if ok else s["fails_in_a_row"] + 1

    def status(self) -> dict:
        enabled = self.prefs.get()
        with self._lock:
            checks = [{"name": n, "enabled": enabled[f"network_{n}"], **self._state[n]} for n in NAMES]
        return {"interval_seconds": self.interval, "checks": checks}

    def warnings(self) -> list[str]:
        """Only a failure seen twice in a row (a single missed reading is not news)."""
        out = []
        for c in self.status()["checks"]:
            if c["enabled"] and c["fails_in_a_row"] >= 2:
                out.append(f"{c['name']} check failed {c['fails_in_a_row']} times in a row ({c['reason']}); last good reading: "
                           + (time.strftime("%H:%M", time.localtime(c["last_ok_at"])) if c["last_ok_at"] else "none since the node started"))
        return out

    def poke(self) -> None:
        """A setting changed: measure again now (switching a check off needs nothing: step() skips it)."""
        self._wake.set()

    def start(self) -> None:
        if self._thread is None and self.interval:
            self._thread = threading.Thread(target=self._run, name="ainode-network", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.step()
            self._wake.wait(self.interval)                              # a settings change wakes it early: it measures again and the 15 minutes start over
            self._wake.clear()


def check_internet(host: str, resolver=socket.getaddrinfo, connector=socket.create_connection) -> tuple[bool, str, str]:
    target = f"{host}:443"
    try:
        infos = resolver(host, 443, type=socket.SOCK_STREAM)
    except OSError as e:
        return False, target, f"DNS cannot resolve {host} ({e})"
    try:
        connector(infos[0][4][:2], timeout=3.0).close()
    except OSError as e:
        return False, target, f"DNS works but {target} does not answer ({e})"
    return True, target, ""

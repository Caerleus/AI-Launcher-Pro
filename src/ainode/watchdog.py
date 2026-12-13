"""A node that stops answering must leave a trace, and may restart itself.

Two small pieces, both driven by the config (`log_file`, `watchdog_seconds`, `watchdog_failures`, `watchdog_exit`):

* `log_config` gives uvicorn a rotating log file next to the config, so a node started by the Windows scheduled task (which has no console to read)
  still writes what it did.
* `Watchdog` asks the node's own /health every few seconds from a separate thread. After `failures` misses in a row it writes the stack of every
  thread to the log (that is what shows where the node is stuck), and when `exit_on_hang` is on it ends the process so the scheduled task starts a new one.
"""
from __future__ import annotations

import copy
import faulthandler
import logging
import os
import ssl
import threading
import time
import urllib.request

log = logging.getLogger("ainode.watchdog")

LOG_BYTES = 1_000_000
LOG_FILES = 3
EXIT_CODE = 3                        # not 0: the scheduled task restarts a process that ended with an error
PROBE_TIMEOUT = 5.0


def probe_url(bind: str, port: int, tls: bool) -> str:
    """The address the node answers on from this machine (a wildcard bind is reached through the loopback)."""
    host = "127.0.0.1" if bind in ("0.0.0.0", "", "::") else bind
    return f"{'https' if tls else 'http'}://{host}:{port}/health"


def log_config(base: dict, path) -> dict:
    """uvicorn's own logging setup plus a rotating file on its loggers. `base` is uvicorn.config.LOGGING_CONFIG; it is copied, not changed."""
    cfg = copy.deepcopy(base)
    cfg["formatters"]["file"] = {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}
    cfg["handlers"]["file"] = {"class": "logging.handlers.RotatingFileHandler", "filename": str(path), "maxBytes": LOG_BYTES,
                               "backupCount": LOG_FILES, "encoding": "utf-8", "formatter": "file"}
    for name in ("uvicorn", "uvicorn.access"):
        cfg["loggers"][name]["handlers"] = list(cfg["loggers"][name].get("handlers", [])) + ["file"]
    cfg["loggers"]["ainode"] = {"handlers": ["file", "default"], "level": "INFO", "propagate": False}
    return cfg


class Watchdog(threading.Thread):
    def __init__(self, url: str, interval: float, failures: int, exit_on_hang: bool, dump_path=None,
                 fetch=None, sleep=time.sleep, exit_fn=os._exit):
        super().__init__(name="watchdog", daemon=True)
        self.url, self.interval, self.failures, self.exit_on_hang = url, interval, failures, exit_on_hang
        self.dump_path = dump_path
        self._fetch = fetch or self._http
        self._sleep, self._exit = sleep, exit_fn
        self.misses = 0
        self._halt = threading.Event()

    def _http(self) -> bool:
        context = ssl._create_unverified_context() if self.url.startswith("https") else None       # the node's own certificate, asked on its own address
        with urllib.request.urlopen(self.url, timeout=PROBE_TIMEOUT, context=context) as r:
            return r.status == 200

    def check(self) -> None:
        """One look. Returns normally; ends the process when it has been stuck for `failures` looks and `exit_on_hang` is on."""
        try:
            ok = bool(self._fetch())
        except Exception as e:                       # a timeout, a refused connection, a reset: all mean "not answering"
            ok, why = False, f"{type(e).__name__}: {e}"
        else:
            why = "answered but not with 200"
        if ok:
            if self.misses >= self.failures:
                log.warning("the node answers again after %d missed checks", self.misses)
            self.misses = 0
            return
        self.misses += 1
        log.warning("health check %d of %d missed (%s): %s", self.misses, self.failures, self.url, why)
        if self.misses != self.failures:
            return
        log.error("the node does not answer on its own address; the stack of every thread follows")
        self._dump()
        if self.exit_on_hang:
            log.error("ending the process (exit code %d) so the scheduled task starts it again", EXIT_CODE)
            logging.shutdown()
            self._exit(EXIT_CODE)

    def _dump(self) -> None:
        if not self.dump_path:
            faulthandler.dump_traceback(all_threads=True)
            return
        with open(self.dump_path, "a", encoding="utf-8") as f:
            f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} threads\n")
            f.flush()
            faulthandler.dump_traceback(file=f, all_threads=True)

    def run(self) -> None:
        self._sleep(self.interval)                   # the server needs a moment to open its port
        while not self._halt.is_set():
            self.check()
            self._sleep(self.interval)

    def stop(self) -> None:
        self._halt.set()

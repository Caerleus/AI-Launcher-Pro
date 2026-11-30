"""The node as a Windows service: starts at boot, before anyone logs on, and is restarted when it stops by itself.

pywin32's service machinery needs a post-install step (pythonservice.exe and its DLLs copied to System32) that does not work reliably in a venv,
so this module talks to the Service Control Manager directly through ctypes (advapi32) and keeps no dependency beyond the standard library.

The service process is a thin supervisor. It starts the real node (`ainode serve`) as a child process, restarts it with a growing pause if it dies
(for example when the network card has no address yet at boot and the bind fails), and stops it when Windows asks the service to stop.
Everything the child prints goes to `service.log` next to the config.

It runs under the base Python (not the venv's python.exe, which is a launcher that starts the real interpreter as a child: the Service Control Manager
only talks to the process it started). scripts/ainode_service.py adds the venv's site-packages to the path before importing this module.

Run it by hand for a test, in a console:  python scripts\\ainode_service.py --console C:\\...\\config.yaml
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

SERVICE_NAME = "AI-Launcher-Pro"
DISPLAY_NAME = "AI-Launcher-Pro node"
DESCRIPTION = "AI-Launcher-Pro node: reads this machine and loads models on request, over the private network (MCP and REST)."
LOG_LIMIT_BYTES = 5 * 1024 * 1024
# site.addsitedir (not PYTHONPATH): only a site directory has its .pth files read, and pywin32's .pth is what makes `import pywintypes` (needed by the mcp package on Windows) work
CHILD_CODE = "import sys, site; site.addsitedir(sys.argv[2]); from ainode.cli import main; sys.exit(main(['serve', '--config', sys.argv[1]]))"


def child_command(config: str | Path, site_packages: str | Path, python: str | None = None) -> list[str]:
    return [python or sys.executable, "-c", CHILD_CODE, str(config), str(site_packages)]


def site_packages_of(target: str | Path) -> Path:
    """The venv's site-packages for a node installed in `target` (Windows layout)."""
    return Path(target) / "venv" / "Lib" / "site-packages"


class Supervisor:
    """Keeps one child process running until `stop()`. `run()` blocks; `stop()` may be called from another thread (the service control handler)."""

    def __init__(self, command: Sequence[str], log_path: Path, env: dict | None = None, backoff: Sequence[float] = (2, 5, 10, 30, 60),
                 healthy_after: float = 60.0, sleep: Callable[[float], None] | None = None, grace: float = 8.0, on_event: Callable[[str], None] | None = None):
        self.command, self.log_path, self.env = list(command), Path(log_path), env
        self.backoff, self.healthy_after, self.grace = tuple(backoff), healthy_after, grace
        self._stop = threading.Event()
        self._sleep = sleep or (lambda s: self._stop.wait(s))
        self._child: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.starts = 0
        self.on_event = on_event or (lambda message: None)

    def _open_log(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists() and self.log_path.stat().st_size > LOG_LIMIT_BYTES:
            self.log_path.replace(self.log_path.with_suffix(".log.1"))
        return open(self.log_path, "ab", buffering=0)

    def _start(self, log) -> subprocess.Popen:
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        env = {**os.environ, **(self.env or {})}
        return subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags)

    def run(self) -> int:
        """-> 0 after a requested stop. Never returns while the node can be restarted."""
        failures = 0
        with self._open_log() as log:
            while not self._stop.is_set():
                started = time.monotonic()
                with self._lock:
                    if self._stop.is_set():
                        break
                    self._child = self._start(log)
                    self.starts += 1
                self.on_event(f"node started (pid {self._child.pid}, start {self.starts})")
                code = self._child.wait()
                if self._stop.is_set():
                    break
                lived = time.monotonic() - started
                failures = 0 if lived >= self.healthy_after else failures + 1
                pause = self.backoff[min(failures, len(self.backoff)) - 1] if failures else self.backoff[0]
                message = f"node exited with code {code} after {lived:.0f}s: starting it again in {pause:g}s"
                self.on_event(message)
                log.write(f"\n[service] {message}\n".encode())
                self._sleep(pause)
        return 0

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            child = self._child
        if child is None or child.poll() is not None:
            return
        try:                                                  # uvicorn ends cleanly on Ctrl+Break (Windows) or SIGTERM
            if os.name == "nt":
                os.kill(child.pid, signal.CTRL_BREAK_EVENT)
            else:
                child.terminate()
            child.wait(timeout=self.grace)
        except (OSError, subprocess.TimeoutExpired):
            child.kill()
            child.wait(timeout=5)


def supervisor_for(config: str | Path, target: str | Path | None = None) -> Supervisor:
    config = Path(config).resolve()
    target = Path(target) if target else config.parent
    return Supervisor(child_command(config, site_packages_of(target)), config.parent / "service.log")


# ── the Service Control Manager (Windows only) ────────────────────────────────────────────────────────────────────
def run_as_service(config: str | Path, target: str | Path | None = None) -> int:      # pragma: no cover - needs the Service Control Manager
    import ctypes
    from ctypes import wintypes as wt

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    STOPPED, START_PENDING, STOP_PENDING, RUNNING = 1, 2, 3, 4
    ACCEPT_STOP_SHUTDOWN = 0x1 | 0x4
    CONTROL_STOP, CONTROL_SHUTDOWN, CONTROL_INTERROGATE = 1, 5, 4

    class Status(ctypes.Structure):
        _fields_ = [(n, wt.DWORD) for n in ("type", "state", "accepted", "exit_code", "specific_exit_code", "checkpoint", "wait_hint")]

    Handler = ctypes.WINFUNCTYPE(wt.DWORD, wt.DWORD, wt.DWORD, wt.LPVOID, wt.LPVOID)
    Main = ctypes.WINFUNCTYPE(None, wt.DWORD, ctypes.POINTER(wt.LPWSTR))

    class TableEntry(ctypes.Structure):
        _fields_ = [("name", wt.LPWSTR), ("proc", Main)]

    advapi.RegisterServiceCtrlHandlerExW.restype = wt.HANDLE
    advapi.RegisterServiceCtrlHandlerExW.argtypes = [wt.LPCWSTR, Handler, wt.LPVOID]
    advapi.SetServiceStatus.argtypes = [wt.HANDLE, ctypes.POINTER(Status)]
    state = {"handle": None, "checkpoint": 0}
    supervisor = supervisor_for(config, target)

    def report(current: int, exit_code: int = 0, hint: int = 0) -> None:
        state["checkpoint"] = 0 if current in (RUNNING, STOPPED) else state["checkpoint"] + 1
        status = Status(0x10, current, 0 if current in (START_PENDING, STOP_PENDING) else ACCEPT_STOP_SHUTDOWN, exit_code, 0, state["checkpoint"], hint)
        advapi.SetServiceStatus(state["handle"], ctypes.byref(status))

    def handler(control, event_type, event_data, context):
        if control in (CONTROL_STOP, CONTROL_SHUTDOWN):
            report(STOP_PENDING, hint=15000)
            threading.Thread(target=supervisor.stop, daemon=True).start()
        elif control == CONTROL_INTERROGATE:
            report(RUNNING)
        return 0

    def service_main(argc, argv):
        state["handle"] = advapi.RegisterServiceCtrlHandlerExW(SERVICE_NAME, handler_ref, None)
        report(START_PENDING, hint=10000)
        report(RUNNING)
        supervisor.run()
        report(STOPPED)

    handler_ref, main_ref = Handler(handler), Main(service_main)
    table = (TableEntry * 2)(TableEntry(SERVICE_NAME, main_ref), TableEntry(None, ctypes.cast(None, Main)))
    if not advapi.StartServiceCtrlDispatcherW(table):
        error = ctypes.get_last_error()
        sys.stderr.write(f"could not connect to the Service Control Manager (error {error}); "
                         f"this program is started by Windows as a service. To test it in a console use --console.\n")
        return 1
    return 0


def main(argv: Sequence[str]) -> int:
    args = list(argv)
    console = "--console" in args
    args = [a for a in args if a != "--console"]
    if len(args) != 1:
        sys.stderr.write("usage: ainode_service.py [--console] <path to config.yaml>\n")
        return 2
    if console:
        supervisor = supervisor_for(args[0])
        supervisor.on_event = lambda m: print(f"[service] {m}", flush=True)
        try:
            return supervisor.run()
        except KeyboardInterrupt:
            supervisor.stop()
            return 0
    return run_as_service(args[0])

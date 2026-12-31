"""The single place where the node runs external commands.

Arguments are always a list (never a shell string, never shell=True). Every other module goes
through an Executor, so tests swap in a fake and nothing else needs to be mocked.
"""
from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import dataclass
from typing import Protocol, Sequence

TIMED_OUT = 124                                     # exit code of a command stopped by its timeout (the one of `timeout`)


class CommandError(Exception):
    """The command could not even be attempted (bad arguments)."""


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class Executor(Protocol):
    def run(self, argv: Sequence[str], timeout: float = 30.0) -> CommandResult: ...


def check_argv(argv: Sequence[str]) -> tuple[str, ...]:
    if isinstance(argv, (str, bytes)):
        raise CommandError("command must be a list of arguments, not a string")
    out = tuple(argv)
    if not out or any(not isinstance(a, str) or "\x00" in a for a in out):
        raise CommandError("command must be a non-empty list of text arguments without NUL characters")
    return out


KILL_GRACE = 5.0                                 # seconds to collect the last output of a command that was stopped


def _text(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


def _stop_tree(p: subprocess.Popen) -> None:
    """Kill a command and everything it started (it leads a process group of its own; on Windows taskkill follows the children)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=KILL_GRACE)
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass                                     # already gone, or run by root through sudo: not ours to stop


class SubprocessExecutor:
    def run(self, argv: Sequence[str], timeout: float = 30.0) -> CommandResult:
        argv = check_argv(argv)
        try:
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, shell=False, start_new_session=True)
        except FileNotFoundError:
            return CommandResult(argv, 127, "", f"command not found: {argv[0]}")
        except OSError as e:                             # not executable, a folder, arguments too long ...: an answer like the others, never a crash of the caller
            return CommandResult(argv, 126, "", f"cannot run {argv[0]}: {e.strerror or e}")
        try:
            out, err = p.communicate(timeout=timeout)
            return CommandResult(argv, p.returncode, _text(out), _text(err))
        except subprocess.TimeoutExpired as e:
            return self._timed_out(p, argv, timeout, e)
        except BaseException:                            # Ctrl-C in the CLI: the command is in a group of its own and did not get it
            _stop_tree(p)
            raise
        finally:
            for pipe in (p.stdout, p.stderr):
                if pipe:
                    pipe.close()

    @staticmethod
    def _timed_out(p: subprocess.Popen, argv: tuple[str, ...], timeout: float, e: subprocess.TimeoutExpired) -> CommandResult:
        """What was printed until then is kept: it often says why the command was slow."""
        out, err, code = e.output, e.stderr, p.poll()
        if code is not None:                             # the command itself had ended: a program it left in the background was holding the output open, and goes on
            note = f"finished, but a program left in the background kept the output open for {timeout:g}s: send its output to a file"
        else:
            note, code = f"timed out after {timeout:g}s", TIMED_OUT
            _stop_tree(p)
            try:
                out, err = p.communicate(timeout=KILL_GRACE)
            except subprocess.TimeoutExpired as late:    # something escaped the group and still holds the output
                out, err = late.output, late.stderr
        text = _text(err)
        return CommandResult(argv, code, _text(out), text + ("\n" if text and not text.endswith("\n") else "") + note)

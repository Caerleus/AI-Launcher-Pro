"""The single place where the node runs external commands.

Arguments are always a list (never a shell string, never shell=True). Every other module goes
through an Executor, so tests swap in a fake and nothing else needs to be mocked.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Protocol, Sequence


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


class SubprocessExecutor:
    def run(self, argv: Sequence[str], timeout: float = 30.0) -> CommandResult:
        argv = check_argv(argv)
        try:
            p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, shell=False, stdin=subprocess.DEVNULL)
        except FileNotFoundError:
            return CommandResult(argv, 127, "", f"command not found: {argv[0]}")
        except subprocess.TimeoutExpired:
            return CommandResult(argv, 124, "", f"timed out after {timeout:g}s")
        except OSError as e:                             # not executable, a folder, arguments too long ...: an answer like the others, never a crash of the caller
            return CommandResult(argv, 126, "", f"cannot run {argv[0]}: {e.strerror or e}")
        return CommandResult(argv, p.returncode, p.stdout, p.stderr)

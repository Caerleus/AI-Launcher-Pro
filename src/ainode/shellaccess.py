"""Level 3, the free shell: what the owner is shown, what he types, and the two lines it writes into config.yaml.

`ainode shell --enable` prints RISKS, asks for the word ACCETTO and only then writes `shell_access: true`, `shell_risk_accepted: "<date> <user>"` and,
when an end time was asked for, `shell_access_until`. Nothing else turns it on: the web page never writes the configuration.
"""
from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ACCEPT_WORD = "ACCETTO"            # Italian for "I accept": typed in capitals, nothing else counts
KEYS = ("shell_access", "shell_risk_accepted", "shell_access_until")

RISKS_TEXT = """\
SHELL ACCESS FOR AN AI: READ THIS BEFORE YOU ACCEPT

If you turn this on, anyone who holds this node's token (an MCP client, an AI assistant, a script) can run ANY command on this machine, as the user the
node runs as, with no plan and no approval step in between. That user can read and delete its own files, stop services, use the network and install software.

  * An AI can be wrong, and it can be misled by text it reads (a web page, a file, a model's answer) that tells it to run something.
  * Whoever steals the token gets a shell on this machine. Keep the node on a private network and the token file private.
  * Every command is written in full to the audit log (audit.jsonl), so do not put secrets in commands.
  * sudo works only where this user's sudoers allows it without a password; the node does not add any.
  * You take the risk. You can end it at any time: `ainode shell --disable`, or set an end time now so it stops by itself."""

RISKS = RISKS_TEXT + f"\nType {ACCEPT_WORD} to accept, or anything else to cancel: "


class ShellAccessError(Exception):
    pass


def parse_until(text: str, now: datetime | None = None) -> datetime:
    """'90m', '4h', '2d' (from now) or a date and time such as 2026-11-20T18:30."""
    now = now or datetime.now().astimezone()
    m = re.fullmatch(r"\s*(\d+)\s*([mhd])\s*", text or "")
    if m:
        n = int(m.group(1))
        if n < 1:
            raise ShellAccessError("the duration must be at least 1")
        unit = {"m": "minutes", "h": "hours", "d": "days"}[m.group(2)]
        return now + timedelta(**{unit: n})
    try:
        when = datetime.fromisoformat(text.strip())
    except (ValueError, AttributeError):
        raise ShellAccessError("--until takes a duration such as 90m, 4h or 2d, or a date and time such as 2026-11-20T18:30") from None
    if when.tzinfo is None:
        when = when.astimezone()
    if when <= now:
        raise ShellAccessError("--until is in the past")
    return when


def _rewrite(config_path: Path, drop: tuple[str, ...], add: list[str]) -> None:
    """Remove the uncommented lines of the given keys and append the new ones; comments and the rest of the file stay. The file keeps its owner and mode."""
    text = config_path.read_text(encoding="utf-8")
    kept = [line for line in text.splitlines(keepends=True) if not any(re.match(rf"{k}\s*:", line) for k in drop)]
    body = "".join(kept)
    if body and not body.endswith("\n"):
        body += "\n"
    body += "".join(a + "\n" for a in add)
    mode = config_path.stat().st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(dir=config_path.parent, prefix=".config-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        os.chmod(tmp, mode)
        os.replace(tmp, config_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def enable(config_path: str | Path, who: str, until: datetime | None = None, now: datetime | None = None) -> str:
    """Write the three lines. The caller has already checked the typed word. Returns what was written as `shell_risk_accepted`."""
    path = Path(config_path)
    if not path.is_file():
        raise ShellAccessError(f"no config file at {path}")
    if not re.search(r"^token_sha256\s*:", path.read_text(encoding="utf-8"), re.M):
        raise ShellAccessError(f"this node has no token: run `ainode token --write {path.name}` first (shell access is refused without one)")
    accepted = f"{(now or datetime.now().astimezone()).strftime('%Y-%m-%d %H:%M')} {re.sub(r'[^A-Za-z0-9._-]', '_', who) or 'unknown'}"
    lines = ["shell_access: true", f'shell_risk_accepted: "{accepted}"']
    if until is not None:
        lines.append(f'shell_access_until: "{until.replace(microsecond=0).isoformat()}"')
    _rewrite(path, KEYS, lines)
    return accepted


def disable(config_path: str | Path) -> None:
    path = Path(config_path)
    if not path.is_file():
        raise ShellAccessError(f"no config file at {path}")
    _rewrite(path, KEYS, [])


def describe(cfg, now: datetime | None = None) -> dict:
    """What node_info and the page show. `state` is off, on or expired."""
    now = now or datetime.now().astimezone()
    state = cfg.shell_state(now)
    out = {"state": state}
    if state != "on":
        out["risks"] = RISKS_TEXT.rstrip()           # what the page shows before the owner types ACCETTO: the same text as the terminal
    if cfg.shell_access:
        out["accepted"] = cfg.shell_risk_accepted
        if cfg.shell_until is not None:
            out["until"] = cfg.shell_until.isoformat()
            if state == "on":
                out["minutes_left"] = max(0, int((cfg.shell_until - now).total_seconds() // 60))
    return out

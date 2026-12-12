"""Token tooling: write the token and its hash without copy-paste, and check that they match.

The config is edited as TEXT (never re-serialised) so comments and layout survive. The token goes into a file with mode 0600;
only its SHA-256 goes into the config.
"""
from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import winsys
from .config import ConfigError, hash_token, load_config

log = logging.getLogger(__name__)
_WINDOWS = os.name == "nt"                              # tests switch it to exercise the Windows branch on Linux
DEFAULT_TOKEN_FILE = "token.txt"
DEFAULT_SHARE_FILE = "share_token.txt"                  # the token a neighbour node presents at this node's own door (model_share)
_ACTIVE_LINE = re.compile(r"^token_sha256\s*:")        # top-level and not commented out
_SHARE_LINE = re.compile(r"^share_token_sha256\s*:")


class TokenError(Exception):
    pass


def set_token_line(text: str, token_hash: str, share: bool = False) -> str:
    """Leave exactly one active `token_sha256` (or, for the share token, `share_token_sha256`) line: replace the first, drop the others, or append one when there is none."""
    lines = text.splitlines(keepends=True)
    found = [i for i, line in enumerate(lines) if (_SHARE_LINE if share else _ACTIVE_LINE).match(line)]
    new = f"{'share_token_sha256' if share else 'token_sha256'}: {token_hash}\n"
    if not found:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(new)
    else:
        lines[found[0]] = new
        for i in reversed(found[1:]):
            del lines[i]
    return "".join(lines)


def token_path(config_path: Path, token_file: str | Path | None, share: bool = False) -> Path:
    return Path(token_file) if token_file else Path(config_path).resolve().parent / (DEFAULT_SHARE_FILE if share else DEFAULT_TOKEN_FILE)


@dataclass(frozen=True)
class WriteResult:
    token_file: Path
    config: Path
    token: str


def _write_private(path: Path, data: str, exclusive: bool) -> None:
    flags = os.O_WRONLY | os.O_CREAT | (os.O_EXCL if exclusive else os.O_TRUNC)
    fd = os.open(path, flags, 0o600)
    try:
        if hasattr(os, "fchmod"):                           # POSIX: also when the file already existed with looser permissions (Windows: ACLs, see docs/portability.md)
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            f.write(data)
    finally:
        if fd != -1:
            os.close(fd)
    if _WINDOWS:
        _restrict_on_windows(path)


def _restrict_on_windows(path: Path) -> None:
    """Windows has no 0600: take the inherited rights away and leave the file to this user and SYSTEM. Best effort: a failure is logged, never fatal."""
    user = (os.environ.get("USERDOMAIN", "") + "\\" if os.environ.get("USERDOMAIN") else "") + os.environ.get("USERNAME", "")
    try:
        r = subprocess.run(winsys.private_file_command(str(path), user), capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            log.warning("could not restrict %s to its owner: %s", path, (r.stderr or r.stdout).strip())
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("could not restrict %s to its owner: %s", path, e)


def write_token(config_path: str | Path, token_file: str | Path | None = None, force: bool = False, share: bool = False) -> WriteResult:
    config_path = Path(config_path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as e:
        raise TokenError(f"cannot read {config_path}: {e.strerror}") from None
    target = token_path(config_path, token_file, share)
    if target.exists() and not force:
        raise TokenError(f"{target} already exists: use --force to replace it (the old token stops working)")
    token = secrets.token_urlsafe(32)
    new_text = set_token_line(text, hash_token(token), share)
    try:
        yaml.safe_load(new_text)
    except yaml.YAMLError as e:
        raise TokenError(f"{config_path} would not be valid YAML after the change, nothing written: {e}") from None
    previous = target.read_text(encoding="utf-8") if target.exists() else None
    try:
        _write_private(target, token + "\n", exclusive=previous is None)
    except OSError as e:
        raise TokenError(f"cannot write {target}: {e.strerror}") from None
    try:                                                    # replace the config atomically, keeping its permissions
        mode = stat.S_IMODE(config_path.stat().st_mode)
        fd, tmp = tempfile.mkstemp(dir=config_path.parent, prefix=config_path.name + ".")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(new_text)
        os.chmod(tmp, mode)
        os.replace(tmp, config_path)
    except OSError as e:
        if previous is None:                                # undo, so the token file never disagrees with the config
            target.unlink(missing_ok=True)
        else:
            _write_private(target, previous, exclusive=False)
        raise TokenError(f"cannot update {config_path}: {e.strerror}") from None
    return WriteResult(target, config_path, token)


def check_token(config_path: str | Path, token_file: str | Path | None = None, share: bool = False) -> tuple[bool, str]:
    """(matches, explanation). Never returns the token."""
    try:
        cfg = load_config(config_path)
    except ConfigError as e:
        return False, str(e)
    key = "share_token_sha256" if share else "token_sha256"
    wanted = cfg.share_token_sha256 if share else cfg.token_sha256
    if not wanted:
        return False, f"the config has no {key}" + ("" if share else " (the node runs without a token)")
    target = token_path(Path(config_path), token_file, share)
    try:
        token = target.read_text(encoding="utf-8").strip()
    except OSError:
        return False, f"token file {target} not found or unreadable"
    if hmac.compare_digest(hash_token(token), wanted):
        return True, f"{target} matches the {key} in the config"
    return False, f"{target} does NOT match the {key} in the config"


def token_file_is_open_to_others(path: Path) -> bool:
    try:
        return bool(stat.S_IMODE(path.stat().st_mode) & 0o077)
    except OSError:
        return False

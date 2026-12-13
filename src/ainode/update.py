"""Update the node from its GitHub repo, only when the owner asks (`ainode update --apply`, or the page's Update button): never by itself.

Which repo and branch come from config.yaml (`update_repo`, `update_branch`). `check` asks GitHub for the newest commit and compares it with the one this node runs;
`apply` installs it:
- a git checkout (Linux nodes): `git pull --ff-only`, then the owner restarts the service;
- Windows, installed from a zip or a clone: downloads that commit's source, then a detached PowerShell runs the same `install.ps1` the first install used
  (it stops the node, reinstalls, keeps config.yaml and the token, starts the task again) and writes `.installed_commit` next to config.yaml.
Network and processes go through small functions the tests replace: nothing here needs the internet to be tested.
"""
from __future__ import annotations

import io
import re
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import buildinfo
from .executor import Executor

MARK = ".installed_commit"                        # next to config.yaml: the commit a non-git install was made from
API_COMMIT = "https://api.github.com/repos/{repo}/commits/{ref}"
ARCHIVE = "https://github.com/{repo}/archive/{sha}.zip"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_cache: dict[tuple[str, str], tuple[float, dict]] = {}


class UpdateError(Exception):
    pass


def http_get(url: str, accept: str | None = None, timeout: float = 20.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ainode-update", **({"Accept": accept} if accept else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:                 # noqa: S310 - https URLs built from the config's repo name
        return r.read()


def latest_commit(repo: str, branch: str, fetch: Callable[..., bytes] = http_get) -> str:
    try:
        sha = fetch(API_COMMIT.format(repo=repo, ref=branch), accept="application/vnd.github.sha").decode().strip()
    except Exception as e:                                                  # noqa: BLE001 - any network failure is one message for the owner
        raise UpdateError(f"could not ask GitHub for {repo}@{branch}: {e}") from None
    if not SHA_RE.match(sha):
        raise UpdateError(f"GitHub answered something that is not a commit for {repo}@{branch}")
    return sha


def installed_commit(config, executor: Executor, root: Path | None = None) -> tuple[str | None, str]:
    """(commit, source): the git HEAD of a checkout, else the mark file next to config.yaml, else (None, 'unknown')."""
    info = buildinfo.collect(executor, root)
    if info["source"] == "git":
        return info["commit"], "git"
    base = config.config_file.parent if config.config_file else None
    if base is not None:
        try:
            text = (base / MARK).read_text(encoding="utf-8").split()
        except OSError:
            text = []
        if text and SHA_RE.match(text[0].lower()):
            return text[0].lower(), "mark"
    return None, "unknown"


def check(config, executor: Executor, fetch: Callable[..., bytes] = http_get, root: Path | None = None, *, fresh: bool = False) -> dict:
    """What the node runs, what GitHub has, and whether they differ. Never raises: a failure is `error` and `update_available: None`. Cached for a few minutes."""
    key = (config.update_repo, config.update_branch)
    hit = _cache.get(key)
    if hit and not fresh and time.monotonic() - hit[0] < config.update_check_seconds:
        return hit[1]
    out: dict = {"repo": config.update_repo, "branch": config.update_branch, "installed": None, "latest": None, "source": "unknown", "update_available": None, "error": None}
    try:
        out["latest"] = latest_commit(config.update_repo, config.update_branch, fetch)
        out["installed"], out["source"] = installed_commit(config, executor, root)
        if out["installed"] is None:
            out["error"] = "this node does not know which commit it was installed from: run the update once and it will"
            out["update_available"] = True
        elif out["installed"] == out["latest"]:
            out["update_available"] = False
        elif out["source"] == "git":
            # a checkout that already contains the newest commit (it is ahead) has nothing to take
            contains = executor.run(["git", "-C", str(root or buildinfo.CHECKOUT), "merge-base", "--is-ancestor", out["latest"], "HEAD"], timeout=10.0)
            out["update_available"] = not contains.ok
        else:
            out["update_available"] = True
    except UpdateError as e:
        out["error"] = str(e)
    _cache[key] = (time.monotonic(), out)
    return out


def _script(install_ps1: Path, bind: str, port: int, mark: Path, sha: str, log: Path) -> str:
    """The detached PowerShell: waits for the caller to answer, runs the installer, writes the mark only if it worked. Holds no secret."""
    q = lambda p: "'" + str(p).replace("'", "''") + "'"                     # noqa: E731 - PowerShell single-quoted string
    return "\n".join([
        "$ErrorActionPreference = 'Continue'",
        "Start-Sleep 3",
        f"Set-Location {q(install_ps1.parent.parent)}",
        "$extra = @(); if (Get-Service 'AI-Launcher-Pro' -ErrorAction SilentlyContinue) { $extra = @('-AsService') }",
        f"& powershell -NoProfile -ExecutionPolicy Bypass -File {q(install_ps1)} -Bind {q(bind)} -Port {int(port)} @extra *> {q(log)}",
        f"if ($LASTEXITCODE -eq 0) {{ Set-Content -Path {q(mark)} -Value {q(sha)} -Encoding ASCII }}",
        f"'EXIT ' + $LASTEXITCODE | Add-Content {q(log)}",
        "",
    ])


def _launch_detached(argv: list[str]) -> None:
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(argv, creationflags=flags, close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603


def apply(config, executor: Executor, fetch: Callable[..., bytes] = http_get, *, windows: bool, root: Path | None = None,
          launch: Callable[[list[str]], None] = _launch_detached, workdir: Path | None = None) -> dict:
    """Install the newest commit. Returns what was started; on Windows the node goes down for about a minute, which the page says before it asks."""
    state = check(config, executor, fetch, root, fresh=True)
    if state["error"] and state["latest"] is None:
        raise UpdateError(state["error"])
    sha = state["latest"]
    if state["update_available"] is False:
        return {**state, "started": False, "note": "already up to date"}
    if not windows:
        r = executor.run(["git", "-C", str(root or buildinfo.CHECKOUT), "pull", "--ff-only"], timeout=120.0)
        if state["source"] != "git" or not r.ok:
            raise UpdateError("this node is not a git checkout (or git pull could not fast-forward): update it the way it was installed" if state["source"] != "git" else f"git pull failed: {r.stderr.strip() or r.stdout.strip()}")
        _cache.clear()
        return {**state, "started": True, "note": "the code is updated on disk: restart the service (sudo systemctl restart ainode) to run it"}
    if config.config_file is None:
        raise UpdateError("this node does not know its config file, so it cannot tell the installer where it lives")
    work = Path(tempfile.mkdtemp(prefix="ainode-update-", dir=str(workdir) if workdir else None))
    try:
        data = fetch(ARCHIVE.format(repo=config.update_repo, sha=sha), timeout=180.0)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(work)
    except (OSError, zipfile.BadZipFile) as e:
        raise UpdateError(f"could not download the source of {sha[:7]}: {e}") from None
    found = list(work.glob("*/scripts/install.ps1"))
    if not found:
        raise UpdateError("the downloaded source has no scripts/install.ps1")
    log = work / "update.log"
    script = work / "run-update.ps1"
    script.write_text(_script(found[0], str(config.bind), config.port, config.config_file.parent / MARK, sha, log), encoding="utf-8-sig")
    launch(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", str(script)])
    _cache.clear()
    return {**state, "started": True, "log": str(log),
            "note": f"updating to {sha[:7]}: the node stops and starts again in about a minute; config.yaml and the token are kept. The log is {log}"}

"""Which code this node is really running: the commit, whether files were changed by hand, and how far behind its upstream it is.

`__version__` (raised by hand at a release) is the same on every machine running that release, so two nodes on different code looked identical
(one node ran an older build while another ran a newer one, and nothing said so). This asks git, read-only, with fixed commands through the Executor. Every field is
None when it cannot be known (not a git checkout, git missing, ownership refused): never an error for the whole call.
"""
from __future__ import annotations

import time
from pathlib import Path

from .executor import Executor

CHECKOUT = Path(__file__).resolve().parents[2]          # the folder that holds src/ and pyproject.toml when installed with `pip install -e .`
_CACHE_SECONDS = 10.0
_cache: dict[tuple[str, int], tuple[float, dict]] = {}


def _git(executor: Executor, root: Path, *args: str) -> str | None:
    r = executor.run(["git", "-C", str(root), *args], timeout=10.0)
    return r.stdout.strip() if r.ok else None


def _installed_commit(root: Path) -> str | None:
    """`.installed_commit` is written by the old update script (aggiorna_nodo) on machines that are not a git clone."""
    try:
        text = (root / ".installed_commit").read_text(encoding="utf-8").strip().split()
    except OSError:
        return None
    return text[0] if text and all(c in "0123456789abcdef" for c in text[0].lower()) else None


def collect(executor: Executor, root: Path | None = None) -> dict:
    root = root or CHECKOUT
    info: dict = {"source": None, "commit": None, "commit_short": None, "branch": None, "dirty": None,
                  "behind": None, "ahead": None, "upstream": None}
    commit = _git(executor, root, "rev-parse", "HEAD")
    if commit:
        info.update(source="git", commit=commit, commit_short=commit[:7])
        info["branch"] = _git(executor, root, "rev-parse", "--abbrev-ref", "HEAD")
        status = _git(executor, root, "status", "--porcelain", "--untracked-files=no")
        info["dirty"] = None if status is None else bool(status)
        upstream = _git(executor, root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
        if upstream:
            # counts against what was last fetched: git is never asked to reach the network (the GitHub repo is private and a node has no credentials)
            counts = _git(executor, root, "rev-list", "--left-right", "--count", f"HEAD...{upstream}")
            if counts and len(counts.split()) == 2 and all(p.isdigit() for p in counts.split()):
                info["ahead"], info["behind"] = (int(p) for p in counts.split())
                info["upstream"] = upstream
        return info
    legacy = _installed_commit(root)
    if legacy:
        info.update(source="installed_commit_file", commit=legacy, commit_short=legacy[:7])
    return info


def cached(executor: Executor, root: Path | None = None) -> dict:
    """`collect` at most every few seconds: node_info is polled by the web page."""
    key = (str(root or CHECKOUT), id(executor))
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and now - hit[0] < _CACHE_SECONDS:
        return hit[1]
    value = collect(executor, root)
    _cache[key] = (now, value)
    return value

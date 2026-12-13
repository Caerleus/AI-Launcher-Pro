"""`ainode update`: the check against GitHub and the install, with the network and the processes faked."""
from __future__ import annotations

import io
import zipfile

import pytest

from ainode import update
from ainode.service import PermissionDenied
from ainode.executor import CommandResult
from conftest import FakeExecutor, ok

OLD, NEW = "a" * 40, "b" * 40


def fetch_for(sha: str, calls: list | None = None, archive: bytes = b""):
    def fetch(url, accept=None, timeout=20.0):
        if calls is not None:
            calls.append(url)
        return archive if url.endswith(".zip") else sha.encode()
    return fetch


def zip_with_installer() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("AI-Launcher-Pro-main/scripts/install.ps1", "# installer")
    return buf.getvalue()


@pytest.fixture
def svc(make_service):
    update._cache.clear()
    return make_service(update_check_seconds=600)


def mark(svc, sha):
    (svc.config.config_file.parent / update.MARK).write_text(sha + "\n")


def test_up_to_date_when_the_mark_equals_the_newest_commit(svc, tmp_path):
    mark(svc, NEW)
    r = update.check(svc.config, FakeExecutor(), fetch_for(NEW), tmp_path)
    assert r["update_available"] is False and r["installed"] == NEW and r["source"] == "mark"


def test_update_available_and_the_answer_is_kept_for_a_while(svc, tmp_path):
    mark(svc, OLD)
    calls: list = []
    r1 = update.check(svc.config, FakeExecutor(), fetch_for(NEW, calls), tmp_path)
    r2 = update.check(svc.config, FakeExecutor(), fetch_for(NEW, calls), tmp_path)
    assert r1["update_available"] is True and r1["latest"] == NEW and r2 is r1 and len(calls) == 1
    assert "Caerleus/AI-Launcher-Pro/commits/main" in calls[0]                       # repo and branch come from the config


def test_an_install_that_does_not_know_its_commit_is_offered_the_update(svc, tmp_path):
    r = update.check(svc.config, FakeExecutor(), fetch_for(NEW), tmp_path)
    assert r["update_available"] is True and r["installed"] is None and r["error"]


def test_a_network_failure_is_an_error_in_the_answer_not_an_exception(svc, tmp_path):
    def boom(url, accept=None, timeout=20.0):
        raise OSError("no route")
    r = update.check(svc.config, FakeExecutor(), boom, tmp_path)
    assert r["update_available"] is None and "no route" in r["error"]


def test_a_git_checkout_that_already_has_the_newest_commit_has_nothing_to_take(svc, tmp_path):
    def handler(argv):
        if argv[-2:] == ("rev-parse", "HEAD"):
            return ok(argv, OLD + "\n")
        if "merge-base" in argv:
            return ok(argv)                                                           # the newest commit is an ancestor of HEAD
    r = update.check(svc.config, FakeExecutor(handler=handler), fetch_for(NEW), tmp_path)
    assert r["source"] == "git" and r["update_available"] is False


def test_apply_on_windows_downloads_the_source_and_starts_one_detached_installer(svc, tmp_path):
    mark(svc, OLD)
    launched: list = []
    r = update.apply(svc.config, FakeExecutor(), fetch_for(NEW, archive=zip_with_installer()), windows=True, root=tmp_path, launch=launched.append, workdir=tmp_path)
    assert r["started"] is True and len(launched) == 1 and launched[0][0] == "powershell.exe" and launched[0][-2] == "-File"
    script = open(launched[0][-1], encoding="utf-8-sig").read()
    assert "install.ps1" in script and f"-Bind '{svc.config.bind}'" in script and f"-Port {svc.config.port}" in script
    assert update.MARK in script and NEW in script and "token" not in script.lower()   # the mark is written only after the installer worked; no secret in the file
    assert "$LASTEXITCODE -eq 0" in script


def test_apply_says_so_when_there_is_nothing_to_install(svc, tmp_path):
    mark(svc, NEW)
    launched: list = []
    r = update.apply(svc.config, FakeExecutor(), fetch_for(NEW), windows=True, root=tmp_path, launch=launched.append, workdir=tmp_path)
    assert r["started"] is False and not launched


def test_apply_off_windows_needs_a_git_checkout(svc, tmp_path):
    mark(svc, OLD)
    with pytest.raises(update.UpdateError, match="not a git checkout"):
        update.apply(svc.config, FakeExecutor(), fetch_for(NEW), windows=False, root=tmp_path)


def test_apply_on_a_git_checkout_pulls_fast_forward_only(svc, tmp_path):
    def handler(argv):
        if argv[-2:] == ("rev-parse", "HEAD"):
            return ok(argv, OLD + "\n")
        if argv[:2] == ("git", "-C") and "pull" in argv:
            return ok(argv, "Updating\n")
        if "merge-base" in argv:
            return CommandResult(argv, 1, "", "")                                 # the newest commit is not in HEAD yet
    ex = FakeExecutor(handler=handler)
    r = update.apply(svc.config, ex, fetch_for(NEW), windows=False, root=tmp_path)
    assert r["started"] is True and any(c[-2:] == ("pull", "--ff-only") for c in ex.calls) and "restart" in r["note"]


def test_an_ai_cannot_start_the_update(svc):
    with pytest.raises(PermissionDenied):
        svc.dispatch("update_apply", {}, "mcp")


def test_the_config_checks_the_repo_and_branch(make_service):
    from ainode.config import ConfigError
    for bad in ({"update_repo": "not a repo"}, {"update_repo": 3}, {"update_branch": "a b"}, {"update_check_seconds": 5}):
        with pytest.raises(ConfigError):
            make_service(**bad)

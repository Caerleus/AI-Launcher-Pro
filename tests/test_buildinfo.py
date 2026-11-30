"""Gap 1 of next-steps section 11: node_info says which code the node really runs, and the doctor checks the sudo rules the tools need."""
import socket
import sys

import pytest

from ainode import buildinfo
from ainode.cli import SHUTDOWN_BIN, SHUTDOWN_MESSAGE, run_doctor
from ainode.executor import CommandResult

from conftest import FakeExecutor, ok, write_config

COMMIT = "523c27181a42df3fbb141a21624d11cfebf84401"


def git_handler(*, dirty="", upstream="origin/main", counts="0\t4", commit=COMMIT, branch="main"):
    """A fake `git -C <root> ...`: the answers a real checkout would give (None for a command it does not know)."""
    def handler(argv):
        if argv[0] != "git":
            return None
        args = argv[3:]
        if args[:2] == ("rev-parse", "HEAD"):
            return ok(argv, commit + "\n") if commit else CommandResult(argv, 128, "", "fatal: not a git repository")
        if args[:2] == ("rev-parse", "--abbrev-ref") and args[2] == "HEAD":
            return ok(argv, branch + "\n")
        if args[0] == "status":
            return ok(argv, dirty)
        if args[:2] == ("rev-parse", "--abbrev-ref") and args[2] == "--symbolic-full-name":
            return ok(argv, upstream + "\n") if upstream else CommandResult(argv, 128, "", "fatal: no upstream configured")
        if args[0] == "rev-list":
            return ok(argv, counts + "\n")
        return None
    return handler


def test_clean_checkout_reports_commit_branch_and_distance(tmp_path):
    info = buildinfo.collect(FakeExecutor(handler=git_handler()), tmp_path)
    assert (info["source"], info["commit"], info["commit_short"], info["branch"]) == ("git", COMMIT, "523c271", "main")
    assert info["dirty"] is False
    assert (info["ahead"], info["behind"], info["upstream"]) == (0, 4, "origin/main")


def test_changed_tracked_files_make_it_dirty(tmp_path):
    info = buildinfo.collect(FakeExecutor(handler=git_handler(dirty=" M docs/next-steps.md\n")), tmp_path)
    assert info["dirty"] is True


def test_status_only_looks_at_tracked_files_and_git_never_gets_a_network_command(tmp_path):
    ex = FakeExecutor(handler=git_handler())
    buildinfo.collect(ex, tmp_path)
    status = [c for c in ex.calls if "status" in c][0]
    assert "--untracked-files=no" in status
    assert not [c for c in ex.calls if c[0] == "git" and any(a in ("fetch", "pull", "clone", "ls-remote") for a in c)]
    assert all(c[:3] == ("git", "-C", str(tmp_path)) for c in ex.calls)


def test_no_upstream_leaves_the_distance_empty(tmp_path):
    info = buildinfo.collect(FakeExecutor(handler=git_handler(upstream=None)), tmp_path)
    assert info["commit"] == COMMIT
    assert info["behind"] is None and info["ahead"] is None and info["upstream"] is None


def test_not_a_git_checkout_falls_back_to_installed_commit_file(tmp_path):
    (tmp_path / ".installed_commit").write_text("523c271\n")
    info = buildinfo.collect(FakeExecutor(handler=git_handler(commit="")), tmp_path)
    assert (info["source"], info["commit"], info["dirty"]) == ("installed_commit_file", "523c271", None)


def test_nothing_known_is_all_none_never_an_error(tmp_path):
    info = buildinfo.collect(FakeExecutor(), tmp_path)           # every command fails: "not faked in this test"
    assert info["source"] is None and info["commit"] is None and info["dirty"] is None


def test_garbage_in_installed_commit_file_is_ignored(tmp_path):
    (tmp_path / ".installed_commit").write_text("not a commit; rm -rf /\n")
    assert buildinfo.collect(FakeExecutor(), tmp_path)["commit"] is None


def test_node_info_carries_the_build(make_service):
    svc = make_service(FakeExecutor(handler=git_handler(dirty=" M x\n", counts="2\t0")))
    build = svc.dispatch("node_info", {}, "t")["build"]
    assert (build["commit_short"], build["dirty"], build["ahead"], build["behind"]) == ("523c271", True, 2, 0)
    assert svc.dispatch("node_info", {}, "t")["version"] == "0.2.0"          # the old field stays, unchanged


def test_node_info_without_git_still_answers(make_service):
    build = make_service().dispatch("node_info", {}, "t")["build"]
    assert build["commit"] is None


# ── doctor: the sudo rules the shutdown and suspend tools need ───────────────────────────────────
pytestmark_sudo = pytest.mark.skipif(sys.platform == "win32", reason="no sudo on Windows")


def sudo_handler(allowed, version=""):
    def handler(argv):
        if argv[:3] == ("sudo", "-n", "-l"):
            return ok(argv, "\n".join(argv[3:])) if tuple(argv[3:]) in allowed else CommandResult(argv, 1, "", "sudo: interactive authentication is required")
        if argv[:2] == ("sudo", "--version"):
            return ok(argv, version)
        return None
    return handler


SHUTDOWN = (SHUTDOWN_BIN, "-h", "+1", SHUTDOWN_MESSAGE)
CANCEL = (SHUTDOWN_BIN, "-c")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def checks_by_name(tmp_path, executor, **config):
    path = write_config(tmp_path, port=free_port(), **config)
    return {c.name: c for c in run_doctor(str(path), executor, check_port=False)}


@pytestmark_sudo
def test_doctor_is_quiet_about_sudo_in_read_only(tmp_path):
    assert "sudo" not in checks_by_name(tmp_path, FakeExecutor(), mode="read_only")


@pytestmark_sudo
def test_doctor_ok_when_sudo_allows_shutdown_and_cancel(tmp_path):
    ex = FakeExecutor(handler=sudo_handler({SHUTDOWN, CANCEL}))
    c = checks_by_name(tmp_path, ex, mode="operational")["sudo"]
    assert c.status == "ok"
    asked = [call for call in ex.calls if call[:3] == ("sudo", "-n", "-l")]
    assert asked == [("sudo", "-n", "-l", *SHUTDOWN), ("sudo", "-n", "-l", *CANCEL)]       # it only asks, it never runs shutdown


@pytestmark_sudo
def test_doctor_warns_when_sudo_refuses_and_names_sudo_rs(tmp_path):
    ex = FakeExecutor(handler=sudo_handler(set(), version="sudo-rs 0.2.8\n"))
    c = checks_by_name(tmp_path, ex, mode="operational")["sudo"]
    assert c.status == "warn" and "shutdown" in c.detail and "sudo-rs" in c.detail and "readlink -f" in c.detail


@pytestmark_sudo
def test_doctor_warning_for_classic_sudo_does_not_mention_sudo_rs(tmp_path):
    ex = FakeExecutor(handler=sudo_handler({SHUTDOWN}, version="Sudo version 1.9.15p5\n"))
    c = checks_by_name(tmp_path, ex, mode="operational")["sudo"]
    assert c.status == "warn" and "shutdown cancel" in c.detail and "sudo-rs" not in c.detail

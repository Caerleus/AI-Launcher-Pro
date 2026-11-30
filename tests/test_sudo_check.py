from ainode.cli import SHUTDOWN_PENDING, _sudo_checks
from ainode.config import load_config
from ainode.executor import CommandResult

from conftest import FakeExecutor, ok, write_config

CANCEL = ("sudo", "-n", "/usr/sbin/shutdown", "-c")


def run(tmp_path, cancel: CommandResult | None, pending: bool = False, listed: bool = True):
    def handler(a):
        if a[:3] == ("sudo", "-n", "-l"):
            return CommandResult(a, 0 if listed else 1, "", "")
        if a == ("test", "-e", SHUTDOWN_PENDING):
            return CommandResult(a, 0 if pending else 1, "", "")
        if a == CANCEL:
            return cancel if cancel is not None else CommandResult(a, 127, "", "should not run")
        if a[:2] == ("sudo", "--version"):
            return ok(a, "sudo-rs 0.2\n")
    ex = FakeExecutor(handler=handler)
    return _sudo_checks(load_config(write_config(tmp_path)), ex)[0], ex


def test_a_listed_rule_that_the_real_call_accepts_is_ok(tmp_path):
    check, _ = run(tmp_path, ok(CANCEL))
    assert check.status == "ok" and "real `shutdown -c` was accepted" in check.detail


def test_shutdowns_own_error_still_means_sudo_let_it_through(tmp_path):
    check, _ = run(tmp_path, CommandResult(CANCEL, 1, "", "Failed to cancel shutdown: no shutdown scheduled"))
    assert check.status == "ok"


def test_sudo_rs_listing_a_rule_it_then_refuses_is_a_warning(tmp_path):
    check, _ = run(tmp_path, CommandResult(CANCEL, 1, "", "sudo: interactive authentication is required"))
    assert check.status == "warn" and "refused" in check.detail and "interactive authentication is required" in check.detail


def test_a_planned_shutdown_is_never_cancelled_by_the_check(tmp_path):
    check, ex = run(tmp_path, None, pending=True)
    assert check.status == "ok" and "not tried" in check.detail
    assert CANCEL not in ex.calls


def test_a_rule_that_is_not_even_listed_stays_a_warning(tmp_path):
    check, ex = run(tmp_path, None, listed=False)
    assert check.status == "warn" and CANCEL not in ex.calls


MSG = ("sudo", "-n", "/usr/sbin/shutdown", "-h", "+1", "Shutdown-requested-by-ainode")


def prove(tmp_path, planned, cancelled, pending=False):
    def handler(a):
        if a[:3] == ("sudo", "-n", "-l"):
            return CommandResult(a, 0, "", "")
        if a == ("test", "-e", SHUTDOWN_PENDING):
            return CommandResult(a, 0 if (pending or "planned" in seen) else 1, "", "")
        if a == MSG:
            seen.add("planned")
            return planned
        if a == CANCEL:
            seen.discard("planned")
            return cancelled
    seen: set = set()
    ex = FakeExecutor(handler=handler)
    return _sudo_checks(load_config(write_config(tmp_path)), ex, prove=True)[0], ex


def test_prove_sudo_schedules_and_cancels(tmp_path):
    check, ex = prove(tmp_path, ok(MSG), ok(CANCEL))
    assert check.status == "ok" and "accepted and cancelled" in check.detail
    assert [c for c in ex.calls if c in (MSG, CANCEL)] == [CANCEL, MSG, CANCEL]          # the plain probe, then the real pair


def test_prove_sudo_catches_the_case_seen_on_node_a(tmp_path):
    check, _ = prove(tmp_path, CommandResult(MSG, 1, "", "sudo: interactive authentication is required"), ok(CANCEL))
    assert check.status == "warn" and "refused although" in check.detail


def test_prove_sudo_shouts_when_it_cannot_cancel(tmp_path):
    check, _ = prove(tmp_path, ok(MSG), CommandResult(CANCEL, 1, "", "boom"))
    assert check.status == "fail" and "NOW" in check.detail

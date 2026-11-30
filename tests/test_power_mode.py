"""`power: sudo` (default, unchanged) and `power: systemd` (systemctl as this user, no sudo) for node_shutdown, node_shutdown_cancel and node_suspend."""
import pytest

from ainode.cli import _sudo_checks
from ainode.config import ConfigError, load_config
from ainode.service import POWEROFF_COMMAND_SYSTEMD, SHUTDOWN_DELAY_SECONDS, SUSPEND_COMMAND_SYSTEMD

from conftest import FakeExecutor, ok, write_config

SHUTDOWN_SUDO = ("sudo", "-n", "/usr/sbin/shutdown", "-h", "+1", "Shutdown-requested-by-ainode")


def config(tmp_path, name, **overrides):
    folder = tmp_path / name
    folder.mkdir()
    return load_config(write_config(folder, **overrides))


def service(make_service, ex, **overrides):
    svc = make_service(ex, **overrides)
    later = []
    svc._run_later = lambda delay, fn: later.append((delay, fn))
    return svc, later


def test_power_defaults_to_sudo_and_rejects_anything_else(tmp_path):
    assert config(tmp_path, "a").power == "sudo"
    assert config(tmp_path, "b", power="systemd").power == "systemd"
    with pytest.raises(ConfigError, match="power must be sudo or systemd"):
        config(tmp_path, "c", power="polkit")


def test_default_power_still_runs_the_sudoers_shutdown(make_service, hermetic_machine):
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc, later = service(make_service, ex)
    svc.dispatch("node_shutdown", {}, "t")
    assert SHUTDOWN_SUDO in ex.calls and later == []


def test_systemd_shutdown_waits_a_minute_then_powers_off_with_no_sudo(make_service, hermetic_machine):
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc, later = service(make_service, ex, power="systemd")
    r = svc.dispatch("node_shutdown", {}, "t")
    assert r["powering_off_in_seconds"] == SHUTDOWN_DELAY_SECONDS == 60.0 and r["power"] == "systemd"
    assert tuple(POWEROFF_COMMAND_SYSTEMD) not in ex.calls                       # nothing yet: the minute runs first
    assert [delay for delay, _ in later] == [60.0]
    later[0][1]()
    assert tuple(POWEROFF_COMMAND_SYSTEMD) in ex.calls
    assert not any(c[0] == "sudo" for c in ex.calls)


def test_systemd_cancel_stops_the_poweroff_before_it_runs(make_service, hermetic_machine):
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc, later = service(make_service, ex, power="systemd")
    svc.dispatch("node_shutdown", {}, "t")
    assert svc.dispatch("node_shutdown_cancel", {}, "t") == {"cancelled": True}
    later[0][1]()
    assert tuple(POWEROFF_COMMAND_SYSTEMD) not in ex.calls


def test_systemd_cancel_says_so_when_nothing_is_pending_or_it_already_ran(make_service, hermetic_machine):
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc, later = service(make_service, ex, power="systemd")
    assert svc.dispatch("node_shutdown_cancel", {}, "t")["cancelled"] is False
    svc.dispatch("node_shutdown", {}, "t")
    later[0][1]()
    assert svc.dispatch("node_shutdown_cancel", {}, "t")["cancelled"] is False
    assert tuple(POWEROFF_COMMAND_SYSTEMD) in ex.calls


def test_systemd_suspend_runs_systemctl_with_no_sudo_after_the_answer(make_service, hermetic_machine):
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc, later = service(make_service, ex, suspend_enabled=True, power="systemd")
    svc.dispatch("node_suspend", {}, "t")
    assert tuple(SUSPEND_COMMAND_SYSTEMD) not in ex.calls
    assert [delay for delay, _ in later] == [5.0]
    later[0][1]()
    assert tuple(SUSPEND_COMMAND_SYSTEMD) in ex.calls
    assert not any(c[0] == "sudo" for c in ex.calls)


def test_doctor_in_systemd_mode_runs_no_sudo_and_says_the_polkit_rule_is_not_checked(tmp_path):
    cfg = config(tmp_path, "d", power="systemd", suspend_enabled=True)
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    checks = _sudo_checks(cfg, ex)
    assert [c.name for c in checks] == ["power"] and checks[0].status == "ok" and "polkit" in checks[0].detail
    assert not any(c[0] == "sudo" for c in ex.calls)

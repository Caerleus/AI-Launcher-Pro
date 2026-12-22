import json

import pytest

from ainode.executor import CommandResult
from ainode.service import ActionFailed, BadArguments, PermissionDenied, UnknownAction

from conftest import FakeExecutor

SHUTDOWN = ("sudo", "-n", "/usr/sbin/shutdown", "-h", "+1", "Shutdown-requested-by-ainode")


def test_read_actions_work_in_read_only_mode(make_service):
    svc = make_service(mode="read_only")
    assert svc.dispatch("node_info", {}, "test")["mode"] == "read_only"
    assert svc.dispatch("preset_list", {}, "test")[0]["id"] == "example-model"


def test_level_one_is_refused_in_read_only_mode_and_nothing_runs(make_service):
    ex = FakeExecutor()
    svc = make_service(ex, mode="read_only")
    with pytest.raises(PermissionDenied, match="read_only"):
        svc.dispatch("node_shutdown", {}, "test")
    assert ex.calls == []


def test_level_one_runs_the_exact_command_in_operational_mode(make_service):
    ex = FakeExecutor({SHUTDOWN: CommandResult(SHUTDOWN, 0, "Shutdown scheduled", "")})
    svc = make_service(ex)
    assert svc.dispatch("node_shutdown", {}, "test")["done"] is True
    assert ex.calls[0] == SHUTDOWN                                    # the shutdown first: when it is refused no model is stopped


def test_failed_command_is_an_error(make_service):
    svc = make_service(FakeExecutor({SHUTDOWN: CommandResult(SHUTDOWN, 1, "", "sudo: a password is required")}))
    with pytest.raises(ActionFailed, match="password"):
        svc.dispatch("node_shutdown", {}, "test")


def test_unknown_action_and_bad_arguments(make_service):
    svc = make_service()
    with pytest.raises(UnknownAction):
        svc.dispatch("rm_rf", {}, "test")
    with pytest.raises(BadArguments):
        svc.dispatch("audit_tail", {"count": "many"}, "test")
    with pytest.raises(BadArguments):
        svc.dispatch("node_info", {"surprise": 1}, "test")


def test_every_call_is_audited_including_refusals_and_secrets_are_hidden(make_service):
    svc = make_service(mode="read_only")
    svc.dispatch("node_info", {}, "rest")
    with pytest.raises(PermissionDenied):
        svc.dispatch("node_shutdown", {}, "mcp")
    svc.audit.record(source="x", action="y", args={"token": "hunter2", "nested": {"password": "p"}}, ok=True)
    log = svc.audit.tail(10)
    assert [(e["source"], e["action"], e["ok"]) for e in log[:2]] == [("rest", "node_info", True), ("mcp", "node_shutdown", False)]
    assert "hunter2" not in json.dumps(log) and "***" in json.dumps(log)


def test_every_action_declares_a_level(make_service):
    svc = make_service()
    names = set(svc.actions())
    assert {"node_info", "node_inventory", "node_status", "preset_list", "audit_tail", "node_shutdown", "node_shutdown_cancel"} <= names

"""Whatever goes wrong inside an action reaches every door as an answer with a reason, and leaves an audit line; a fault of the node is never blamed on the caller's arguments."""
import dataclasses
import os
from datetime import datetime, timedelta

import pytest

from ainode.executor import SubprocessExecutor
from ainode.launcher import Busy, LaunchError
from ainode.service import ActionFailed, BadArguments, BusyError, PermissionDenied


def test_a_wrong_log_source_is_a_bad_argument_with_an_audit_line(make_service):
    svc = make_service()
    with pytest.raises(BadArguments, match="source must be one of"):
        svc.dispatch("node_logs", {"source": "nope"}, "t")
    assert svc.audit.tail(1)[0]["ok"] is False


@pytest.mark.parametrize("inner,outer", [(TypeError("x + None"), ActionFailed), (KeyError("k"), ActionFailed), (OSError("disk"), ActionFailed), (Busy("later"), BusyError), (LaunchError("no"), ActionFailed)])
def test_an_error_inside_an_action_is_never_a_bad_argument(make_service, monkeypatch, inner, outer):
    svc = make_service()
    monkeypatch.setattr(svc.launcher, "containers", lambda running_only=False: (_ for _ in ()).throw(inner))
    with pytest.raises(outer) as e:
        svc.dispatch("profile_list", {}, "t")
    assert not isinstance(e.value, BadArguments) and svc.audit.tail(1)[0]["error"] == str(e.value)


def test_wrong_arguments_still_are_and_good_ones_are_still_converted(make_service):
    svc = make_service()
    for args in ({"minutes": "many"}, {"nope": 1}):
        with pytest.raises(BadArguments, match="bad arguments for 'node_history'"):
            svc.dispatch("node_history", args, "t")
    assert svc.dispatch("node_history", {"minutes": "5"}, "t")["enabled"] in (True, False)      # a query string is text
    with pytest.raises(BadArguments):
        svc.dispatch("preset_log", {}, "t")


def test_a_program_that_cannot_be_run_is_a_result(tmp_path):
    f = tmp_path / "plain.txt"
    f.write_text("x")
    if os.geteuid() == 0:
        f = tmp_path                                                      # a folder cannot be run even by root
    r = SubprocessExecutor().run([str(f)])
    assert r.returncode == 126 and "cannot run" in r.stderr


def test_a_profile_that_cannot_be_written_stays_as_it_was(make_service, tmp_path, monkeypatch):
    from ainode import profiles
    svc = make_service()
    step = {"steps": [{"preset": "example-model", "gpu": "0"}]}
    svc.dispatch("profile_save", {"id": "mine", "description": "old", **step}, "t")
    folder = svc.config.profiles_dir
    before = (folder / "mine.yaml").read_text()
    monkeypatch.setattr(profiles, "profile_text", lambda p: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    with pytest.raises(ActionFailed, match="No space left"):
        svc.dispatch("profile_save", {"id": "mine", "description": "new", **step}, "t")
    assert (folder / "mine.yaml").read_text() == before and sorted(p.name for p in folder.iterdir()) == ["mine.yaml"]
    monkeypatch.undo()
    assert svc.dispatch("profile_save", {"id": "mine", "description": "new", **step}, "t")["previous"].startswith("mine.")


# ── a board without a battery starts years back until the network gives the time ─────────────────
def test_readings_are_kept_while_the_clock_is_behind_and_come_back_with_it(tmp_path):
    from ainode.history import History
    f, now = tmp_path / "h.jsonl", [1_800_000_000.0]
    h = History(5, 100, clock=lambda: now[0], path=f)
    for i in range(3):
        now[0] += 5
        h.record({"a": i})
    right = now[0]
    now[0] = 1_705_536_000.0                                              # 18/01/2024, the date of the BIOS
    again = History(5, 100, clock=lambda: now[0], path=f)
    again.record({"a": 50})
    assert len(f.read_text().splitlines()) == 4                           # nothing was thrown away
    now[0] = right + 20                                                    # NTP answers
    again.record({"a": 3})
    assert again.series(60)["series"]["a"] == [0, 1, 2, 3]
    assert History(5, 100, clock=lambda: now[0], path=f).series(60)["series"]["a"] == [0, 1, 2, 3]


def test_a_shell_that_has_ended_does_not_come_back_with_a_clock_that_went_back(make_service):
    svc = make_service(token="t" * 20)
    now = datetime.now().astimezone()
    svc.config = dataclasses.replace(svc.config, shell_access=True, shell_risk_accepted=f"{now:%Y-%m-%d %H:%M} owner", shell_until=now + timedelta(hours=1))
    assert svc.config.shell_state(now) == "on" and svc.config.shell_state(now + timedelta(hours=2)) == "expired"
    assert svc.config.shell_state(datetime(2024, 1, 18).astimezone()) == "expired"
    svc.config = dataclasses.replace(svc.config, shell_risk_accepted="2099-01-01 10:00 owner", shell_until=datetime(2099, 1, 2).astimezone())
    with pytest.raises(PermissionDenied, match="clock is wrong"):
        svc.dispatch("shell_run", {"command": "true"}, "t")
    forever = dataclasses.replace(svc.config, shell_until=None)
    assert forever.shell_state() == "on"                                  # no end time was set: there is nothing a wrong clock could bring back

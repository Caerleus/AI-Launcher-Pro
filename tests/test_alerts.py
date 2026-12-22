"""How serious the warnings are comes from what found them, never from their words."""
import hashlib

import pytest

from ainode import alerts, diskmon
from ainode.audit import AuditLog
from ainode.config import load_config
from ainode.fansmon import FansReader
from ainode.watchdog import probe_url

from conftest import FakeExecutor, ok, write_config


def test_the_level_of_a_list():
    assert alerts.level_of([]) == "ok" and alerts.level_of(["a critical word is only a word"]) == "warn"
    assert alerts.level_of(["x", alerts.Critical("y")]) == "crit" and alerts.level_of([], ["fan1 is at 0 RPM"]) == "crit"
    assert isinstance(alerts.warning("t", "crit"), alerts.Critical) and type(alerts.warning("t", "warn")) is str


@pytest.mark.parametrize("found,level", [([], "ok"), (["slow"], "warn"), ([alerts.Critical("GPU stuck at 0 rpm-ish clocks")], "crit")])
def test_node_status_says_the_level(make_service, monkeypatch, found, level):
    svc = make_service()
    monkeypatch.setattr(svc.gpu_health, "warnings", lambda: found)
    monkeypatch.setattr(svc, "_volumes", lambda: [])
    out = svc.dispatch("node_status", {}, "t")
    assert out["warnings_level"] == level and out["warnings"] == found


def test_a_fan_at_zero_in_the_sensors_is_critical(make_service, monkeypatch):
    svc = make_service(FakeExecutor(handler=lambda argv: ok(argv, "nct6779-isa-0290\nfan2: 0 RPM\n") if argv == ("sensors",) else None))
    monkeypatch.setattr(svc, "_volumes", lambda: [])
    out = svc.dispatch("node_status", {}, "t")
    assert out["sensors"]["alarms"] and out["warnings_level"] == "crit"


def test_who_finds_a_problem_says_how_serious_it_is(tmp_path):
    import json
    f = tmp_path / "fans.json"
    f.write_text(json.dumps({"time": 1000, "fans": [], "sensors": {}, "alerts": [{"level": "crit", "message": "GPU2 told to run, 0 rpm"}, {"level": "warn", "message": "slow"}]}))
    assert [isinstance(w, alerts.Critical) for w in FansReader(f, 60, clock=lambda: 1001).warnings()] == [True, False]
    assert isinstance(FansReader(f, 60, clock=lambda: 9000).warnings()[0], alerts.Critical)          # nobody is driving the fans
    disks = [{"mount": "/a", "used_pct": 95, "free_bytes": 0, "level": "crit"}, {"mount": "/b", "used_pct": 85, "free_bytes": 0, "level": "warn"}]
    assert [isinstance(w, alerts.Critical) for w in diskmon.warnings_for(disks, 80, 90)] == [True, False]


def test_the_watchdog_asks_an_ipv6_address_in_brackets():
    assert probe_url("fd00::5", 8700, False) == "http://[fd00::5]:8700/health" and probe_url("::", 8700, False) == "http://[::1]:8700/health"


def test_a_token_hash_in_capitals_opens_with_the_right_token(tmp_path):
    digest = hashlib.sha256(b"t" * 24).hexdigest()
    cfg = load_config(write_config(tmp_path, token_sha256=digest.upper()))
    assert cfg.token_sha256 == digest
    with pytest.raises(Exception, match="64-character"):
        load_config(write_config(tmp_path, token_sha256="z" * 64))


def test_doctor_accepts_a_set_of_cards(tmp_path):
    from ainode.cli import _cards_exist
    cfg = load_config(write_config(tmp_path))
    assert set(cfg.gpus) == {"0", "1"}
    assert all(_cards_exist(k, cfg) for k in ("0", "both", "0,1", "cpu")) and not any(_cards_exist(k, cfg) for k in ("2", "0,2", "0,0"))


def test_job_ids_do_not_make_kinds_in_the_history(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for name, source in (("recipe_apply", "mcp"), ("recipe_apply.44f901d1.step1", "recipe"), ("recipe_apply.ee0c3bae.step2", "recipe"), ("recipe_apply.44f901d1", "job"), ("shell_run.result", "shell")):
        log.record(source=source, action=name, args={}, ok=True)
    (counts,) = log.history()["counts"].values()
    assert {k: v["calls"] for k, v in counts.items()} == {"recipe_apply": 1, "recipe_apply (step)": 2, "recipe_apply (job)": 1, "shell_run.result": 1}

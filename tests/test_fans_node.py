"""node_fans as the node serves it: it reads the daemon's state file and never sets a fan; the config keys that point at it."""
import json
import time

import pytest

from ainode.config import ConfigError, load_config
from ainode.fansmon import FansReader

from conftest import write_config


def state(**over):
    return {"version": "1", "time": time.time(), "interval_s": 5, "dry_run": False, "sensors": {"cpu": {"temp_c": 41.0}},
            "fans": [{"name": "GPU 1 fan", "duty_pct": 60.0, "rpm": 2100, "stalled": False, "why": "55.0 C", "sensors": ["cpu"]}], "alerts": [], **over}


def put(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_no_daemon_is_not_an_error_and_not_a_warning(tmp_path):
    reader = FansReader(tmp_path / "state.json", 60)
    assert reader.report()["available"] is False and "install.sh --with-fans" in reader.report()["note"]
    assert reader.warnings() == []


def test_reading_turned_off_says_so(tmp_path):
    assert "turned off" in FansReader(None, 60).report()["note"]


def test_a_healthy_daemon_reports_its_fans_and_no_warnings(tmp_path):
    reader = FansReader(put(tmp_path / "s.json", state()), 60)
    out = reader.report()
    assert out["available"] and out["level"] == "ok" and out["stale"] is False and out["fans"][0]["rpm"] == 2100
    assert reader.warnings() == []


def test_a_state_that_stopped_updating_is_stale_and_warns(tmp_path):
    reader = FansReader(put(tmp_path / "s.json", state(time=1000.0)), 60, clock=lambda: 1200.0)
    out = reader.report()
    assert out["stale"] is True and out["level"] == "crit" and out["age_s"] == 200.0
    assert "stopped" in reader.warnings()[0] and "200 s old" in reader.warnings()[0]


def test_the_daemons_alerts_become_warnings_and_set_the_level(tmp_path):
    alerts = [{"level": "warn", "fan": "a", "message": "a: a sensor cannot be read"}, {"level": "crit", "fan": "b", "message": "b: told to run at 60 % but it has been at 0 rpm for 40 s"}]
    reader = FansReader(put(tmp_path / "s.json", state(alerts=alerts)), 60)
    assert reader.report()["level"] == "crit" and reader.warnings() == ["fan daemon: " + a["message"] for a in alerts]


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"fans": 3, "time": 1}', '{"fans": []}'])
def test_a_file_in_another_format_is_not_trusted(tmp_path, content):
    (tmp_path / "s.json").write_text(content)
    reader = FansReader(tmp_path / "s.json", 60)
    assert reader.report()["available"] is False and reader.warnings() == []


def test_node_fans_and_node_status_use_the_configured_file(make_service, tmp_path, monkeypatch):
    svc = make_service()
    assert svc.dispatch("node_fans", {}, "test")["available"] is False
    svc.fans.path = put(tmp_path / "state.json", state(alerts=[{"level": "warn", "fan": "x", "message": "x: a sensor cannot be read"}]))
    assert svc.dispatch("node_fans", {}, "test")["level"] == "warn"
    assert any("x: a sensor cannot be read" in w for w in svc.dispatch("node_status", {}, "test")["warnings"])


def test_the_config_keys_have_defaults_and_are_read(tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert str(cfg.fans_state_file) == "/run/ainode-fans/state.json" and cfg.fans_state_max_age_s == 60
    cfg = load_config(write_config(tmp_path, fans_state_file="/run/other/state.json", fans_state_max_age_s=30))
    assert str(cfg.fans_state_file) == "/run/other/state.json" and cfg.fans_state_max_age_s == 30
    assert load_config(write_config(tmp_path, fans_state_file="")).fans_state_file is None


@pytest.mark.parametrize("bad", [{"fans_state_file": "/etc/passwd"}, {"fans_state_file": 5}, {"fans_state_max_age_s": 5}, {"fans_state_max_age_s": True}])
def test_bad_fan_settings_are_refused(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, **bad))

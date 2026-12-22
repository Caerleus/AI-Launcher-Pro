"""A card that cooks is seen even when nobody is looking, and the alarm is still there afterwards (22/12/2026: a card reached 99 C with its own fan at 9 %, and only one log line said so)."""
import pytest

from ainode.alerts import Critical
from ainode.config import ConfigError, load_config
from ainode.heat import AlertMemory, Alarm, HeatSettings, HeatWatch, parse_settings

from conftest import GPUS, write_config


def watch(series, **settings):
    """series: [(seconds, temp, fan)] of card 0 -> the alarms after each reading"""
    w = HeatWatch(HeatSettings(**settings))
    return [w.judge(t, {"0": {"temp_c": c, "fan_pct": f, "fan_auto": True}}) for t, c, f in series]


def test_peaks_count_even_when_they_are_not_in_a_row():
    out = watch([(0, 99, None), (15, 60, None), (30, 91, None), (45, 62, None), (60, 95, None), (75, 50, None)])
    assert [bool(o) for o in out] == [False, False, False, False, True, True]
    a = out[-1]["gpu0.hot"]
    assert a.level == "crit" and "3 of the last 6 readings, highest 99 C" in a.text and a.value == 99
    assert watch([(0, 99, None), (15, 95, None), (30, 95, None), (700, 50, None)])[-1] == {}           # ten minutes later it is over


def test_a_warm_card_with_its_fan_almost_still_is_found_before_it_is_too_hot():
    out = watch([(0, 75, 9), (30, 75, 9), (60, 75, 9), (75, 86, 9), (90, 76, 65)])
    assert [list(o) for o in out] == [[], [], ["gpu0.fan_low"], ["gpu0.fan_low"], []]
    assert out[2]["gpu0.fan_low"].level == "warn" and out[3]["gpu0.fan_low"].level == "crit" and "own fan is at 9 %, left to the driver" in out[2]["gpu0.fan_low"].text
    assert watch([(0, 75, 9), (60, 60, 9), (90, 75, 9), (120, 75, 9)])[-1] == {}                       # it must last
    assert watch([(0, 80, None), (600, 80, None)])[-1] == {}                                          # a card with no fan of its own is not judged
    assert watch([(1000, 75, 9), (10, 75, 9), (40, 75, 9)])[-1] == {}                                  # the clock went back: the minute starts again


class Clock:
    at = 1_000_000.0

    def __call__(self):
        return self.at


def memory(keep=24 * 3600, quiet=600):
    clock, lines = Clock(), []
    return AlertMemory(keep, quiet, lambda e, over: lines.append((e, over)), clock), clock, lines


def test_an_alarm_that_comes_and_goes_is_one_and_stays_when_it_is_over():
    m, clock, lines = memory()
    for temp in (95, None, 99, None, 96):
        m.see({"gpu0.hot": Alarm("crit", f"GPU 0 {temp} C", temp)} if temp else {})
        clock.at += 15
    assert len(lines) == 1 and lines[0][1] is False
    m.see({})
    clock.at += 700
    m.see({})
    assert len(lines) == 2 and lines[1][1] is True and lines[1][0]["value"] == 99
    (e,) = m.recent()
    assert e["text"] == "GPU 0 99 C" and e["now"] is False and e["times"] == 1 and e["last"] - e["first"] == 60
    (w,) = m.warnings()
    assert w.startswith("over now, seen between") and "99 C" in w and not isinstance(w, Critical)
    m.see({"gpu0.hot": Alarm("crit", "GPU 0 91 C", 91)})
    assert m.recent()[0]["times"] == 2 and m.recent()[0]["text"] == "GPU 0 99 C" and isinstance(m.warnings()[0], Critical)
    clock.at += 25 * 3600
    m.see({})
    assert m.recent() == [] and m.warnings() == []


def test_it_comes_back_after_a_restart_and_can_be_turned_off():
    m, clock, lines = memory()
    m.see({"gpu0.hot": Alarm("crit", "hot", 97)})
    again = AlertMemory(24 * 3600, 600, lambda *a: None, clock)
    again.restore([lines[0][0], {"alarm": "broken"}, "x"])
    assert [e["text"] for e in again.recent()] == ["hot"]
    off, clock, _ = memory(keep=0)
    off.see({"a": Alarm("crit", "x")})
    clock.at += 60
    off.see({})
    assert off.recent() == [] and off.warnings() == []


def test_the_settings_are_checked(tmp_path):
    assert parse_settings({"own_fan": [0], "hot_c": 85}, ["0", "1"]) == HeatSettings(hot_c=85, own_fan=("0",))
    for bad in ({"own_fan": ["7"]}, {"own_fan": "0"}, {"hot_c": 900}, {"hot_c": True}, {"typo": 1}, []):
        with pytest.raises(ConfigError):
            load_config(write_config(tmp_path, gpu_heat=bad))
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, alert_memory_hours=-1))


def test_the_node_sees_it_in_its_own_readings_and_says_it_later(make_service, hermetic_machine, monkeypatch):
    svc = make_service(gpus=GPUS, gpu_heat={"own_fan": ["0"], "hot_readings": 1})
    monkeypatch.setattr("ainode.gpuid.address_of", lambda sys, files: "0000:0b:00.0")
    hwmon = hermetic_machine / "sys/bus/pci/devices/0000:0b:00.0/hwmon/hwmon5"
    hwmon.mkdir(parents=True)
    (hwmon / "pwm1").write_text("23\n")
    (hwmon / "pwm1_enable").write_text("2\n")
    temp = [99.0]
    monkeypatch.setattr(svc, "_gpu_readings", lambda: ([{"card": c, "temperature_c": temp[0]} for c in ("0", "1")], [], []))
    monkeypatch.setattr(svc.fans, "report", lambda: {"available": True, "stale": False, "fans": [], "alerts": [{"level": "crit", "fan": "Front", "message": "Front: gpu0_junction is at 99 C"}]})
    values = svc.sample()
    assert values["gpu0.fan"] == 9.0 and values.get("gpu1.fan") is None
    texts = {e["alarm"]: e["text"] for e in svc.alarms.recent()}
    assert set(texts) == {"gpu0.hot", "gpu1.hot", "fan:Front"} and "own fan is at 9 %, left to the driver" in texts["gpu0.hot"] and "own fan" not in texts["gpu1.hot"]
    assert len([r for r in svc.audit.tail(20) if r["action"] == "node_alert" and not r["ok"]]) == 3
    later = make_service(gpus=GPUS)
    later.restore_alarms()
    assert {e["alarm"] for e in later.alarms.recent()} == set(texts)
    assert sum("over now" in w for w in later.dispatch("node_status", {}, "t")["warnings"]) == 3

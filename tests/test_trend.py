"""The hourly summary: whole hours only, never twice, kept for good, and true after a restart, a power cut or a wrong clock."""
import json

import pytest

from ainode.history import History
from ainode.service import BadArguments
from ainode.trend import HOUR, Trend

from conftest import GPUS

H0 = 500_000 * HOUR                                                       # an exact hour


class Clock:
    def __init__(self, at):
        self.at = at

    def __call__(self):
        return self.at


def machine(tmp_path, clock, cards=lambda: {"0": "aaaa1111"}):
    return History(60, 24 * 60, clock=clock, path=tmp_path / "h.jsonl", trend=Trend(tmp_path / "trend.jsonl", cards, clock))


def run(history, clock, minutes, value=lambda m: m):
    for m in range(minutes):
        history.record({"gpu0.temp": value(m)})
        clock.at += 60


def rows(tmp_path):
    return [json.loads(x) for x in (tmp_path / "trend.jsonl").read_text().splitlines()]


def test_an_hour_is_written_once_when_it_is_over(tmp_path):
    clock = Clock(H0)
    h = machine(tmp_path, clock)
    run(h, clock, 60)
    assert not (tmp_path / "trend.jsonl").exists()
    run(h, clock, 61, lambda m: 50)
    first, second = rows(tmp_path)
    assert first["t"] == H0 and first["n"] == 60 and first["v"] == {"gpu0.temp": [0, 29.5, 59, 60]} and first["cards"] == {"0": "aaaa1111"}
    assert second["v"]["gpu0.temp"] == [50, 50.0, 50, 60]


def test_a_restart_in_the_middle_loses_nothing_and_does_not_guess_the_card(tmp_path):
    clock = Clock(H0)
    run(machine(tmp_path, clock), clock, 30)
    run(machine(tmp_path, clock, lambda: {"0": "bbbb2222"}), clock, 91)
    first, second = rows(tmp_path)
    assert first["n"] == 60 and first["cards"] is None                    # the card may have been changed while it was off
    assert second["t"] == H0 + HOUR and second["cards"] == {"0": "bbbb2222"}
    machine(tmp_path, clock).record({"gpu0.temp": 1})
    assert len(rows(tmp_path)) == 2


def test_hours_off_have_no_line_and_a_clock_gone_back_adds_nothing(tmp_path):
    clock = Clock(H0)
    run(machine(tmp_path, clock), clock, 61)
    clock.at = H0 - 9000 * HOUR                                           # no battery: years back until the network answers
    run(machine(tmp_path, clock), clock, 130)
    assert len(rows(tmp_path)) == 1
    clock.at = H0 + 5 * HOUR
    run(machine(tmp_path, clock), clock, 61)
    assert [r["t"] for r in rows(tmp_path)] == [H0, H0 + HOUR, H0 + 5 * HOUR]


def test_a_line_cut_by_a_power_loss_hides_only_itself(tmp_path):
    clock = Clock(H0)
    h = machine(tmp_path, clock)
    run(h, clock, 61)
    with (tmp_path / "trend.jsonl").open("a") as f:
        f.write('{"t": 18000')
    run(h, clock, 60)
    out = h.trend.read(by="hour")
    assert len(out["periods"]) == 2 and out["series"]["gpu0.temp"]["max"] == [59, 60]


def test_periods_are_put_together_by_weight_and_the_cards_are_named(tmp_path):
    t = Trend(tmp_path / "trend.jsonl")
    line = lambda when, v, card: json.dumps({"t": 1, "time": when + ":00:00+0100", "n": 9, "cards": card and {"2": card}, "v": v}) + "\n"      # noqa: E731
    t.path.write_text(line("2026-11-30T10", {"gpu2.temp": [20, 30, 40, 10]}, "slow") + line("2026-12-01T10", {"gpu2.temp": [25, 50, 80, 30], "fan:A.rpm": [0, 5, 9, 1]}, None)
                      + line("2026-12-01T11", {"gpu2.temp": [22, 70, 75, 10]}, "slow") + line("2026-12-02T10", {"cpu.load": [1, 2, 3, 4]}, "new"))
    out = t.read(by="day")
    assert out["periods"] == ["2026-11-30", "2026-12-01", "2026-12-02"] and out["hours"] == [1, 2, 1]
    assert out["series"]["gpu2.temp"] == {"min": [20, 22, None], "avg": [30.0, 55.0, None], "max": [40, 80, None]}
    assert [(c["from"][:10], c["cards"]["2"]) for c in out["cards"]] == [("2026-11-30", "slow"), ("2026-12-02", "new")]
    assert list(t.read(series="fan:", by="month")["series"]) == ["fan:A.rpm"]
    assert t.read(since="2026-12", until="2026-12-01")["periods"] == ["2026-12-01"]
    newest = t.read(limit=1)
    assert newest["periods"] == ["2026-12-02"] and newest["total_periods"] == 3


def test_the_action_reads_it_and_the_fans_are_in_the_readings(make_service, monkeypatch):
    svc = make_service(gpus=GPUS)
    monkeypatch.setattr(svc.fans, "report", lambda: {"available": True, "stale": False, "fans": [{"name": "Front", "duty_pct": 30.0, "rpm": 1500}]})
    values = svc.sample()
    assert values["fan:Front.duty"] == 30.0 and values["fan:Front.rpm"] == 1500
    monkeypatch.setattr(svc.fans, "report", lambda: {"available": True, "stale": True, "fans": [{"name": "Front", "rpm": 1500}]})
    assert not any(k.startswith("fan:") for k in svc.sample())             # an old state file is not a reading
    assert svc.dispatch("node_trend", {}, "t")["periods"] == [] and set(svc._card_serials()) == set(GPUS)
    for bad in ({"by": "week"}, {"since": "monday"}):
        with pytest.raises(BadArguments):
            svc.dispatch("node_trend", bad, "t")
    assert make_service(trend_file="").dispatch("node_trend", {}, "t") == {"enabled": False}

"""The history of readings survives a restart: a JSON-lines file next to config.yaml, only the last `history_hours`, damaged lines skipped."""
import json

import pytest

from ainode.config import ConfigError, load_config
from ainode.history import History

from conftest import write_config


def clock():
    now = [10_000.0]
    return now, lambda: now[0]


def test_a_new_history_finds_the_readings_of_the_one_before(tmp_path):
    f = tmp_path / "h.jsonl"
    now, c = clock()
    h = History(5, max_points=100, clock=c, path=f)
    for i in range(4):
        now[0] += 5
        h.record({"gpu0_temp": 50 + i, "bad": "x", "flag": True})
    again = History(5, max_points=100, clock=c, path=f)           # the node restarted
    assert again.series(60)["series"] == {"gpu0_temp": [50, 51, 52, 53]} and h.series(60)["t"] == again.series(60)["t"]
    now[0] += 5
    again.record({"gpu0_temp": 60})
    assert History(5, max_points=100, clock=c, path=f).series(60)["series"]["gpu0_temp"] == [50, 51, 52, 53, 60]


def test_readings_older_than_the_window_and_damaged_lines_are_not_loaded_and_the_file_is_cleaned(tmp_path):
    f = tmp_path / "h.jsonl"
    now, c = clock()
    lines = [json.dumps({"t": 100.0, "v": {"a": 1}}),               # long before the window
             "not json", "[1]", json.dumps({"t": "x", "v": {}}), json.dumps({"t": 9990.0}), json.dumps({"t": 9995.0, "v": "no"}),
             json.dumps({"t": 9990.0, "v": {"a": 2, "s": "text"}}), json.dumps({"t": 9980.0, "v": {"a": 3}}),   # out of order: skipped
             json.dumps({"t": 99_999.0, "v": {"a": 4}}),                                                       # in the future: skipped
             json.dumps({"t": 9999.0, "v": {"a": 5}})]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    h = History(5, max_points=100, clock=c, path=f)                 # window: 100 x 5 s = 500 s
    assert h.series(60)["series"] == {"a": [2, 5]}
    assert [json.loads(x)["v"] for x in f.read_text().splitlines()] == [{"a": 2}, {"a": 5}]


def test_the_file_is_rewritten_with_the_window_only_when_it_has_grown_to_twice_the_window(tmp_path):
    f = tmp_path / "h.jsonl"
    now, c = clock()
    h = History(1, max_points=5, clock=c, path=f)
    for i in range(12):
        now[0] += 1
        h.record({"n": i})
        assert len(f.read_text().splitlines()) <= 10
    assert h.series(60)["series"]["n"] == [7, 8, 9, 10, 11]
    assert History(1, max_points=5, clock=c, path=f).series(60)["series"]["n"] == [7, 8, 9, 10, 11]


def test_a_file_that_cannot_be_written_never_stops_the_history(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    now, c = clock()
    h = History(5, clock=c, path=blocker / "sub" / "h.jsonl")       # the parent is a file: every write fails
    h.record({"a": 1})
    assert h.series(60)["series"] == {"a": [1]}


def test_the_node_keeps_its_history_in_a_file_next_to_the_config_and_node_history_reaches_back_hours(tmp_path, make_service):
    cfg = load_config(write_config(tmp_path))
    assert cfg.history_file == (tmp_path / "history.jsonl").resolve() and cfg.history_hours == 24
    svc = make_service(history_file="h.jsonl", history_hours=3, history_interval_seconds=60)
    svc.history.record({"x": 1})
    assert (tmp_path / "h.jsonl").exists()
    assert svc.history.max_points == 3 * 3600 // 60
    assert svc.dispatch("node_history", {"minutes": 100000}, "t")["series"]["x"] == [1]
    assert load_config(write_config(tmp_path, history_file="")).history_file is None


@pytest.mark.parametrize("bad", [{"history_hours": 0}, {"history_hours": 169}, {"history_hours": True}, {"history_hours": "6"}, {"history_file": 5}])
def test_bad_history_settings_are_refused(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, **bad))

"""The node leaves a log file and notices when it stops answering."""
import logging

import logging.config

import pytest

from ainode import watchdog
from ainode.config import ConfigError, load_config
from conftest import write_config


def make(fetch, **kw):
    exits = []
    w = watchdog.Watchdog("http://x/health", 1, kw.pop("failures", 3), kw.pop("exit_on_hang", False), dump_path=kw.pop("dump_path", None),
                          fetch=fetch, sleep=lambda s: None, exit_fn=exits.append)
    return w, exits


def test_probe_url_uses_the_loopback_for_a_wildcard_bind():
    assert watchdog.probe_url("0.0.0.0", 8700, False) == "http://127.0.0.1:8700/health"
    assert watchdog.probe_url("192.168.1.5", 8700, True) == "https://192.168.1.5:8700/health"


def test_log_config_adds_a_rotating_file_without_changing_the_base(tmp_path):
    from uvicorn.config import LOGGING_CONFIG
    before = repr(LOGGING_CONFIG)
    cfg = watchdog.log_config(LOGGING_CONFIG, tmp_path / "node.log")
    assert repr(LOGGING_CONFIG) == before
    assert "file" in cfg["loggers"]["uvicorn"]["handlers"] and "file" in cfg["loggers"]["uvicorn.access"]["handlers"]
    assert cfg["handlers"]["file"]["filename"] == str(tmp_path / "node.log")
    logging.config.dictConfig(cfg)
    logging.getLogger("ainode.watchdog").warning("hello")
    assert "hello" in (tmp_path / "node.log").read_text()


def test_a_healthy_node_never_dumps_or_exits(tmp_path):
    w, exits = make(lambda: True, exit_on_hang=True, dump_path=tmp_path / "n.log")
    for _ in range(10):
        w.check()
    assert exits == [] and not (tmp_path / "n.log").exists()


def test_stuck_node_dumps_the_threads_once_and_keeps_running_by_default(tmp_path):
    def down():
        raise TimeoutError("timed out")
    w, exits = make(down, dump_path=tmp_path / "n.log")
    for _ in range(6):
        w.check()
    text = (tmp_path / "n.log").read_text()
    assert text.count("--- ") == 1 and "most recent call first" in text
    assert exits == []


def test_stuck_node_ends_the_process_when_asked(tmp_path):
    w, exits = make(lambda: False, exit_on_hang=True, dump_path=tmp_path / "n.log")
    for _ in range(3):
        w.check()
    assert exits == [watchdog.EXIT_CODE]


def test_misses_must_be_in_a_row(tmp_path):
    answers = iter([False, False, True, False, False, True])
    w, exits = make(lambda: next(answers), exit_on_hang=True, dump_path=tmp_path / "n.log")
    for _ in range(6):
        w.check()
    assert exits == [] and w.misses == 0


def test_config_defaults_and_validation(tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert (cfg.watchdog_seconds, cfg.watchdog_failures, cfg.watchdog_exit) == (60, 3, False)
    assert cfg.log_file is None or cfg.log_file == tmp_path.resolve() / "node.log"


@pytest.mark.parametrize("bad", [{"watchdog_seconds": 2}, {"watchdog_seconds": "60"}, {"watchdog_failures": 0}, {"watchdog_exit": "yes"},
                                 {"log_file": "../x.log"}, {"log_file": 3}])
def test_bad_watchdog_and_log_settings_are_rejected(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, **bad))


def test_watchdog_can_be_switched_off_and_the_log_file_named(tmp_path):
    cfg = load_config(write_config(tmp_path, watchdog_seconds=0, log_file="x.log"))
    assert cfg.watchdog_seconds == 0 and cfg.log_file == tmp_path.resolve() / "x.log"


def test_uvicorn_options_carry_the_log_file(tmp_path):
    from ainode.cli import uvicorn_options
    assert "log_config" in uvicorn_options(load_config(write_config(tmp_path, log_file="x.log")))
    assert "log_config" not in uvicorn_options(load_config(write_config(tmp_path, log_file="")))

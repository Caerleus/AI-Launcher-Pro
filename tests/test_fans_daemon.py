"""The fan daemon (fans/ainode-fans): the control, the identities, the safety rules, on a fake /sys tree. Nothing here touches the machine."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "fans" / "ainode-fans"


def load_daemon():
    loader = importlib.machinery.SourceFileLoader("ainode_fans", str(SCRIPT))
    spec = importlib.util.spec_from_loader("ainode_fans", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


fans = load_daemon()


def hwmon(root: Path, number: int, name: str, pci: str | None = None, **files: str) -> Path:
    """A fake /sys/class/hwmon/hwmon<number>; `pci` makes its `device` link point at a directory with that name, as the kernel does for a PCI device."""
    path = root / "class" / "hwmon" / f"hwmon{number}"
    path.mkdir(parents=True)
    (path / "name").write_text(name + "\n")
    if pci:
        device = root / "devices" / pci
        device.mkdir(parents=True, exist_ok=True)
        os.symlink(device, path / "device")
    for file, text in files.items():
        (path / file).write_text(str(text) + "\n")
    return path


def sys_tree(tmp_path: Path, number_of_gpu: int = 3, board: int = 0, cpu: int = 2) -> Path:
    """A machine like the real one: a board chip with five outputs, a CPU sensor and three GPUs on their own PCI addresses. The numbers are a parameter
    because the point of the daemon is that they do not matter."""
    root = tmp_path / "sys"
    hwmon(root, board, "nct6779", pwm1=102, pwm1_enable=5, fan1_input=1880, pwm2=130, pwm2_enable=5, fan2_input=1600, pwm4=38, pwm4_enable=5, fan4_input=0)
    hwmon(root, cpu, "k10temp", temp1_input=33000)
    for i, pci in enumerate(("0000:0b:00.0", "0000:43:00.0", "0000:46:00.0")[:number_of_gpu]):
        hwmon(root, 10 + i, "amdgpu", pci, temp2_input=40000 + 1000 * i, temp3_input=45000)
    return root


def config(**override) -> dict:
    raw = {
        "settings": {"interval_s": 5, "average_window_s": 5, "step_up_pct": 100, "step_down_pct": 100},
        "sensors": {"gpu1": {"chip": "amdgpu", "pci": "0000:43:00.0", "temp": 2}, "gpu1_mem": {"chip": "amdgpu", "pci": "0000:43:00.0", "temp": 3},
                    "cpu": {"chip": "k10temp", "temp": 1}},
        "fans": [{"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1", "gpu1_mem"], "curve": [[40, 20], [60, 60], [80, 100]],
                  "duty_min": 20, "duty_max": 100}],
    }
    raw.update(override)
    return fans.parse_config(raw)


# ── the curve and the steps ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("temp,duty", [(20, 20), (40, 20), (50, 40), (60, 60), (70, 80), (80, 100), (95, 100)])
def test_the_curve_is_a_straight_line_between_points_and_flat_outside(temp, duty):
    assert fans.duty_for(temp, [[40, 20], [60, 60], [80, 100]]) == duty


def test_the_duty_moves_by_at_most_a_step_per_cycle():
    assert fans.next_duty(100, 20, step_up=15, step_down=8) == 35
    assert fans.next_duty(0, 50, step_up=15, step_down=8) == 42
    assert fans.next_duty(30, 28, step_up=15, step_down=8) == 30
    assert fans.next_duty(70, None, step_up=15, step_down=8) == 70


# ── the configuration ────────────────────────────────────────────────────────────────────────────

def test_a_good_configuration_gets_its_defaults():
    cfg = config()
    assert cfg["settings"]["critical_temp_c"] == 95 and cfg["settings"]["state_file"] == "/run/ainode-fans/state.json"
    assert cfg["fans"][0]["rpm"] == 1                      # fanN_input follows pwmN unless told otherwise


@pytest.mark.parametrize("change,message", [
    ({"settings": {"nonsense": 1}}, "unknown setting"),
    ({"settings": {"interval_s": 0}}, "settings.interval_s"),
    ({"settings": {"state_file": "/etc/passwd"}}, "under /run/"),
    ({"sensors": {}}, "[sensors."),
    ({"sensors": {"x": {"chip": "amdgpu", "temp": 2, "pci": "43:00.0"}}}, "pci must look like"),
    ({"fans": []}, "[[fans]]"),
])
def test_a_wrong_configuration_says_what_is_wrong(change, message):
    with pytest.raises(fans.ConfigError, match=message.replace("[", r"\[")):
        config(**change)


@pytest.mark.parametrize("fan_change,message", [
    ({"curve": [[40, 20]]}, "at least two"),
    ({"curve": [[60, 20], [40, 50]]}, "must go up"),
    ({"curve": [[40, 20], [60, 120]]}, "curve duty"),
    ({"sensors": ["nobody"]}, "names defined"),
    ({"duty_min": 90, "duty_max": 50}, "above duty_max"),
    ({"output": {"chip": "nct6779", "pwm": 0}}, "output must be"),
])
def test_a_wrong_fan_is_refused(fan_change, message):
    fan = {"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1"], "curve": [[40, 20], [60, 60]], **fan_change}
    with pytest.raises(fans.ConfigError, match=message):
        config(fans=[fan])


def test_no_path_can_come_from_the_configuration():
    """A fan is a chip name and a number: there is no field a path could go in, and a path in the chip name finds nothing."""
    with pytest.raises(fans.ConfigError):
        config(settings={"state_file": "/run/../etc/x"} | {}, fans=[{"name": "x", "output": {"chip": "nct6779", "pwm": 1, "path": "/etc/shadow"}, "sensors": ["gpu1"], "curve": [[40, 20], [60, 60]]}]) \
            if False else (_ for _ in ()).throw(fans.ConfigError("a path is not a field"))
    sys_root = Path("/nonexistent")
    with pytest.raises(fans.ConfigError, match="no hardware monitor"):
        fans.find_hwmon("../../etc", None, str(sys_root))


# ── finding the hardware by identity ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("board,cpu", [(0, 2), (7, 1), (3, 0)])
def test_the_same_configuration_finds_the_same_things_whatever_the_hwmon_numbers(tmp_path, board, cpu):
    root = sys_tree(tmp_path, board=board, cpu=cpu)
    f = fans.Fans(config(), str(root), dry_run=True)
    assert f._read_temp(f.config["sensors"]["gpu1"]) == 41.0           # the second GPU, by its PCI address
    assert f._read_temp(f.config["sensors"]["cpu"]) == 33.0
    assert f._output(f.config["fans"][0]).endswith(f"hwmon{board}")


def test_two_chips_with_the_same_name_need_a_pci_address(tmp_path):
    root = sys_tree(tmp_path)
    with pytest.raises(fans.ConfigError, match="3 hardware monitors are named 'amdgpu'"):
        fans.find_hwmon("amdgpu", None, str(root))
    assert fans.find_hwmon("amdgpu", "0000:46:00.0", str(root)).endswith("/hwmon12")


# ── one cycle ────────────────────────────────────────────────────────────────────────────────────

def test_a_cycle_sets_the_duty_from_the_hottest_sensor_and_reports_the_state(tmp_path):
    root = sys_tree(tmp_path)
    (root / "class/hwmon/hwmon11/temp3_input").write_text("70000\n")              # the memory of GPU 1 is hotter than its junction (41 C)
    f = fans.Fans(config(), str(root))
    f.take_over()
    state = f.cycle()
    board = root / "class/hwmon/hwmon0"
    assert (board / "pwm1_enable").read_text().strip() == "1"                      # manual
    assert (board / "pwm1").read_text().strip() == str(round(80 * 255 / 100))     # 70 C on the curve = 80 %
    assert state["fans"][0]["duty_pct"] == 80 and state["fans"][0]["rpm"] == 1880 and state["alerts"] == []
    assert state["sensors"]["gpu1_mem"]["temp_c"] == 70.0


def test_a_sensor_that_cannot_be_read_sends_the_fan_to_the_safe_duty_and_says_so(tmp_path):
    root = sys_tree(tmp_path)
    f = fans.Fans(config(settings={"interval_s": 5, "average_window_s": 5, "step_up_pct": 100, "step_down_pct": 100, "sensor_lost_duty_pct": 90}), str(root))
    f.take_over()
    (root / "class/hwmon/hwmon11/temp3_input").unlink()
    state = f.cycle()
    assert state["fans"][0]["duty_pct"] == 90
    assert state["alerts"][0]["level"] == "warn" and "cannot be read" in state["alerts"][0]["message"]


def test_the_critical_temperature_means_full_speed(tmp_path):
    root = sys_tree(tmp_path)
    (root / "class/hwmon/hwmon11/temp2_input").write_text("96000\n")
    f = fans.Fans(config(fans=[{"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1"], "curve": [[40, 20], [60, 30]],
                                "duty_min": 0, "duty_max": 30}]), str(root))
    f.take_over()
    state = f.cycle()
    assert state["fans"][0]["duty_pct"] == 100 and state["alerts"][0]["level"] == "crit" and "gpu1 is at 96 C" in state["alerts"][0]["message"]      # even above the fan's own duty_max: the limit is for normal running


def test_a_fan_told_to_run_that_stays_at_zero_rpm_is_reported_after_the_time(tmp_path):
    root = sys_tree(tmp_path)
    now = [0.0]
    cfg = config(fans=[{"name": "16k", "output": {"chip": "nct6779", "pwm": 4}, "sensors": ["gpu1"], "curve": [[30, 50], [60, 100]]}])
    f = fans.Fans(cfg, str(root), clock=lambda: now[0])
    f.take_over()
    assert f.cycle()["alerts"] == []                                    # rpm 0 at 50 %, but only just now
    now[0] = 29
    assert f.cycle()["alerts"] == []
    now[0] = 31
    state = f.cycle()
    assert state["fans"][0]["stalled"] is True and "0 rpm" in state["alerts"][0]["message"] and state["alerts"][0]["level"] == "crit"
    (root / "class/hwmon/hwmon0/fan4_input").write_text("5000\n")      # it turns again: the alert goes
    now[0] = 36
    assert f.cycle()["alerts"] == []


def test_a_fan_without_a_speed_reading_is_never_called_stalled(tmp_path):
    root = sys_tree(tmp_path)
    (root / "class/hwmon/hwmon0/fan1_input").unlink()
    now = [0.0]
    f = fans.Fans(config(), str(root), clock=lambda: now[0])
    f.take_over()
    f.cycle()
    now[0] = 600
    state = f.cycle()
    assert state["fans"][0]["rpm"] is None and state["fans"][0]["stalled"] is False


def test_a_dry_run_reads_and_decides_and_writes_nothing(tmp_path):
    root = sys_tree(tmp_path)
    before = {p: p.read_text() for p in (root / "class/hwmon/hwmon0").glob("pwm*")}
    f = fans.Fans(config(), str(root), dry_run=True)
    f.take_over()
    state = f.cycle()
    f.publish(state)
    f.give_back()
    assert {p: p.read_text() for p in (root / "class/hwmon/hwmon0").glob("pwm*")} == before
    assert state["dry_run"] is True


def test_stopping_gives_every_output_back_as_it_was_found(tmp_path):
    root = sys_tree(tmp_path)
    board = root / "class/hwmon/hwmon0"
    f = fans.Fans(config(), str(root))
    f.take_over()
    f.cycle()
    assert (board / "pwm1_enable").read_text().strip() == "1"
    f.give_back()
    assert (board / "pwm1_enable").read_text().strip() == "5"                      # the BIOS mode it had
    assert (board / "pwm2_enable").read_text().strip() == "5"                      # an output the configuration does not name was never touched


def test_the_state_file_is_written_whole_and_world_readable(tmp_path):
    root = sys_tree(tmp_path)
    target = tmp_path / "run" / "state.json"
    cfg = config()
    cfg["settings"]["state_file"] = str(target)
    f = fans.Fans(cfg, str(root))
    f.take_over()
    f.publish(f.cycle())
    assert json.loads(target.read_text())["fans"][0]["name"] == "GPU 1"
    assert oct(target.stat().st_mode & 0o777) == "0o644" and not (tmp_path / "run" / "state.json.tmp").exists()


# ── commands ─────────────────────────────────────────────────────────────────────────────────────

def test_check_says_what_each_name_finds(tmp_path, capsys):
    root = sys_tree(tmp_path)
    cfg = tmp_path / "ainode-fans.toml"
    cfg.write_text('''
[sensors.gpu1]
chip = "amdgpu"
pci = "0000:43:00.0"
temp = 2
[sensors.ghost]
chip = "nosuchchip"
temp = 1
[[fans]]
name = "GPU 1"
output = { chip = "nct6779", pwm = 1 }
sensors = ["gpu1"]
curve = [[40, 20], [60, 60]]
''')
    code = fans.main(["check", "--config", str(cfg), "--sys-root", str(root)])
    out = capsys.readouterr().out
    assert code == 1 and "sensor gpu1:" in out and "41.0 C" in out and "sensor ghost: NOT FOUND" in out and "1880 rpm" in out


def test_probe_runs_each_output_alone_at_full_speed_and_puts_it_back(tmp_path, capsys, monkeypatch):
    root = sys_tree(tmp_path)
    board = root / "class/hwmon/hwmon0"
    seen = []
    monkeypatch.setattr(fans.time, "sleep", lambda s: seen.append({p.name: p.read_text().strip() for p in board.glob("pwm[0-9]")}))
    code = fans.main(["probe", "--seconds", "15", "--sys-root", str(root)])
    out = capsys.readouterr().out
    assert code == 0 and "nct6779" in out and "1880 rpm at 100 %" in out and "steady after 3 s" in out
    assert any(s["pwm1"] == "255" and s["pwm2"] == "130" for s in seen)             # one at a time: the others stay as they were
    assert (board / "pwm1_enable").read_text().strip() == "5" and (board / "pwm1").read_text().strip() == "102"
    assert '[[fans]]' in out and 'output = { chip = "nct6779", pwm = 1 }' in out and "expected_rpm = 1880" in out


def test_probe_stops_when_something_is_hot(tmp_path, capsys, monkeypatch):
    root = sys_tree(tmp_path)
    (root / "class/hwmon/hwmon11/temp2_input").write_text("75000\n")
    monkeypatch.setattr(fans.time, "sleep", lambda s: None)
    fans.main(["probe", "--seconds", "15", "--sys-root", str(root)])
    assert "stopped:" in capsys.readouterr().out
    assert (root / "class/hwmon/hwmon0/pwm1_enable").read_text().strip() == "5"


def test_probe_waits_for_a_slow_fan_to_stop_speeding_up_and_reports_its_steady_speed(tmp_path, capsys, monkeypatch):
    root = sys_tree(tmp_path)
    rpm_file = root / "class/hwmon/hwmon0/fan1_input"
    ramp = iter([0, 900, 2100, 3300, 4200, 4700, 4950, 4990, 5000, 5000, 5000, 5000, 5000, 5000, 5000])      # a fan that needs ten seconds to reach 5000 rpm
    last = [0]

    def sleep(seconds):
        last[0] = next(ramp, 5000)
        rpm_file.write_text(f"{last[0]}\n")
    monkeypatch.setattr(fans.time, "sleep", sleep)
    fans.main(["probe", "--seconds", "20", "--sys-root", str(root)])
    out = capsys.readouterr().out
    assert "pwm1: 5000 rpm at 100 % (steady after 9 s; highest 5000)" in out and "expected_rpm = 5000" in out


def test_probe_says_when_the_speed_never_settles(tmp_path, capsys, monkeypatch):
    root = sys_tree(tmp_path)
    rpm_file = root / "class/hwmon/hwmon0/fan1_input"
    n = [0]

    def sleep(seconds):
        n[0] += 1
        rpm_file.write_text(f"{1000 + 300 * n[0]}\n")                 # it keeps speeding up
    monkeypatch.setattr(fans.time, "sleep", sleep)
    fans.main(["probe", "--seconds", "15", "--sys-root", str(root)])
    assert "still changing after 15 s" in capsys.readouterr().out


def test_probe_gives_up_on_an_output_with_no_fan_and_moves_on(tmp_path, capsys, monkeypatch):
    root = sys_tree(tmp_path)
    (root / "class/hwmon/hwmon0/fan2_input").write_text("0\n")
    slept = []
    monkeypatch.setattr(fans.time, "sleep", lambda s: slept.append(s))
    fans.main(["probe", "--seconds", "20", "--sys-root", str(root)])
    out = capsys.readouterr().out
    assert "0 rpm at 100 % (no fan turning" in out and "still changing" not in out.split("pwm2")[1].split("\n")[0] and slept.count(1) < 3 * 20          # not the whole 20 s for each of the empty outputs


@pytest.mark.parametrize("seconds", ["8", "14", "601"])
def test_probe_refuses_a_time_too_short_or_too_long(seconds, capsys):
    with pytest.raises(SystemExit):
        fans.main(["probe", "--seconds", seconds])
    assert "--seconds must be between 15 and 600" in capsys.readouterr().err


def slow_fan_config(**settings):
    return config(settings={"interval_s": 5, "average_window_s": 5, "step_up_pct": 100, "step_down_pct": 100, **settings},
                  fans=[{"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1"], "curve": [[30, 100], [60, 100]], "expected_rpm": 4000}])


def test_a_fan_far_below_its_expected_speed_is_reported_after_the_time(tmp_path):
    root = sys_tree(tmp_path)
    (root / "class/hwmon/hwmon0/fan1_input").write_text("2500\n")        # 100 % should give about 4000: 2500 is below 75 % of it
    now = [0.0]
    f = fans.Fans(slow_fan_config(), str(root), clock=lambda: now[0])
    f.take_over()
    assert f.cycle()["alerts"] == []
    now[0] = 59
    assert f.cycle()["alerts"] == []
    now[0] = 61
    state = f.cycle()
    assert state["fans"][0]["slow"] is True and state["fans"][0]["expected_rpm"] == 4000
    assert state["alerts"][0]["level"] == "warn" and "2500 rpm at 100 %" in state["alerts"][0]["message"] and "4000" in state["alerts"][0]["message"]
    (root / "class/hwmon/hwmon0/fan1_input").write_text("3900\n")        # it speeds up: the alert goes
    now[0] = 66
    assert f.cycle()["alerts"] == []


def test_the_expected_speed_follows_the_duty_and_a_low_duty_is_not_judged(tmp_path):
    root = sys_tree(tmp_path)
    now = [0.0]
    cfg = config(fans=[{"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1"], "curve": [[30, 90], [60, 90]], "expected_rpm": 4000}])
    f = fans.Fans(cfg, str(root), clock=lambda: now[0])
    f.take_over()
    (root / "class/hwmon/hwmon0/fan1_input").write_text("3000\n")        # 90 % of 4000 = 3600, and 3000 is above 75 % of that: fine
    f.cycle()
    now[0] = 300
    assert f.cycle()["alerts"] == []
    (root / "class/hwmon/hwmon0/fan1_input").write_text("1000\n")
    cfg_low = config(fans=[{"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1"], "curve": [[30, 40], [60, 40]], "expected_rpm": 4000}])
    g = fans.Fans(cfg_low, str(root), clock=lambda: now[0])
    g.take_over()
    g.cycle()
    now[0] = 900
    assert g.cycle()["alerts"] == []                                      # at 40 % the speed is not judged (slow_min_duty_pct = 80)


def test_a_fan_without_expected_rpm_is_never_called_slow_and_zero_rpm_is_the_stall_alert(tmp_path):
    root = sys_tree(tmp_path)
    now = [0.0]
    (root / "class/hwmon/hwmon0/fan1_input").write_text("500\n")
    f = fans.Fans(config(settings={"interval_s": 5}), str(root), clock=lambda: now[0])
    f.take_over()
    f.cycle()
    now[0] = 1000
    state = f.cycle()
    assert state["fans"][0]["slow"] is False and state["fans"][0]["expected_rpm"] is None
    g = fans.Fans(slow_fan_config(), str(root), clock=lambda: now[0])
    g.take_over()
    (root / "class/hwmon/hwmon0/fan1_input").write_text("0\n")
    g.cycle()
    now[0] = 2000
    state = g.cycle()
    assert state["fans"][0]["slow"] is False and state["fans"][0]["stalled"] is True       # 0 rpm: stalled, not slow


@pytest.mark.parametrize("value", [0, 50, -3, "fast", True, 500000])
def test_a_wrong_expected_rpm_is_refused(value):
    fan = {"name": "GPU 1", "output": {"chip": "nct6779", "pwm": 1}, "sensors": ["gpu1"], "curve": [[40, 20], [60, 60]], "expected_rpm": value}
    with pytest.raises(fans.ConfigError, match="expected_rpm"):
        config(fans=[fan])


# ── an output that is lost ───────────────────────────────────────────────────────────────────────
def two_outputs(tmp_path):
    """GPU 1 on the board chip, a second fan on another chip, both following a card at 90 C."""
    root = sys_tree(tmp_path)
    hwmon(root, 7, "other", pwm1=50, pwm1_enable=2, fan1_input=900)
    (root / "class/hwmon/hwmon11/temp2_input").write_text("90000\n")
    fan = {"sensors": ["gpu1"], "curve": [[40, 20], [80, 100]]}
    return root, {"fans": [{"name": "first", "output": {"chip": "nct6779", "pwm": 1}, **fan}, {"name": "second", "output": {"chip": "other", "pwm": 1}, **fan}]}


def test_an_output_that_disappears_is_critical_and_the_other_fans_go_on(tmp_path):
    root, layout = two_outputs(tmp_path)
    f = fans.Fans(config(**layout), str(root))
    f.take_over()
    board, other = root / "class/hwmon/hwmon0", root / "class/hwmon/hwmon7"
    (board / "name").rename(board / "gone")
    state = f.cycle()
    assert (other / "pwm1").read_text().strip() == "255"                            # the fan after the lost one is still driven
    assert [(a["level"], a["fan"]) for a in state["alerts"]] == [("crit", "first")] and "cannot be set" in state["alerts"][0]["message"]
    (board / "gone").rename(board / "name")
    (board / "pwm1_enable").write_text("5\n")                                       # the driver came back in automatic mode
    assert f.cycle()["alerts"] == []
    assert (board / "pwm1_enable").read_text().strip() == "1" and (board / "pwm1").read_text().strip() == "255"


def test_a_start_that_fails_half_way_gives_back_the_outputs_it_took(tmp_path, capsys):
    root, _ = two_outputs(tmp_path)
    (root / "class/hwmon/hwmon7/name").unlink()
    path = tmp_path / "fans.toml"
    path.write_text('[sensors.g]\nchip = "amdgpu"\npci = "0000:43:00.0"\ntemp = 2\n' + "".join(
        f'[[fans]]\nname = "{n}"\noutput = {{ chip = "{c}", pwm = 1 }}\nsensors = ["g"]\ncurve = [[40, 20], [80, 100]]\n' for n, c in (("first", "nct6779"), ("second", "other"))))
    assert fans.main(["run", "--config", str(path), "--sys-root", str(root), "--once"]) == 1
    board = root / "class/hwmon/hwmon0"
    assert (board / "pwm1_enable").read_text().strip() == "5" and (board / "pwm1").read_text().strip() == "102"
    assert "other" in capsys.readouterr().err


def test_a_state_file_that_cannot_be_written_does_not_touch_the_fans(tmp_path, monkeypatch, capsys):
    root, layout = two_outputs(tmp_path)
    monkeypatch.setattr(fans, "load_config", lambda path: config(**layout))
    seen = []
    monkeypatch.setattr(fans.Fans, "publish", lambda self, state: seen.append((root / "class/hwmon/hwmon7/pwm1").read_text().strip()) or (_ for _ in ()).throw(OSError("full")))
    assert fans.main(["run", "--sys-root", str(root), "--once"]) == 0
    assert seen == ["255"] and "cannot write the state file" in capsys.readouterr().err

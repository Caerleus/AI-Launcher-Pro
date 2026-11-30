"""sensors_ignore: a fan header with nothing on it reads 0 RPM for ever; the owner can leave it out of the alarms, and the node says what it left out."""
import pytest

from ainode.config import ConfigError, load_config
from ainode.executor import CommandResult
from ainode.hardware import parse_sensors

from conftest import FakeExecutor, prepare_presets, write_config

# the shape of `sensors` on NODE_A: a board chip with two empty fan headers, and a GPU whose fan stops when idle
NODE_A = """amdgpu-pci-0b00
Adapter: PCI adapter
fan1:           0 RPM  (min =    0 RPM, max = 3500 RPM)
edge:         +24.0°C  (crit = +100.0°C, hyst = -273.1°C)

nct6779-isa-0290
Adapter: ISA adapter
fan1:                   926 RPM  (min =    0 RPM)
fan4:                     0 RPM  (min =    0 RPM)
fan5:                     0 RPM  (min =    0 RPM)
"""


def test_without_a_list_nothing_changes():
    s = parse_sensors(NODE_A)
    assert s["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-0b00)", "fan4 is at 0 RPM (nct6779-isa-0290)", "fan5 is at 0 RPM (nct6779-isa-0290)"]
    assert "ignored" not in s


def test_a_bare_name_matches_that_fan_on_every_chip():
    s = parse_sensors(NODE_A, ["fan4", "fan5"])
    assert s["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-0b00)"] and s["ignored"] == ["nct6779-isa-0290:fan4", "nct6779-isa-0290:fan5"]


def test_chip_and_name_matches_one_chip_only():
    s = parse_sensors(NODE_A, ["amdgpu-pci-0b00:fan1"])
    assert s["alarms"] == ["fan4 is at 0 RPM (nct6779-isa-0290)", "fan5 is at 0 RPM (nct6779-isa-0290)"] and s["ignored"] == ["amdgpu-pci-0b00:fan1"]


def test_a_pattern_can_use_star_and_question_mark():
    assert parse_sensors(NODE_A, ["nct6779-isa-*:fan?"])["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-0b00)"]       # fan1 of the board spins: nothing to ignore there


def test_an_ignored_fan_stays_on_the_page_marked_and_a_working_fan_is_never_hidden():
    s = parse_sensors(NODE_A, ["fan1"])                      # fan1 spins on the board (926 RPM) and is stopped on the gpu
    lines = {ln.split("  ")[0]: ln for ln in s["lines"]}
    assert s["ignored"] == ["amdgpu-pci-0b00:fan1"]
    assert any("amdgpu-pci-0b00: fan1" in ln and "(ignored: sensors_ignore)" in ln for ln in s["lines"])
    assert any("nct6779-isa-0290: fan1" in ln and "ignored" not in ln for ln in s["lines"]) and lines


def test_case_counts_and_a_wrong_name_ignores_nothing():
    assert len(parse_sensors(NODE_A, ["FAN4"])["alarms"]) == 3 and len(parse_sensors(NODE_A, ["fan9"])["alarms"]) == 3


# ── the config key ────────────────────────────────────────────────────────────────────────────────
def test_the_key_defaults_to_nothing_and_loads_a_list(tmp_path):
    assert load_config(write_config(tmp_path)).sensors_ignore == ()
    cfg = load_config(write_config(tmp_path, sensors_ignore=["fan4", "nct6779-isa-0290:fan5", "fan4"]))
    assert cfg.sensors_ignore == ("fan4", "nct6779-isa-0290:fan5")                    # duplicates dropped, order kept


@pytest.mark.parametrize("bad", ["fan4", [["fan4"]], [4], ["fan 4"], ["fan[1-2]"], ["x" * 81], [""], ["a"] * 65 + ["b"], ["fan4;rm"]])
def test_a_bad_value_is_refused(tmp_path, bad):
    if bad == ["a"] * 65 + ["b"]:
        bad = [f"fan{i}" for i in range(65)]
    with pytest.raises(ConfigError, match="sensors_ignore"):
        load_config(write_config(tmp_path, sensors_ignore=bad))


# ── node_status ───────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def status_with(make_service, ignore):
    ex = FakeExecutor(results={("sensors",): CommandResult(("sensors",), 0, NODE_A, "")})
    svc = make_service(executor=ex, **({"sensors_ignore": ignore} if ignore else {}))
    return svc.dispatch("node_status", {}, "test")["sensors"]


def test_node_status_applies_the_list(make_service):
    assert len(status_with(make_service, None)["alarms"]) == 2                  # the card's fan1 is at 0 RPM on a cool card: normal; the two empty headers are not
    s = status_with(make_service, ["nct6779-isa-0290:fan4", "nct6779-isa-0290:fan5"])
    assert s["alarms"] == [] and len(s["ignored"]) == 2


def test_judging_by_temperature_can_be_switched_off(make_service):
    ex = FakeExecutor(results={("sensors",): CommandResult(("sensors",), 0, NODE_A, "")})
    svc = make_service(executor=ex, fan_stop_ok_below_c=0)
    assert len(svc.dispatch("node_status", {}, "test")["sensors"]["alarms"]) == 3

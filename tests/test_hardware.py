from ainode.hardware import parse_sensors, parse_vram

VRAM = """
GPU[0]		: VRAM Total Memory (B): 17163091968
GPU[0]		: VRAM Total Used Memory (B): 1073741824
GPU[1]		: VRAM Total Memory (B): 34359738368
GPU[1]		: VRAM Total Used Memory (B): 0
"""
SENSORS = """amdgpu-pci-4300
Adapter: PCI adapter
fan1:           0 RPM  (min =    0 RPM, max = 3500 RPM)
edge:         +45.0°C  (crit = +100.0°C)
junction:     +47.0°C  (crit = +110.0°C)
fan2:        1200 RPM
power1:       12.00 W
"""


def test_vram_is_converted_to_megabytes_per_gpu():
    assert parse_vram(VRAM) == {"0": {"total_mb": 16368, "used_mb": 1024}, "1": {"total_mb": 32768, "used_mb": 0}}


def test_sensors_keep_temperatures_and_fans_and_flag_a_stopped_fan():
    s = parse_sensors(SENSORS)
    assert len(s["lines"]) == 4 and s["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-4300)"]
    assert all(line.startswith("amdgpu-pci-4300: ") for line in s["lines"])


def test_empty_output_is_fine():
    assert parse_vram("") == {} and parse_sensors("") == {"lines": [], "alarms": []}


COOL = SENSORS            # fan1 at 0 RPM with the edge at 45 °C
HOT = SENSORS.replace("+45.0", "+82.0")
HEADER = """nct6779-isa-0290
Adapter: ISA adapter
fan4:           0 RPM  (min =    0 RPM)
"""


def test_a_stopped_fan_on_a_cool_card_is_not_an_alarm():
    s = parse_sensors(COOL, stop_ok_below_c=60)
    assert s["alarms"] == [] and any("stopped on purpose: the card is at 45 °C" in line for line in s["lines"])


def test_a_stopped_fan_on_a_hot_card_is_an_alarm_that_says_the_temperature():
    assert parse_sensors(HOT, stop_ok_below_c=60)["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-4300) while the card is at 82 °C"]


def test_the_hot_junction_alone_does_not_count_when_the_edge_is_cool():
    s = parse_sensors(COOL.replace("+47.0", "+95.0"), stop_ok_below_c=60)          # edge 45, junction 95
    assert s["alarms"] == []


def test_the_temperature_may_come_before_the_fan_in_the_block():
    text = "amdgpu-pci-4300\nedge:         +40.0°C\nfan1:           0 RPM\n"
    assert parse_sensors(text, stop_ok_below_c=60)["alarms"] == []


def test_no_temperature_to_judge_by_keeps_the_alarm():
    assert parse_sensors(HEADER, stop_ok_below_c=60)["alarms"] == ["fan4 is at 0 RPM (nct6779-isa-0290)"]


def test_zero_turns_the_judgement_off_and_the_ignore_list_still_wins():
    assert parse_sensors(COOL, stop_ok_below_c=0)["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-4300)"]
    assert parse_sensors(HOT, ignore=("fan1",), stop_ok_below_c=60)["alarms"] == []


def test_the_config_value_defaults_to_60_and_is_checked(tmp_path):
    import pytest
    from ainode.config import ConfigError, load_config
    from conftest import write_config
    assert load_config(write_config(tmp_path)).fan_stop_ok_below_c == 60
    assert load_config(write_config(tmp_path, fan_stop_ok_below_c=0)).fan_stop_ok_below_c == 0
    for bad in (101, -1, "hot", True, 55.5):
        with pytest.raises(ConfigError, match="fan_stop_ok_below_c"):
            load_config(write_config(tmp_path, fan_stop_ok_below_c=bad))

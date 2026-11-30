"""PR F: accelerators (reported only) and CPU monitoring from /proc and /sys, with sysfs trees built in a temporary folder."""
from pathlib import Path

import pytest

from ainode import cpumon, inventory

from conftest import FakeDocker, prepare_presets
from test_cpu import FIX, cpu_service, proc_with


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def put(path: Path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text))


def make_cpu(sys: Path, n: int, package=0, cur_khz=2_000_000, lo=800_000, hi=4_000_000, core_throttle=0, package_throttle=0):
    d = sys / "devices/system/cpu" / f"cpu{n}"
    put(d / "topology/physical_package_id", package)
    if cur_khz is not None:
        put(d / "cpufreq/scaling_cur_freq", cur_khz)
        put(d / "cpufreq/cpuinfo_min_freq", lo)
        put(d / "cpufreq/cpuinfo_max_freq", hi)
    if core_throttle is not None:
        put(d / "thermal_throttle/core_throttle_count", core_throttle)
        put(d / "thermal_throttle/package_throttle_count", package_throttle)
    return d


def make_hwmon(sys: Path, idx: int, name: str, temps: dict):
    d = sys / "class/hwmon" / f"hwmon{idx}"
    put(d / "name", name)
    for i, (label, milli) in enumerate(temps.items(), 1):
        put(d / f"temp{i}_input", milli)
        if label:
            put(d / f"temp{i}_label", label)


def machine(tmp_path):
    proc, sys = proc_with(tmp_path, "i5-8400_coffee_lake"), tmp_path / "sys"
    (proc / "loadavg").write_text("0.52 0.40 0.31 1/300 12345\n")
    (proc / "meminfo").write_text("MemTotal: 16384000 kB\nMemFree: 1000000 kB\nMemAvailable: 8192000 kB\nSwapTotal: 4096000 kB\nSwapFree: 3072000 kB\n")
    for n in range(6):
        make_cpu(sys, n, cur_khz=2_000_000 + n * 100_000)
    make_hwmon(sys, 1, "coretemp", {"Package id 0": 45_000, "Core 0": 43_000, "Core 1": 44_500})
    make_hwmon(sys, 0, "acpitz", {"": 27_800})                                          # not a CPU chip: ignored
    return proc, sys


# ── what the monitor reports ──────────────────────────────────────────────────────────────────────
def test_load_memory_swap_frequency_and_temperature(tmp_path):
    proc, sys = machine(tmp_path)
    r = cpumon.CpuMonitor(proc, sys).read()
    assert r["load"] == {"1m": 0.52, "5m": 0.4, "15m": 0.31}
    assert r["memory"] == {"total_mb": 16000, "available_mb": 8000, "used_mb": 8000}
    assert r["swap"] == {"total_mb": 4000, "free_mb": 3000, "used_mb": 1000}
    [pkg] = r["packages"]
    assert pkg["package"] == 0 and pkg["temperature_c"] == 45.0 and pkg["temperature_chip"] == "coretemp-hwmon1"
    assert pkg["sensors"] == [{"chip": "coretemp-hwmon1", "label": "Package id 0", "celsius": 45.0}, {"chip": "coretemp-hwmon1", "label": "Core 0", "celsius": 43.0},
                              {"chip": "coretemp-hwmon1", "label": "Core 1", "celsius": 44.5}]
    assert pkg["frequency"] == {"min_mhz": 2000, "max_mhz": 2500, "avg_mhz": 2250, "limit_mhz": {"min": 800, "max": 4000}}
    assert r["model"].startswith("Intel(R) Core(TM) i5-8400") and r["level"] == "avx2" and r["physical_cores"] == 6
    assert r["battery"] is None and r["warnings"] == []


def test_amd_k10temp_package_temperature(tmp_path):
    proc, sys = machine(tmp_path)
    for p in (sys / "class/hwmon/hwmon1").iterdir():
        p.unlink()
    make_hwmon(sys, 1, "k10temp", {"Tctl": 61_250, "Tccd1": 55_000})
    [pkg] = cpumon.CpuMonitor(proc, sys).read()["packages"]
    assert pkg["temperature_c"] == 61.2 or pkg["temperature_c"] == 61.3
    assert pkg["temperature_chip"] == "k10temp-hwmon1" and {s["label"] for s in pkg["sensors"]} == {"Tctl", "Tccd1"}


def test_two_packages_each_get_their_own_temperature_and_frequency(tmp_path):
    proc = proc_with(tmp_path, "xeon_e5-2670_v2")
    sys = tmp_path / "sys"
    for n in range(8):
        make_cpu(sys, n, package=n // 4, cur_khz=1_000_000 if n < 4 else 3_000_000)
    make_hwmon(sys, 1, "coretemp", {"Package id 0": 40_000})
    make_hwmon(sys, 2, "coretemp", {"Package id 1": 70_000})
    pkgs = cpumon.CpuMonitor(proc, sys).read()["packages"]
    assert [(p["package"], p["temperature_c"], p["frequency"]["avg_mhz"]) for p in pkgs] == [(0, 40.0, 1000), (1, 70.0, 3000)]


def test_without_a_package_sensor_the_hottest_reading_is_used(tmp_path):
    proc, sys = machine(tmp_path)
    for p in (sys / "class/hwmon/hwmon1").iterdir():
        p.unlink()
    make_hwmon(sys, 1, "coretemp", {"Core 0": 50_000, "Core 1": 58_000})
    assert cpumon.CpuMonitor(proc, sys).read()["packages"][0]["temperature_c"] == 58.0


def test_missing_files_give_none_for_that_field_only(tmp_path):
    r = cpumon.CpuMonitor(tmp_path / "no-proc", tmp_path / "no-sys").read()
    assert r["load"] is None and r["memory"] is None and r["swap"] is None and r["battery"] is None and r["throttling"] is None and r["warnings"] == []
    assert all(p["temperature_c"] is None and p["frequency"] is None and p["power_w"] is None for p in r["packages"])
    proc, sys = machine(tmp_path)
    (sys / "class/hwmon/hwmon1/temp1_input").write_text("not a number")
    r = cpumon.CpuMonitor(proc, sys).read()
    assert r["load"] and r["packages"][0]["frequency"]                               # the broken sensor does not take the rest with it


def test_a_vm_without_cpufreq_or_hwmon(tmp_path):
    proc = proc_with(tmp_path, "zen2_ryzen_3700x")
    (proc / "loadavg").write_text("1.0 1.0 1.0 1/1 1\n")
    r = cpumon.CpuMonitor(proc, tmp_path / "sys").read()
    [pkg] = r["packages"]
    assert pkg["temperature_c"] is None and pkg["frequency"] is None and r["load"]["1m"] == 1.0


# ── throttling ────────────────────────────────────────────────────────────────────────────────────
def test_throttling_is_reported_since_the_start_and_since_the_last_call(tmp_path):
    proc, sys = machine(tmp_path)
    mon = cpumon.CpuMonitor(proc, sys)
    first = mon.read()["throttling"]
    assert first["increased_since_start"] is False and first["increased_since_last_call"] is False and mon.read()["warnings"] == []
    make_cpu(sys, 0, core_throttle=3, package_throttle=2)
    make_cpu(sys, 1, core_throttle=1, package_throttle=2)
    second = mon.read()
    t = second["throttling"]
    assert t["core_count"] == 4 and t["package_count"] == 2                          # the package count is one number: both CPUs show the same 2
    assert t["since_start"] == {"core": 4, "package": 2} and t["since_last_call"] == {"core": 4, "package": 2}
    assert t["increased_since_last_call"] is True and t["increased_since_start"] is True
    assert second["warnings"] and "throttled since the last call (core +4, package +2)" in second["warnings"][0]
    third = mon.read()                                                                # nothing new
    assert third["throttling"]["increased_since_last_call"] is False and third["throttling"]["increased_since_start"] is True
    assert len(third["warnings"]) == 1 and "since the node started (core 4, package 2 times)" in third["warnings"][0]


def test_counts_that_were_already_there_when_the_node_started_are_not_news(tmp_path):
    proc, sys = machine(tmp_path)
    make_cpu(sys, 0, core_throttle=50, package_throttle=7)
    mon = cpumon.CpuMonitor(proc, sys)
    r = mon.read()
    assert r["throttling"]["core_count"] == 50 and r["throttling"]["increased_since_start"] is False and r["warnings"] == []


def test_a_counter_that_goes_back_after_a_reset_is_not_a_negative_increase(tmp_path):
    proc, sys = machine(tmp_path)
    make_cpu(sys, 0, core_throttle=10, package_throttle=10)
    mon = cpumon.CpuMonitor(proc, sys)
    make_cpu(sys, 0, core_throttle=2, package_throttle=1)
    r = mon.read()["throttling"]
    assert r["since_start"] == {"core": 0, "package": 0}


def test_no_throttle_files_means_no_throttling_section(tmp_path):
    proc, sys = machine(tmp_path)
    import shutil
    for n in range(6):
        shutil.rmtree(sys / "devices/system/cpu" / f"cpu{n}" / "thermal_throttle")
    assert cpumon.CpuMonitor(proc, sys).read()["throttling"] is None


def test_node_status_carries_the_cpu_and_the_warnings(make_service, tmp_path):
    proc, sys = machine(tmp_path)
    svc = make_service(FakeDocker(), health=lambda h, p: True)
    svc.cpu_monitor = cpumon.CpuMonitor(proc, sys)
    st = svc.dispatch("node_status", {}, "t")
    assert st["warnings"] == [] and st["cpu"]["packages"][0]["temperature_c"] == 45.0
    make_cpu(sys, 2, core_throttle=5, package_throttle=1)
    st = svc.dispatch("node_status", {}, "t")
    assert st["warnings"] and "throttled" in st["warnings"][0] and st["cpu"]["throttling"]["increased_since_start"] is True


# ── power (intel-rapl) ────────────────────────────────────────────────────────────────────────────
def test_power_from_two_rapl_readings_and_null_when_not_readable(tmp_path):
    proc, sys = machine(tmp_path)
    clock = [100.0]
    mon = cpumon.CpuMonitor(proc, sys, clock=lambda: clock[0])
    assert mon.read()["packages"][0]["power_w"] is None                                # nothing exposed
    put(sys / "class/powercap/intel-rapl:0/energy_uj", 1_000_000)
    put(sys / "class/powercap/intel-rapl:0/max_energy_range_uj", 262_143_328_850)
    clock[0] = 110.0
    assert mon.read()["packages"][0]["power_w"] is None                                # first sample: no difference yet
    put(sys / "class/powercap/intel-rapl:0/energy_uj", 1_000_000 + 45_000_000)
    clock[0] = 120.0
    assert mon.read()["packages"][0]["power_w"] == 4.5                                 # 45 J in 10 s
    put(sys / "class/powercap/intel-rapl:0/energy_uj", 500_000)                        # the counter wrapped
    clock[0] = 130.0
    w = mon.read()["packages"][0]["power_w"]
    assert w is not None and w > 0
    (sys / "class/powercap/intel-rapl:0/energy_uj").unlink()                           # (root-only on many kernels: unreadable)
    clock[0] = 140.0
    assert mon.read()["packages"][0]["power_w"] is None


# ── battery ───────────────────────────────────────────────────────────────────────────────────────
def power_supply(sys, name, **files):
    for k, v in files.items():
        put(sys / "class/power_supply" / name / k, v)


def test_a_laptop_on_battery_and_on_ac(tmp_path):
    proc, sys = machine(tmp_path)
    power_supply(sys, "BAT0", type="Battery", status="Discharging", capacity=71)
    power_supply(sys, "AC", type="Mains", online=0)
    b = cpumon.CpuMonitor(proc, sys).read()["battery"]
    assert b == {"batteries": [{"name": "BAT0", "status": "Discharging", "capacity_pct": 71}], "ac_online": False, "on_battery": True}
    power_supply(sys, "AC", type="Mains", online=1)
    power_supply(sys, "BAT0", status="Charging")
    b = cpumon.CpuMonitor(proc, sys).read()["battery"]
    assert b["on_battery"] is False and b["ac_online"] is True and b["batteries"][0]["status"] == "Charging"


def test_battery_without_a_mains_entry_uses_its_status(tmp_path):
    proc, sys = machine(tmp_path)
    power_supply(sys, "BAT0", type="Battery", status="Discharging", capacity=50)
    assert cpumon.CpuMonitor(proc, sys).read()["battery"]["on_battery"] is True
    power_supply(sys, "BAT0", status="Full")
    assert cpumon.CpuMonitor(proc, sys).read()["battery"]["on_battery"] is None


def test_a_desktop_has_no_battery_and_other_supplies_are_ignored(tmp_path):
    proc, sys = machine(tmp_path)
    power_supply(sys, "AC", type="Mains", online=1)
    power_supply(sys, "hidpp_battery_0", type="Battery", status="Discharging", capacity=30)      # a wireless mouse is a Battery too
    assert cpumon.battery(sys)["batteries"][0]["name"] == "hidpp_battery_0"                      # (reported as it is: the kernel calls it a battery)
    assert cpumon.battery(tmp_path / "nothing") is None


def test_doctor_warns_when_the_machine_runs_on_battery(tmp_path):
    from test_cpu import doctor
    sys = tmp_path / "dsys"
    power_supply(sys, "BAT0", type="Battery", status="Discharging", capacity=44)
    power_supply(sys, "ADP1", type="Mains", online=0)
    c = doctor(tmp_path, "i5-8400_coffee_lake")["power"]
    assert c.status == "warn" and "running on battery" in c.detail and "BAT0 44% Discharging" in c.detail
    power_supply(sys, "ADP1", type="Mains", online=1)
    ac = doctor(tmp_path, "i5-8400_coffee_lake")["power"]
    assert ac.status == "ok" and "on AC power" in ac.detail


# ── accelerators: reported, never used ────────────────────────────────────────────────────────────
def test_an_intel_npu_is_reported_and_marked_not_usable(tmp_path):
    sys, dev, proc = tmp_path / "sys", tmp_path / "dev", tmp_path / "proc"
    proc.mkdir()
    (dev / "accel").mkdir(parents=True)
    (dev / "accel" / "accel0").write_text("")
    drv = tmp_path / "drivers" / "intel_vpu"
    drv.mkdir(parents=True)
    (sys / "class/accel/accel0/device").mkdir(parents=True)
    (sys / "class/accel/accel0/device/driver").symlink_to(drv)
    assert inventory.accelerators(proc, sys, dev) == [{"name": "Intel NPU", "source": "/sys/class/accel/accel0", "driver": "intel_vpu", "usable_by_node": False}]


def test_an_amd_xdna_npu_and_a_module_without_a_device_node(tmp_path):
    sys, dev, proc = tmp_path / "sys", tmp_path / "dev", tmp_path / "proc"
    proc.mkdir()
    (proc / "modules").write_text("amdxdna 100 0 - Live 0x0\nsnd 1 0 - Live 0x0\n")
    [a] = inventory.accelerators(proc, sys, dev)
    assert a["name"] == "AMD XDNA NPU" and a["driver"] == "amdxdna" and a["usable_by_node"] is False and "kernel module amdxdna" in a["source"]


def test_a_bare_accel_node_is_still_listed_and_a_driver_is_not_double_counted(tmp_path):
    sys, dev, proc = tmp_path / "sys", tmp_path / "dev", tmp_path / "proc"
    proc.mkdir()
    dev.mkdir()
    (dev / "accel1").write_text("")
    (proc / "modules").write_text("intel_vpu 1 0 - Live 0x0\n")
    out = inventory.accelerators(proc, sys, dev)
    assert [a["usable_by_node"] for a in out] == [False, False] and [a["name"] for a in out] == ["accelerator", "Intel NPU"]


def test_no_accelerators_is_an_empty_list_and_every_entry_says_not_usable(tmp_path):
    assert inventory.accelerators(tmp_path / "p", tmp_path / "s", tmp_path / "d") == []


def test_node_inventory_lists_the_accelerators(make_service, tmp_path):
    svc = cpu_service(make_service, tmp_path)
    (tmp_path / "proc" / "modules").write_text("intel_vpu 1 0 - Live 0x0\n")
    svc._inventory_roots.update(sys=tmp_path / "sys", dev=tmp_path / "dev")
    acc = svc.dispatch("node_inventory", {}, "t")["accelerators"]
    assert acc and all(a["usable_by_node"] is False for a in acc)

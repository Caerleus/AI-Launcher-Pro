"""`gpu_no_read`: a card the node must never touch, by any road: no file of it with a live value is opened, and no command that would read it is run."""
import builtins
import inspect
import io
import os
from pathlib import Path

import pytest

from ainode import gpubackends
from ainode.config import ConfigError, load_config
from ainode.permissions import Level
from conftest import FakeExecutor, ok, write_config

SICK, GOOD = "0000:03:00.0", "0000:0b:00.0"
UID = "0123456789abcd01"
# what the driver and the kernel keep in memory: which card it is, never how it is
IDENTITY = {"class", "vendor", "device", "uevent", "unique_id", "subsystem_vendor", "subsystem_device", "revision", "boot_vga", "mem_info_vram_total", "name"}


def card(sys, address, uid, n):
    d = sys / "bus/pci/devices" / address
    h = d / f"hwmon/hwmon{n}"
    h.mkdir(parents=True)
    (d / f"drm/card{n}").mkdir(parents=True)
    (d / f"drm/renderD{128 + n}").mkdir()
    files = {"class": "0x030000", "vendor": "0x1002", "device": "0x66a1", "unique_id": uid, "uevent": f"DRIVER=amdgpu\nPCI_SLOT_NAME={address}", "gpu_busy_percent": "3",
             "pp_dpm_sclk": "0: 859Mhz\n1: 860Mhz *", "pp_dpm_mclk": "0: 350Mhz *", "mem_info_vram_total": str(16 << 30), "mem_info_vram_used": str(1 << 30), "current_link_speed": "8.0 GT/s PCIe",
             "current_link_width": "16", "max_link_speed": "8.0 GT/s PCIe", "max_link_width": "16", "power_dpm_force_performance_level": "auto", "aer_dev_correctable": "TOTAL_ERR_COR 0"}
    for k, v in files.items():
        (d / k).write_text(v)
    for k, v in {"name": "amdgpu", "temp1_input": "30000", "temp1_label": "edge", "temp2_input": "41000", "temp2_label": "junction", "temp3_input": "35000", "temp3_label": "mem",
                 "power1_input": "17000000", "power1_cap": "190000000", "pwm1": "76", "pwm1_enable": "2"}.items():
        (h / k).write_text(v)
    (h / "device").symlink_to(d)
    for node in (f"card{n}", f"renderD{128 + n}"):
        c = sys / "class/drm" / node
        c.mkdir(parents=True)
        (c / "device").symlink_to(d)
    (sys / "class/hwmon").mkdir(parents=True, exist_ok=True)
    (sys / f"class/hwmon/hwmon{n}").symlink_to(h)


@pytest.fixture
def machine(make_service, hermetic_machine, monkeypatch):
    sys = hermetic_machine / "sys"
    card(sys, SICK, UID, 1)
    card(sys, GOOD, "0123456789abcd02", 0)
    cpu = sys / "class/hwmon/hwmon9"
    cpu.mkdir()
    (cpu / "name").write_text("k10temp")
    for n in (128, 129):
        node = hermetic_machine / f"dev/dri/renderD{n}"
        node.parent.mkdir(parents=True, exist_ok=True)
        node.write_text("")
    reads: list[str] = []
    real, real_io = builtins.open, io.open

    def spy(opener):
        def opened(file, *a, **k):
            if isinstance(file, (str, os.PathLike)):
                path = Path(file)
                if f"/{SICK}/" in str(path.resolve()) + "/":
                    reads.append(path.name)
            return opener(file, *a, **k)
        return opened
    monkeypatch.setattr(builtins, "open", spy(real))
    monkeypatch.setattr(io, "open", spy(real_io))

    def make(**kw):
        ran: list[tuple] = []

        def handler(argv):
            ran.append(argv)
            return ok(argv, "")
        gpus = kw.pop("gpus", {"0": ["/dev/dri/card0", "/dev/dri/renderD128"], "1": ["/dev/dri/card1", "/dev/dri/renderD129"]})
        return make_service(FakeExecutor(handler=handler), gpus=gpus,
                            gpu_health={"load_test": {"image": "bench:1", "command": ["/app/bench"]}}, **kw), ran, reads
    return make


def everything(svc):
    """Every action that only looks, the sampler of the history and the load test."""
    looked = [name for name, a in svc.actions().items() if a._action_level == Level.READ and name != "update_check"
              and all(p.default is not inspect.Parameter.empty for p in inspect.signature(a).parameters.values())]
    assert {"node_status", "node_gpu", "node_gpu_health", "node_boot", "node_pcie", "node_inventory", "model_load_options"} <= set(looked)
    for name in looked:
        svc.dispatch(name, {}, "test")
    svc.sample()
    svc.run_gpu_load_test()


@pytest.mark.parametrize("name", [UID, UID.upper(), "03:00.0", SICK])
@pytest.mark.parametrize("configured", [True, False])
def test_nothing_reads_the_card(machine, name, configured):
    svc, ran, reads = machine(gpu_no_read=[name], **({} if configured else {"gpus": {}}))
    everything(svc)
    assert set(reads) <= IDENTITY, f"live values were read: {set(reads) - IDENTITY}"
    assert not [a for a in ran if a[0] == "rocm-smi"]
    assert not [a for a in ran if a[0] == "lspci" and ("03:00.0" in " ".join(a) or "-s" not in a)]
    tested = [" ".join(a) for a in ran if a[:2] == ("docker", "run")]
    assert not [t for t in tested if "renderD129" in t] and bool(tested) == configured
    sensors = [a for a in ran if a[0] == "sensors"]
    assert sensors and all(a == ("sensors", "amdgpu-pci-0b00", "k10temp-*") for a in sensors)


def test_the_spy_sees_the_reads_when_the_option_is_off(machine):
    svc, ran, reads = machine()
    everything(svc)
    assert "pp_dpm_sclk" in reads and [a for a in ran if a[0] == "rocm-smi"] and [a for a in ran if a[0] == "lspci" and SICK in a] and ("sensors",) in ran


def test_the_other_card_is_still_read_and_the_unread_one_says_why(machine):
    svc, _, _ = machine(gpu_no_read=[UID])
    good, sick = svc.node_status()["gpus"]
    assert good["available"] and good["temperature_c"] == 41.0 and good["temperatures_c"] == {"edge": 30.0, "junction": 41.0, "memory": 35.0} and good["power_w"] == 17.0
    assert sick["available"] is False and sick["read"] is False and "gpu_no_read" in sick["reason"]
    assert [g["address"] for g in svc.node_gpu_health(probe=False)["gpus"]] == [GOOD]
    assert svc.launcher._cards("1") == ("1",)                              # a model can still be loaded on it


def test_a_wrong_value_is_refused(tmp_path):
    for bad in ("0123456789abcd01", ["../x"], [3], ["zz"]):
        with pytest.raises((ConfigError, ValueError), match="gpu_no_read"):
            load_config(write_config(tmp_path, gpu_no_read=bad))


def test_no_chip_left_means_no_sensors_at_all(tmp_path, make_service):
    svc = make_service(gpu_no_read=[SICK])
    assert gpubackends.sensors_command(svc.config, tmp_path) is None

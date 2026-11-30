"""The Windows readers: PowerShell's JSON is parsed into the shapes the Linux readers give. Nothing here needs Windows; the JSON is what the sections print."""
import json
import re

import pytest

from ainode import winsys
from ainode.executor import CommandResult
from ainode.service import ActionFailed

from conftest import FakeExecutor

SYSTEM = {"boot": "2026-11-11T08:00:00.0000000Z", "os": "Microsoft Windows 10 Pro", "build": "19045", "total_kb": 33554432, "free_kb": 25165824,
          "cpu": {"name": "Intel(R) Xeon(R) CPU E5-2680 v2 @ 2.80GHz", "cores": 10, "threads": 20, "mhz": 2800, "max_mhz": 2800, "load": 12, "socket": "SOCKET 0"},
          "disks": [{"name": "C:", "label": "Windows", "size": 214748364800, "free": 107374182400}],
          "pagefile": {"total_mb": 4096, "used_mb": 512}, "battery": [], "thermal": []}
NETWORK = {"adapters": [{"name": "Ethernet", "desc": "Realtek PCIe GbE", "idx": 7, "mac": "00-E0-4C-1B-C3-F2", "status": "Up", "speed": 1000000000,
                         "hardware": True, "virtual": False, "media": "802.3"},
                        {"name": "Wi-Fi", "desc": "Intel Wireless", "idx": 9, "mac": "AA-BB-CC-00-11-22", "status": "Disconnected", "speed": 0,
                         "hardware": True, "virtual": False, "media": "Native 802.11"},
                        {"name": "vEthernet (Default Switch)", "desc": "Hyper-V", "idx": 12, "mac": "00-15-5D-00-00-01", "status": "Up", "speed": 10000000000,
                         "hardware": False, "virtual": True, "media": "Unspecified"}],
           "addresses": [{"idx": 7, "ip": "172.16.1.15", "prefix": 24, "dhcp": False}], "ipv6": [{"name": "Ethernet", "enabled": False}],
           "power": [{"name": "Ethernet", "magic": "Enabled", "pattern": "Disabled"}]}
GPU = {"controllers": [{"name": "AMD Radeon RX 6800", "pnp": "PCI\\VEN_1002&DEV_73BF&SUBSYS_0E3A1002&REV_C3\\4&1", "driver": "31.0.21910.5", "ram": 4293918720, "status": "OK"},
                       {"name": "AMD Radeon RX 6800", "pnp": "PCI\\VEN_1002&DEV_73BF&SUBSYS_0E3A1002&REV_C3\\4&2", "driver": "31.0.21910.5", "ram": 4293918720, "status": "OK"},
                       {"name": "Microsoft Basic Render Driver", "pnp": "ROOT\\BasicRender\\0000", "driver": "10.0", "ram": 0, "status": "OK"}],
       "memory": [{"id": "PCI\\VEN_1002&DEV_73BF&REV_C3", "bytes": 17163091968}],
       "usage": [{"inst": "luid_0x00000000_0x0000AAAA_phys_0", "bytes": 1073741824}, {"inst": "luid_0x00000000_0x0000BBBB_phys_0", "bytes": 2147483648}]}
PROCESSES = [{"pid": 4321, "name": "llama-server", "cpu": 380, "mem_mb": 9000, "seconds": 120}, {"pid": 8, "name": "python", "cpu": 3, "mem_mb": 80, "seconds": 9000}]
PORTS = [{"addr": "172.16.1.15", "port": 8700, "pid": 100, "name": "python"}, {"addr": "0.0.0.0", "port": 135, "pid": 900, "name": "svchost"}]


def fake_powershell(extra=None):
    answers = {"Win32_OperatingSystem": SYSTEM, "Get-NetAdapter": NETWORK, "Win32_VideoController": GPU,
               "Win32_PerfFormattedData": PROCESSES, "Get-NetTCPConnection": PORTS, **(extra or {})}

    def handler(argv):
        if argv[0] != "powershell.exe":
            return None
        script = argv[-1]
        for key, data in answers.items():
            if key in script:
                return CommandResult(argv, 0, json.dumps(data), "")
        return None
    return handler


@pytest.fixture
def host():
    ex = FakeExecutor(handler=fake_powershell())
    now = [0.0]
    h = winsys.WindowsHost(ex, clock=lambda: now[0], feature_probe=lambda n: n in (winsys.PF_AVX,))        # an AVX CPU without avx2: Ivy Bridge
    h.clock, h.executor_calls = now, ex
    return h


def test_cpu_features_and_level_come_from_the_kernel_probe(host):
    info = host.cpu_info()
    assert info["model"].startswith("Intel(R) Xeon")
    assert (info["logical_cores"], info["physical_cores"], info["packages"]) == (20, 10, 1)
    assert info["level"] == "avx" and info["features"]["avx"] and not info["features"]["avx2"]
    assert host.features_level() == "avx"
    full = winsys.cpu_features(lambda n: True)
    assert full["avx2"] and full["fma"] and full["avx512f"] and winsys.cpu_level(full) == "avx512"


def test_one_powershell_start_serves_several_readings_within_the_cache_time(host):
    host.cpu_info(), host.inventory(), host.cpu_status(), host.system_text()
    assert sum("Win32_OperatingSystem" in c[-1] for c in host.executor_calls.calls) == 1
    host.clock[0] = 60.0
    host.cpu_info()
    assert sum("Win32_OperatingSystem" in c[-1] for c in host.executor_calls.calls) == 2


def test_uptime_memory_and_system_text(host):
    assert winsys.uptime_seconds(SYSTEM, now=1794384000.0) is not None
    assert winsys.parse_memory(SYSTEM) == {"total_mb": 32768, "available_mb": 24576}
    text = host.system_text()
    assert "Mem:  total 32768 MB  used 8192 MB  available 24576 MB" in text["memory"] and "Swap: total 4096 MB  used 512 MB" in text["memory"]
    assert re.search(r"C:\s+200\.0\s+100\.0\s+100\.0\s+Windows", text["disk"])


def test_network_wake_paths_only_the_wired_adapter_with_magic_packet_enabled(host):
    ids = host.identity()
    by_name = {i["name"]: i for i in ids["interfaces"]}
    assert by_name["Ethernet"]["mac"] == "00:e0:4c:1b:c3:f2" and by_name["Ethernet"]["medium"] == "wired"
    assert by_name["Ethernet"]["ipv4"] == [{"address": "172.16.1.15", "prefix": 24, "dynamic": False, "broadcast": "172.16.1.255"}]
    assert by_name["Wi-Fi"]["wake"]["can_wake_node"] is False and "wifi" in by_name["Wi-Fi"]["wake"]["reason"]
    assert by_name["vEthernet (Default Switch)"]["medium"] == "virtual"
    assert ids["wake_paths"] == [{"interface": "Ethernet", "mac": "00:e0:4c:1b:c3:f2", "broadcast": ["172.16.1.255"], "wake_on_lan_enabled": True}]
    assert host.inventory()["interfaces"][0] == {"name": "Ethernet", "mac": "00:e0:4c:1b:c3:f2", "state": "up", "speed_mbps": 1000, "ipv6_enabled": False}


def test_wake_on_lan_not_enabled_or_unknown():
    data = json.loads(json.dumps(NETWORK))
    data["power"][0]["magic"] = "Disabled"
    ethernet = winsys.parse_network(data)[0]
    assert ethernet["wake"]["can_wake_node"] and ethernet["wake"]["wake_on_lan_enabled"] is False
    data["power"] = []
    ethernet = winsys.parse_network(data)[0]
    assert ethernet["wake"]["can_wake_node"] is False and "does not report" in ethernet["wake"]["reason"]


def test_gpus_use_the_registry_size_not_the_four_gb_cim_value(host):
    gpus = host.gpus()
    assert [g["name"] for g in gpus] == ["AMD Radeon RX 6800", "AMD Radeon RX 6800"]          # the basic render driver is not a GPU
    assert all(g["total_mb"] == 16368 and g["vendor"] == "AMD" and g["device_id"] == "73bf" for g in gpus)
    assert [g["used_mb"] for g in gpus] == [1024, 2048]


def test_single_item_and_empty_answers_from_powershell():
    assert winsys.format_processes(PROCESSES[0]).splitlines()[1].endswith("llama-server")        # one object, not a list
    assert winsys.parse_gpus({"controllers": [], "memory": None, "usage": None}) == []
    assert winsys.parse_network(None) == [] and winsys.format_system(None)["disk"] == "disk is not available"


def test_a_failing_section_gives_none_and_never_raises():
    ex = FakeExecutor(handler=lambda argv: CommandResult(argv, 1, "", "Access is denied") if argv[0] == "powershell.exe" else None)
    h = winsys.WindowsHost(ex, feature_probe=lambda n: False)
    assert h.inventory()["cpu"]["model"] is None and h.inventory()["memory"] == {"total_mb": None, "available_mb": None}
    assert "Access is denied" in h.last_error["system"]
    assert h.processes_text() == "processes are not available"
    ex2 = FakeExecutor(handler=lambda argv: CommandResult(argv, 0, "not json", "") if argv[0] == "powershell.exe" else None)
    assert winsys.WindowsHost(ex2, feature_probe=lambda n: False).gpus() == []


def test_every_script_is_one_line_per_statement_safe_for_the_command_line():
    for name, script in winsys.SCRIPTS.items():
        assert "\x00" not in script and script.count("(") == script.count(")") and script.count("{") == script.count("}"), name
        assert script.rstrip().endswith("ConvertTo-Json -Depth 5 -Compress"), name


# ── through the service ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def win_service(make_service):
    ex = FakeExecutor(handler=fake_powershell())
    svc = make_service(ex, suspend_enabled=True)
    svc._win = winsys.WindowsHost(ex, feature_probe=lambda n: n == winsys.PF_AVX)
    return svc, ex


def test_service_read_tools_answer_from_windows(win_service):
    svc, _ = win_service
    assert svc.dispatch("node_info", {}, "t")["cpu_level"] == "avx"
    assert [g["name"] for g in svc.dispatch("node_info", {}, "t")["gpus_detected"]] == ["AMD Radeon RX 6800"] * 2
    assert svc.dispatch("node_inventory", {}, "t")["memory"]["total_mb"] == 32768
    assert svc.dispatch("node_identity", {}, "t")["wake_paths"][0]["interface"] == "Ethernet"
    assert "Mem:" in svc.dispatch("node_system", {}, "t")["memory"]
    assert "llama-server" in svc.dispatch("node_processes", {}, "t")["output"]
    assert "8700" in svc.dispatch("node_ports", {}, "t")["output"]
    gpu = svc.dispatch("node_gpu", {}, "t")
    assert gpu["available"] and [g["total_mb"] for g in gpu["gpus"]] == [16368, 16368]
    status = svc.dispatch("node_status", {}, "t")
    assert status["cpu"]["load"] == {"percent": 12.0} and status["cpu"]["memory"]["used_mb"] == 8192 and status["sensors"] is None
    assert not any(c[0] in ("sensors", "ps", "ss", "free", "df", "uptime") for c in svc.executor.calls)       # no Linux command is tried on Windows


def test_windows_power_commands(win_service):
    svc, ex = win_service
    ex.results[tuple(winsys.SHUTDOWN_COMMAND)] = CommandResult(tuple(winsys.SHUTDOWN_COMMAND), 0, "", "")
    ex.results[tuple(winsys.SHUTDOWN_CANCEL_COMMAND)] = CommandResult(tuple(winsys.SHUTDOWN_CANCEL_COMMAND), 0, "", "")
    assert svc.dispatch("node_shutdown", {}, "t")["done"] is True
    assert ex.calls[-1] == tuple(winsys.SHUTDOWN_COMMAND)
    assert svc.dispatch("node_shutdown_cancel", {}, "t")["done"] is True
    assert ex.calls[-1] == tuple(winsys.SHUTDOWN_CANCEL_COMMAND)
    ex.results[tuple(winsys.SHUTDOWN_COMMAND)] = CommandResult(tuple(winsys.SHUTDOWN_COMMAND), 5, "", "Access is denied.(5)")
    with pytest.raises(ActionFailed, match="Access is denied"):
        svc.dispatch("node_shutdown", {}, "t")


def test_windows_suspend_asks_for_sleep_not_hibernate(win_service):
    svc, ex = win_service
    later = []
    svc._run_later = lambda delay, fn: later.append(fn)
    out = svc.dispatch("node_suspend", {}, "t")
    assert out["can_be_woken"] is True and out["wake_paths"][0]["interface"] == "Ethernet"
    later[0]()
    assert ex.calls[-1][-1] == winsys.SUSPEND_SCRIPT and "Suspend" in winsys.SUSPEND_SCRIPT and "Hibernate" not in winsys.SUSPEND_SCRIPT

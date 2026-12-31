"""Item 3b: reading the hardware per backend, sensor chip labels, `ainode doctor` per backend, the 'render' group."""
import json
from pathlib import Path

import pytest

from ainode.cli import run_doctor
from ainode.gpubackends import NVIDIA_QUERY, ROCM_QUERY, parse_nvidia_csv, read_sysfs_gpu
from ainode.hardware import parse_sensors
from ainode.executor import CommandResult

from conftest import GPUS, FakeExecutor, add_preset, ok, prepare_presets, write_config

FIX = Path(__file__).parent / "fixtures"
MIXED = {
    "0": {"backend": "rocm", "devices": ["/dev/dri/card1", "/dev/dri/renderD128"]},
    "1": {"backend": "nvidia", "index": 0},
    "2": {"backend": "vulkan", "devices": ["/dev/dri/renderD130"]},
    "3": {"backend": "intel", "devices": ["/dev/dri/renderD131"]},
    "4": {"backend": "nvidia", "index": 1},
}
VRAM = "GPU[0]\t\t: VRAM Total Memory (B): 17163091968\nGPU[0]\t\t: VRAM Total Used Memory (B): 1073741824\n"


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def fixture(name):
    return (FIX / name).read_text()


def sysfs(root: Path, name: str, **files):
    """A /sys/class/drm/<name>/device tree with the given files (hwmon files are given as 'hwmon/hwmon0/temp1_input')."""
    base = root / "class/drm" / name / "device"
    base.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_text(text)
    return base


# ── parsers ───────────────────────────────────────────────────────────────────────────────────────
def test_nvidia_csv_is_parsed():
    assert parse_nvidia_csv(fixture("nvidia_smi_two_gpus.csv")) == {
        0: {"total_mb": 24564, "used_mb": 1021, "temperature_c": 46, "utilization_pct": 7, "power_w": 38.52},
        1: {"total_mb": 24576, "used_mb": 23890, "temperature_c": 71, "utilization_pct": 98, "power_w": 312.45}}


def test_nvidia_values_the_card_does_not_give_are_none():
    t = parse_nvidia_csv(fixture("nvidia_smi_not_supported.csv"))
    assert t[0]["power_w"] is None and t[0]["total_mb"] == 8192
    assert t[1] == {"total_mb": None, "used_mb": None, "temperature_c": None, "utilization_pct": None, "power_w": None}


@pytest.mark.parametrize("text", ["", "garbage\n", "0, 1, 2\n", "a, 1, 2, 3, 4, 5\n"])
def test_nvidia_garbage_gives_nothing(text):
    assert parse_nvidia_csv(text) == {}


def test_nvidia_driver_error_text_gives_nothing():
    assert parse_nvidia_csv(fixture("nvidia_smi_no_driver.txt")) == {}


def test_sysfs_reads_what_the_driver_exposes(tmp_path):
    sysfs(tmp_path, "renderD130", mem_info_vram_total=str(8 * 1024**3), mem_info_vram_used=str(1024**3), gpu_busy_percent="33\n",
          **{"hwmon/hwmon3/temp1_input": "52000\n", "hwmon/hwmon3/power1_average": "45500000\n"})
    assert read_sysfs_gpu(tmp_path, ("/dev/dri/renderD130",)) == {
        "total_mb": 8192, "used_mb": 1024, "temperature_c": 52.0, "utilization_pct": 33, "power_w": 45.5}


def test_sysfs_with_only_some_files_does_not_invent_the_rest(tmp_path):
    sysfs(tmp_path, "renderD131", **{"hwmon/hwmon1/temp1_input": "61500"})
    row = read_sysfs_gpu(tmp_path, ("/dev/dri/renderD131",))
    assert row["temperature_c"] == 61.5 and row["total_mb"] is None and row["power_w"] is None and row["utilization_pct"] is None


def test_sysfs_uses_the_first_device_that_exists_and_ignores_junk(tmp_path):
    sysfs(tmp_path, "card2", mem_info_vram_total="oops", mem_info_vram_used="", gpu_busy_percent="7")
    row = read_sysfs_gpu(tmp_path, ("/dev/dri/card9", "/dev/dri/card2"))
    assert row["utilization_pct"] == 7 and row["total_mb"] is None
    assert read_sysfs_gpu(tmp_path, ("/dev/dri/card9",)) is None


# ── sensors with their chip ───────────────────────────────────────────────────────────────────────
def test_every_sensor_line_carries_its_chip_and_the_alarm_names_the_device():
    s = parse_sensors(fixture("sensors_two_chips.txt"))
    assert s["lines"] == ["k10temp-pci-00c3: Tctl:         +51.2°C",
                          "amdgpu-pci-4300: fan1:           0 RPM  (min =    0 RPM, max = 3500 RPM)  ALARM",
                          "amdgpu-pci-4300: edge:         +45.0°C  (crit = +100.0°C)",
                          "nouveau-pci-0100: fan1:        1100 RPM"]
    assert s["alarms"] == ["fan1 is at 0 RPM (amdgpu-pci-4300)"]          # nouveau's fan1 is fine, and a human can tell the two apart


def test_sensor_lines_without_a_header_have_no_label():
    assert parse_sensors("fan1:  0 RPM\nedge:  +45.0°C\n") == {"lines": ["fan1:  0 RPM", "edge:  +45.0°C"], "alarms": ["fan1 is at 0 RPM"]}


# ── node_status / node_gpu per backend ────────────────────────────────────────────────────────────
def docker_ok(extra):
    def handler(argv):
        if argv[:2] == ("docker", "version"):
            return ok(argv, "27.0\n")
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "")
        return extra.get(argv)
    return handler


def service(make_service, tmp_path, results, gpus=MIXED, **kw):
    ex = FakeExecutor(handler=docker_ok({tuple(k): v for k, v in results.items()}))
    return _svc(make_service, ex, gpus, tmp_path, **kw)


def _svc(make_service, ex, gpus, tmp_path, **kw):
    svc = make_service(ex, gpus=gpus, **kw)
    svc._inventory_roots["sys"] = tmp_path / "sys"
    return svc


def test_node_gpu_reports_every_backend_and_one_missing_tool_is_not_an_error(make_service, tmp_path):
    sysfs(tmp_path / "sys", "renderD130", mem_info_vram_total=str(8 * 1024**3), mem_info_vram_used="0", gpu_busy_percent="5")
    results = {tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, fixture("nvidia_smi_two_gpus.csv")),
               tuple(ROCM_QUERY): ok(("rocm-smi",), VRAM)}
    svc = service(make_service, tmp_path, results)
    out = svc.dispatch("node_gpu", {}, "t")
    by = {g["card"]: g for g in out["gpus"]}
    assert [g["backend"] for g in out["gpus"]] == ["rocm", "nvidia", "vulkan", "intel", "nvidia"]
    assert by["0"]["available"] and by["0"]["total_mb"] == 16368 and by["0"]["used_mb"] == 1024
    assert by["1"]["temperature_c"] == 46 and by["1"]["power_w"] == 38.52 and by["4"]["utilization_pct"] == 98
    assert by["2"]["available"] and by["2"]["total_mb"] == 8192 and by["2"]["utilization_pct"] == 5
    assert by["3"]["available"] is False and "not found" in by["3"]["reason"] and by["3"]["total_mb"] is None
    assert out["available"] is True


def test_missing_nvidia_smi_marks_only_the_nvidia_cards(make_service, tmp_path):
    results = {tuple(ROCM_QUERY): ok(("rocm-smi",), VRAM)}
    out = service(make_service, tmp_path, results).dispatch("node_status", {}, "t")
    by = {g["card"]: g for g in out["gpus"]}
    assert by["0"]["available"] is True
    assert by["1"]["available"] is False and "nvidia-smi is not available" in by["1"]["reason"] and by["4"]["available"] is False
    assert out["vram"] == {"0": {"total_mb": 16368, "used_mb": 1024}}              # the legacy rocm view is unchanged
    assert out["docker_available"] is True


def test_missing_rocm_smi_marks_only_the_rocm_cards(make_service, tmp_path):
    results = {tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, fixture("nvidia_smi_two_gpus.csv"))}
    out = service(make_service, tmp_path, results).dispatch("node_status", {}, "t")
    by = {g["card"]: g for g in out["gpus"]}
    assert by["0"]["available"] is False and by["1"]["available"] is True and out["vram"] is None


def test_nvidia_index_not_listed(make_service, tmp_path):
    results = {tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, "0, 8192, 1, 40, 1, 20.0\n")}
    by = {g["card"]: g for g in service(make_service, tmp_path, results).dispatch("node_gpu", {}, "t")["gpus"]}
    assert by["1"]["available"] and by["4"]["available"] is False and "does not list index 1" in by["4"]["reason"]


def test_a_node_without_amd_cards_does_not_call_rocm_smi(make_service, tmp_path):
    ex = FakeExecutor(handler=docker_ok({tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, fixture("nvidia_smi_two_gpus.csv"))}))
    svc = _svc(make_service, ex, {"0": {"backend": "nvidia", "index": 0}}, tmp_path)
    out = svc.dispatch("node_gpu", {}, "t")
    assert out["gpus"][0]["backend"] == "nvidia" and out["available"] is True and out["output"] == ""
    svc.dispatch("node_status", {}, "t")
    assert not any(c[0] == "rocm-smi" for c in ex.calls)


def test_the_old_all_rocm_node_still_gets_its_old_fields(make_service, tmp_path):
    ex = FakeExecutor(handler=docker_ok({tuple(ROCM_QUERY): ok(("rocm-smi",), VRAM)}))
    out = make_service(ex).dispatch("node_status", {}, "t")
    assert out["vram"] == {"0": {"total_mb": 16368, "used_mb": 1024}} and out["gpus"][0]["backend"] == "rocm"


def test_a_backend_reads_its_own_cards(tmp_path):
    from ainode.config import load_config
    from ainode.gpubackends import backend_for
    cfg = load_config(write_config(tmp_path, gpus=MIXED))
    ex = FakeExecutor({tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, fixture("nvidia_smi_two_gpus.csv"))})
    b = backend_for("nvidia", cfg, ex)
    out = b.read(["1", "4"])
    assert (out["1"]["total_mb"], out["1"]["used_mb"]) == (24564, 1021) and (out["4"]["temperature_c"], out["4"]["utilization_pct"], out["4"]["power_w"]) == (71, 98, 312.45)
    assert backend_for("nvidia", cfg, FakeExecutor()).read(["1"])["1"]["available"] is False


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def host_with(tmp_path, *paths):
    """A stand-in for the machine's / with just these files: "/dev/kfd", "/etc/cdi/nvidia.yaml", ... (the real /dev is never looked at)."""
    import shutil
    root = tmp_path / "host"
    shutil.rmtree(root, ignore_errors=True)                       # each call is a new machine
    root.mkdir()
    for p in paths:
        f = root / p.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
    return root


def doctor(tmp_path, gpus, executor, host=(), **cfg):
    path = write_config(tmp_path, gpus=gpus, **cfg)
    checks = run_doctor(str(path), executor, check_port=False, sys_root=tmp_path / "sys", proc_root=tmp_path / "proc", host_root=host_with(tmp_path, *host))
    return {c.name: c for c in checks}


def docker_info(runtimes):
    return {("docker", "info", "--format", "{{json .Runtimes}}"): ok(("docker",), json.dumps(runtimes))}


def test_doctor_nvidia_healthy(tmp_path):
    ex = FakeExecutor({tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, fixture("nvidia_smi_two_gpus.csv")), **docker_info({"runc": {}, "nvidia": {}})})
    c = doctor(tmp_path, {"0": {"backend": "nvidia", "index": 0}}, ex)
    assert c["gpu nvidia-smi"].status == "ok" and c["gpu nvidia toolkit"].status == "ok"
    assert "gpu nvidia index" not in c


def test_doctor_nvidia_without_driver_or_toolkit_only_warns(tmp_path):
    ex = FakeExecutor({tuple(NVIDIA_QUERY): CommandResult(tuple(NVIDIA_QUERY), 9, "", fixture("nvidia_smi_no_driver.txt")), **docker_info({"runc": {}})})
    c = doctor(tmp_path, {"0": {"backend": "nvidia", "index": 0}}, ex)
    assert c["gpu nvidia-smi"].status == "warn" and "driver" in c["gpu nvidia-smi"].detail
    assert c["gpu nvidia toolkit"].status == "warn" and "nvidia-container-toolkit" in c["gpu nvidia toolkit"].detail
    assert not any(x.status == "fail" for x in c.values() if x.name.startswith("gpu"))


def test_doctor_nvidia_index_missing(tmp_path):
    ex = FakeExecutor({tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, "0, 100, 1, 1, 1, 1.0\n"), **docker_info({"nvidia": {}})})
    assert doctor(tmp_path, {"0": {"backend": "nvidia", "index": 3}}, ex)["gpu nvidia index"].status == "warn"


def test_doctor_nvidia_cdi_looks_for_the_specification_not_the_runtime(tmp_path):
    ex = FakeExecutor({tuple(NVIDIA_QUERY): ok(NVIDIA_QUERY, fixture("nvidia_smi_two_gpus.csv"))})
    c = doctor(tmp_path, {"0": {"backend": "nvidia", "index": 0}}, ex, nvidia_mode="cdi")
    assert "gpu nvidia toolkit" not in c and c["gpu nvidia cdi"].status == "warn" and "nvidia-ctk cdi generate" in c["gpu nvidia cdi"].detail
    for where in ("/etc/cdi/nvidia.yaml", "/var/run/cdi/nvidia.yaml"):
        found = doctor(tmp_path, {"0": {"backend": "nvidia", "index": 0}}, ex, host=[where], nvidia_mode="cdi")["gpu nvidia cdi"]
        assert found.status == "ok" and where in found.detail


def test_doctor_rocm_warns_for_missing_tool_and_devices(tmp_path):
    """The devices are looked for in a stand-in folder, never in the real /dev: this passes on a machine that does have /dev/kfd."""
    c = doctor(tmp_path, GPUS, FakeExecutor())
    assert c["gpu rocm-smi"].status == "warn" and c["gpu rocm devices"].status == "warn" and "/dev/kfd" in c["gpu rocm devices"].detail
    ok_ = doctor(tmp_path, GPUS, FakeExecutor({tuple(ROCM_QUERY): ok(("rocm-smi",), VRAM)}))
    assert ok_["gpu rocm-smi"].status == "ok"
    everything = ["/dev/kfd", "/dev/dri/card1", "/dev/dri/renderD128", "/dev/dri/card2", "/dev/dri/renderD129"]
    assert doctor(tmp_path, GPUS, FakeExecutor(), host=everything)["gpu rocm devices"].status == "ok"
    partial = doctor(tmp_path, GPUS, FakeExecutor(), host=["/dev/kfd", "/dev/dri/card1"])["gpu rocm devices"]
    assert partial.status == "warn" and "/dev/kfd" not in partial.detail and "/dev/dri/renderD129" in partial.detail


def test_the_device_checks_are_rooted_in_the_folder_they_are_given(tmp_path):
    from ainode.config import load_config
    from ainode.gpubackends import backend_for
    cfg = load_config(write_config(tmp_path))
    b = backend_for("rocm", cfg, FakeExecutor(), sys_root=tmp_path / "sys", host_root=tmp_path / "nowhere")
    assert b._exists("/dev/null") is False                          # /dev/null exists on every Linux machine, not in this stand-in
    assert backend_for("rocm", cfg, FakeExecutor(), host_root="/")._exists("/dev/null") is True


def test_doctor_device_files_that_exist_are_ok(tmp_path):
    gpus = {"0": {"backend": "vulkan", "devices": ["/dev/dri/renderD128"]}}
    c = doctor(tmp_path, gpus, FakeExecutor())["gpu vulkan devices"]
    assert c.status == "warn" and "/dev/dri/renderD128" in c.detail
    assert doctor(tmp_path, gpus, FakeExecutor(), host=["/dev/dri/renderD128"])["gpu vulkan devices"].status == "ok"


def test_doctor_vulkan_and_intel_readings(tmp_path):
    sysfs(tmp_path / "sys", "renderD130", mem_info_vram_total="1048576", mem_info_vram_used="0")
    gpus = {"0": {"backend": "vulkan", "devices": ["/dev/dri/renderD130"]}, "1": {"backend": "intel", "devices": ["/dev/dri/renderD131"]}}
    c = doctor(tmp_path, gpus, FakeExecutor())
    assert c["gpu vulkan readings"].status == "ok"
    assert c["gpu intel readings"].status == "warn" and "loading models is not affected" in c["gpu intel readings"].detail


def test_doctor_never_fails_because_of_gpu_tools(tmp_path):
    c = doctor(tmp_path, MIXED, FakeExecutor())
    gpu_checks = [x for x in c.values() if x.name.startswith("gpu")]
    assert gpu_checks and all(x.status in ("ok", "warn") for x in gpu_checks)


def test_doctor_warns_about_a_preset_without_an_image_for_a_backend(tmp_path):
    import yaml
    add_preset(tmp_path, "rocm-only", 8092, gpus=("0", "1"))
    path = tmp_path / "presets" / "rocm-only.yaml"
    data = yaml.safe_load(path.read_text())
    del data["image"]
    data["images"] = {"rocm": "r:1"}
    path.write_text(yaml.safe_dump(data))
    c = doctor(tmp_path, {"0": GPUS["0"], "1": {"backend": "nvidia", "index": 0}}, FakeExecutor())
    assert c["preset images"].status == "warn" and "rocm-only:1" in c["preset images"].detail and "rocm-only:0" not in c["preset images"].detail


# ── the 'render' group ────────────────────────────────────────────────────────────────────────────
def groups(argv):
    return [argv[i + 1] for i, x in enumerate(argv) if x == "--group-add"]


def test_vulkan_and_intel_get_video_and_render(make_service, tmp_path):
    add_preset(tmp_path, "multi", 8090, gpus=("0", "1", "2", "3", "4", "both"))
    svc = make_service(gpus=MIXED)
    assert groups(svc.launcher.plan("multi", "2").argv) == ["video", "render"]
    assert groups(svc.launcher.plan("multi", "3").argv) == ["video", "render"]
    assert groups(svc.launcher.plan("multi", "1").argv) == []                       # nvidia gets no group


def test_rocm_keeps_exactly_the_old_line(make_service):
    a = list(make_service().launcher.plan("example-model", "0").argv)
    assert groups(a) == ["video"]
    assert a[a.index("--group-add"):a.index("--group-add") + 3] == ["--group-add", "video", "--detach=true"]


def test_rocm_render_group_is_an_option_that_is_off_by_default(make_service, tmp_path):
    assert make_service().config.rocm_render_group is False
    on = list(make_service(rocm_render_group=True).launcher.plan("example-model", "0").argv)
    assert groups(on) == ["video", "render"]
    assert on[on.index("--group-add"):on.index("--group-add") + 5] == ["--group-add", "video", "--group-add", "render", "--detach=true"]


@pytest.mark.parametrize("value", ["yes", 1, "true", "no", []])
def test_rocm_render_group_must_be_a_boolean(tmp_path, value):
    from ainode.config import ConfigError, load_config
    with pytest.raises(ConfigError, match="rocm_render_group"):
        load_config(write_config(tmp_path, rocm_render_group=value))


def test_a_card_whose_driver_exposes_nothing_is_unavailable_with_the_reason(make_service, tmp_path):
    sysfs(tmp_path / "sys", "renderD131")                                   # the device exists, the driver gives no values
    by = {g["card"]: g for g in service(make_service, tmp_path, {}).dispatch("node_gpu", {}, "t")["gpus"]}
    assert by["3"]["available"] is False and "exposes no memory, temperature, load or power" in by["3"]["reason"]


def test_a_blank_line_ends_the_chip_of_a_block():
    s = parse_sensors("amdgpu-pci-4300\nAdapter: PCI adapter\nedge: +45.0°C\n\nfan9: 0 RPM\n")
    assert s["lines"] == ["amdgpu-pci-4300: edge: +45.0°C", "fan9: 0 RPM"] and s["alarms"] == ["fan9 is at 0 RPM"]


# ── ROCm: a real rocm-smi output from the 2-card AMD node (noise included) ─────────────────────────
def rocm_text():
    return fixture("rocm_smi_two_cards.txt")


def test_the_real_rocm_output_is_parsed_without_inventing_anything_for_gpu0():
    from ainode.hardware import parse_rocm_smi
    t = parse_rocm_smi(rocm_text())
    assert sorted(t) == ["0", "1"]
    assert t["0"] == {"total_mb": 16368, "used_mb": 16, "utilization_pct": 0, "power_w": None, "temperatures_c": None, "temperature_c": None}
    assert t["1"] == {"total_mb": 16368, "used_mb": 21, "utilization_pct": 0, "power_w": 6.0,
                      "temperatures_c": {"edge": 33.0, "junction": 36.0, "memory": 32.0}, "temperature_c": 36.0}      # hottest sensor


def test_noise_lines_alone_give_nothing_and_na_values_are_none():
    from ainode.hardware import parse_rocm_smi
    noise = 'Expected integer value from monitor, but got ""\n, Unexpected data received\nGPU[0]\t\t: get_power_avg, Unexpected data received\n'
    assert parse_rocm_smi(noise) == {} and parse_rocm_smi("") == {}
    t = parse_rocm_smi("GPU[2]\t\t: Temperature (Sensor edge) (C): N/A\nGPU[2]\t\t: GPU use (%): N/A\nGPU[2]\t\t: Average Graphics Package Power (W): N/A\n")
    assert t["2"]["temperature_c"] is None and t["2"]["temperatures_c"] is None and t["2"]["utilization_pct"] is None and t["2"]["power_w"] is None


def test_a_partly_readable_gpu_keeps_the_sensors_it_has():
    from ainode.hardware import parse_rocm_smi
    t = parse_rocm_smi("GPU[0]\t\t: Temperature (Sensor edge) (C): 50.5\nGPU[0]\t\t: Temperature (Sensor junction) (C): N/A\n")
    assert t["0"]["temperatures_c"] == {"edge": 50.5} and t["0"]["temperature_c"] == 50.5


def test_the_older_vram_parser_still_works_on_the_real_output():
    from ainode.hardware import parse_vram
    assert parse_vram(rocm_text()) == {"0": {"total_mb": 16368, "used_mb": 16}, "1": {"total_mb": 16368, "used_mb": 21}}


def test_node_gpu_on_the_real_amd_node(make_service, tmp_path):
    ex = FakeExecutor(handler=docker_ok({tuple(ROCM_QUERY): ok(ROCM_QUERY, rocm_text())}))
    out = make_service(ex).dispatch("node_gpu", {}, "t")
    g0, g1 = out["gpus"]
    assert g0["backend"] == "rocm" and g0["available"] is True and g0["total_mb"] == 16368 and g0["utilization_pct"] == 0
    assert g0["temperature_c"] is None and g0["temperatures_c"] is None and g0["power_w"] is None             # unreadable sensors stay null
    assert g1["temperature_c"] == 36.0 and g1["temperatures_c"] == {"edge": 33.0, "junction": 36.0, "memory": 32.0} and g1["power_w"] == 6.0
    assert out["output"].startswith('Expected integer value') or "ROCm System Management Interface" in out["output"]
    assert [c for c in ex.calls if c[0] == "rocm-smi"] == [tuple(ROCM_QUERY)]                                   # one call feeds everything


def test_node_status_uses_the_same_single_call_and_keeps_vram(make_service):
    ex = FakeExecutor(handler=docker_ok({tuple(ROCM_QUERY): ok(ROCM_QUERY, rocm_text())}))
    out = make_service(ex).dispatch("node_status", {}, "t")
    assert out["vram"] == {"0": {"total_mb": 16368, "used_mb": 16}, "1": {"total_mb": 16368, "used_mb": 21}}
    assert [c for c in ex.calls if c[0] == "rocm-smi"] == [tuple(ROCM_QUERY)]


def test_part_of_the_report_may_come_on_stderr(make_service):
    lines = rocm_text().splitlines(keepends=True)
    temps = [ln for ln in lines if "Temperature (Sensor" in ln]
    stdout = "".join(ln for ln in lines if ln not in temps)
    ex = FakeExecutor(handler=docker_ok({tuple(ROCM_QUERY): CommandResult(tuple(ROCM_QUERY), 0, stdout, "".join(temps))}))
    g1 = make_service(ex).dispatch("node_gpu", {}, "t")["gpus"][1]
    assert g1["temperature_c"] == 36.0 and g1["total_mb"] == 16368


def test_a_rocm_card_that_rocm_smi_does_not_list_is_unavailable(make_service):
    ex = FakeExecutor(handler=docker_ok({tuple(ROCM_QUERY): ok(ROCM_QUERY, "GPU[0]\t\t: GPU use (%): 3\n")}))
    g = make_service(ex).dispatch("node_gpu", {}, "t")["gpus"]
    assert g[0]["available"] is True and g[1]["available"] is False and "does not list GPU 1" in g[1]["reason"]


def test_the_power_rocm_smi_does_not_know_is_read_from_the_driver(make_service, tmp_path):
    # kernel 7: power1_input only, no power1_average; rocm-smi answers "get_power_avg, Not supported" (seen on a real MI50)
    device = tmp_path / "sys/bus/pci/devices/0000:03:00.0"
    (device / "hwmon/hwmon4").mkdir(parents=True)
    (device / "hwmon/hwmon4/power1_input").write_text("17000000\n")
    (tmp_path / "sys/class/drm/renderD128").mkdir(parents=True)
    (tmp_path / "sys/class/drm/renderD128/device").symlink_to(device)
    text = "GPU[0]\t\t: PCI Bus: 0000:03:00.0\nGPU[0]\t\t: get_power_avg, Not supported on the given system\nGPU[0]\t\t: GPU use (%): 0\nGPU[0]\t\t: Average Graphics Package Power (W): N/A\n"
    svc = service(make_service, tmp_path, {tuple(ROCM_QUERY): ok(ROCM_QUERY, text)}, gpus={"0": {"backend": "rocm", "devices": ["/dev/dri/renderD128"]}})
    assert [(g["available"], g["power_w"]) for g in svc.dispatch("node_gpu", {}, "t")["gpus"]] == [(True, 17.0)]

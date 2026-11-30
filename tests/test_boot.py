"""node_boot: failed units, boot time, slow units, container restart policy, GPU BAR and IOMMU, all read only. Outputs are the ones NODE_A printed."""
import pytest

from ainode import boot
from ainode.executor import CommandResult

from conftest import FakeExecutor, prepare_presets
from test_detection import add_gpu

ANALYZE = ("Startup finished in 15.616s (firmware) + 2.308s (loader) + 729ms (kernel) + 5.597s (initrd) + 6.819s (userspace) = 31.070s \n"
           "graphical.target reached after 6.819s in userspace.\n")
BLAME = ("5.865s sys-devices-virtual-misc-rfkill.device\n5.690s dev-ttyS0.device\n2min 3.5s systemd-networkd-wait-online.service\n"
         "1.157s ainode.service\n816ms docker.service\n")
LSPCI = ("0b:00.0 VGA compatible controller: AMD Navi 21\n\tRegion 0: Memory at 47800000000 (64-bit, prefetchable) [size=16G]\n"
         "\tRegion 2: Memory at 47c00000000 (64-bit, prefetchable) [size=256M]\n\tRegion 4: I/O ports at 3000 [size=256]\n"
         "\tRegion 5: Memory at ba700000 (32-bit, non-prefetchable) [size=1M]\n")


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


# ── parsers ───────────────────────────────────────────────────────────────────────────────────────
def test_the_boot_line_is_split_into_its_stages():
    assert boot.parse_analyze(ANALYZE) == {"total_s": 31.07, "firmware_s": 15.616, "loader_s": 2.308, "kernel_s": 0.729, "initrd_s": 5.597, "userspace_s": 6.819}


def test_minutes_and_milliseconds_are_read():
    assert boot._seconds("1min 2.345s") == 62.345 and boot._seconds("729ms") == 0.729 and boot._seconds("2min 3.5s") == 123.5


def test_an_unfinished_boot_or_no_line_gives_none():
    assert boot.parse_analyze("Bootup is not yet finished (org.freedesktop.systemd1.Manager.FinishTimestampMonotonic=0).\n") is None and boot.parse_analyze("") is None


def test_blame_keeps_services_and_mounts_slowest_first_and_leaves_devices_out():
    rows = boot.parse_blame(BLAME)
    assert [r["unit"] for r in rows] == ["systemd-networkd-wait-online.service", "ainode.service", "docker.service"] and rows[0]["seconds"] == 123.5


def test_failed_units_are_listed():
    text = "● foo.service loaded failed failed Foo daemon\nbar.mount loaded failed failed /mnt/bar\n"
    assert [u["unit"] for u in boot.parse_failed(text)] == ["foo.service", "bar.mount"] and boot.parse_failed("") == []


def test_restart_policy_empty_means_no():
    rows = boot.parse_restart("/ainode-a||exited\n/ainode-b|unless-stopped|running\n\n")
    assert rows == [{"name": "ainode-a", "restart_policy": "no", "state": "exited"}, {"name": "ainode-b", "restart_policy": "unless-stopped", "state": "running"}]


def test_a_16g_window_is_a_large_bar_and_256m_is_not():
    assert boot.parse_bars(LSPCI) == {"largest_prefetchable_gb": 16.0, "large_bar": True, "above_4g": True}
    small = "\tRegion 0: Memory at e0000000 (64-bit, prefetchable) [size=256M]\n"
    assert boot.parse_bars(small) == {"largest_prefetchable_gb": 0.25, "large_bar": False, "above_4g": False}
    assert boot.parse_bars("nothing") == {"largest_prefetchable_gb": None, "large_bar": None, "above_4g": None}
    above_small = "\tRegion 0: Memory at 47800000000 (64-bit, prefetchable) [size=256M]\n"
    assert boot.parse_bars(above_small) == {"largest_prefetchable_gb": 0.25, "large_bar": False, "above_4g": True}


def test_iommu_groups_and_kernel_flags(tmp_path):
    (tmp_path / "sys" / "kernel" / "iommu_groups" / "0").mkdir(parents=True)
    (tmp_path / "sys" / "kernel" / "iommu_groups" / "1").mkdir()
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "cmdline").write_text("BOOT_IMAGE=/vmlinuz root=/dev/x ro amd_iommu=on iommu=pt quiet pci=realloc\n")
    assert boot.iommu_state(tmp_path / "proc", tmp_path / "sys") == {"groups": 2, "enabled": True, "kernel_flags": ["amd_iommu=on", "iommu=pt", "pci=realloc"]}
    assert boot.iommu_state(tmp_path / "none", tmp_path / "none") == {"groups": None, "enabled": None, "kernel_flags": []}


def test_warnings_name_what_is_wrong_and_say_nothing_when_all_is_well():
    report = {"failed_units": [{"unit": "foo.service"}], "slowest_units": [{"unit": "systemd-networkd-wait-online.service", "seconds": 120.0}, {"unit": "docker.service", "seconds": 0.8}],
              "containers": [{"name": "ainode-a", "restart_policy": "always", "state": "running"}, {"name": "ainode-b", "restart_policy": "no", "state": "exited"}]}
    w = boot.warnings(report)
    assert len(w) == 3 and "foo.service" in w[0] and "wait-online" in w[1] and "not plugged" not in w[1] and "ainode-a" in w[2] and "ainode-b" not in w[2]
    assert boot.warnings({"failed_units": [], "slowest_units": [{"unit": "docker.service", "seconds": 0.8}], "containers": []}) == []


# ── the action ────────────────────────────────────────────────────────────────────────────────────
def node(make_service, hermetic_machine, **answers):
    def handler(argv):
        a = tuple(argv)
        if a[:2] == ("systemctl", "--failed"):
            return CommandResult(a, 0, answers.get("failed", ""), "")
        if a == ("systemd-analyze", "--no-pager"):
            return CommandResult(a, 0, ANALYZE, "") if "analyze" not in answers else answers["analyze"]
        if a[:2] == ("systemd-analyze", "blame"):
            return CommandResult(a, 0, BLAME, "")
        if a[0] == "lspci":
            return CommandResult(a, 0, LSPCI, "")
        if a[:2] == ("docker", "ps"):
            return CommandResult(a, 0, "ainode-example-model\n", "")
        if a[:2] == ("docker", "inspect"):
            if "RestartPolicy" in " ".join(a):
                return CommandResult(a, 0, "/ainode-example-model|always|running\n", "")
            return CommandResult(a, 0, "/ainode-example-model|running|\n", "")
        return None
    return make_service(executor=FakeExecutor(handler=handler))


def test_node_boot_reports_every_part_on_a_machine_like_node_a(make_service, hermetic_machine):
    add_gpu(hermetic_machine, 128, "1002", "73bf", "0000:0b:00.0", card=0, kfd=True)
    out = node(make_service, hermetic_machine, failed="bad.service loaded failed failed Bad\n").dispatch("node_boot", {}, "t")
    assert out["failed_units"][0]["unit"] == "bad.service" and out["boot"]["total_s"] == 31.07
    assert out["slowest_units"][0]["unit"] == "systemd-networkd-wait-online.service"
    assert out["containers"] == [{"name": "ainode-example-model", "restart_policy": "always", "state": "running"}]
    assert out["gpu_bars"]["/dev/dri/renderD128"] == {"card": "0", "pci_address": "0000:0b:00.0", "largest_prefetchable_gb": 16.0, "large_bar": True, "above_4g": True}
    assert out["iommu"]["enabled"] is None and len(out["warnings"]) == 3


def test_a_missing_tool_leaves_its_part_null_and_is_not_an_error(make_service, hermetic_machine):
    svc = make_service(executor=FakeExecutor())                              # every command answers "not faked": exit 127
    out = svc.dispatch("node_boot", {}, "t")
    assert out["failed_units"] is None and out["boot"] is None and out["slowest_units"] is None and out["gpu_bars"] == {} and out["warnings"] == []


def test_node_boot_only_reads(make_service, hermetic_machine):
    svc = node(make_service, hermetic_machine)
    svc.dispatch("node_boot", {}, "t")
    ran = [c[0] for c in svc.executor.calls]
    assert set(ran) <= {"systemctl", "systemd-analyze", "lspci", "docker"}
    assert not any(c[:2] in (("docker", "run"), ("docker", "stop"), ("docker", "rm")) for c in svc.executor.calls)
    assert not any(c[0] == "systemctl" and c[1] not in ("--failed",) for c in svc.executor.calls)

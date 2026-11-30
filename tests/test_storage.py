"""node_storage: disks, LVM, swap, unmounted filesystems, Docker's disk, SMART. The lsblk text is what NODE_A printed."""
import pytest

from ainode import storage
from ainode.executor import CommandResult

from conftest import FakeExecutor, prepare_presets

LSBLK = '''NAME="sda" TYPE="disk" SIZE="500107862016" MODEL="CT500MX500SSD1" SERIAL="1821E13F62E2" ROTA="0" TRAN="sata" FSTYPE="" MOUNTPOINT="" PKNAME=""
NAME="sda1" TYPE="part" SIZE="500106788864" MODEL="" SERIAL="" ROTA="0" TRAN="" FSTYPE="ext4" MOUNTPOINT="/mnt/docker" PKNAME="sda"
NAME="sdb" TYPE="disk" SIZE="320072933376" MODEL="ST320LT007-9ZV14" SERIAL="WZ" ROTA="1" TRAN="sata" FSTYPE="" MOUNTPOINT="" PKNAME=""
NAME="sdb1" TYPE="part" SIZE="320071532544" MODEL="" SERIAL="" ROTA="1" TRAN="" FSTYPE="ext4" MOUNTPOINT="/mnt/archivio" PKNAME="sdb"
NAME="nvme0n1" TYPE="disk" SIZE="512110190592" MODEL="SMI 2263XT" SERIAL="" ROTA="0" TRAN="nvme" FSTYPE="" MOUNTPOINT="" PKNAME=""
NAME="nvme0n1p1" TYPE="part" SIZE="1127219200" MODEL="" SERIAL="" ROTA="0" TRAN="nvme" FSTYPE="vfat" MOUNTPOINT="/boot/efi" PKNAME="nvme0n1"
NAME="nvme0n1p2" TYPE="part" SIZE="2147483648" MODEL="" SERIAL="" ROTA="0" TRAN="nvme" FSTYPE="ext4" MOUNTPOINT="/boot" PKNAME="nvme0n1"
NAME="nvme0n1p3" TYPE="part" SIZE="508833038336" MODEL="" SERIAL="" ROTA="0" TRAN="nvme" FSTYPE="LVM2_member" MOUNTPOINT="" PKNAME="nvme0n1"
NAME="ubuntu--vg-ubuntu--lv" TYPE="lvm" SIZE="107374182400" MODEL="" SERIAL="" ROTA="0" TRAN="" FSTYPE="ext4" MOUNTPOINT="/" PKNAME="nvme0n1p3"
NAME="ubuntu--vg-models" TYPE="lvm" SIZE="375809638400" MODEL="" SERIAL="" ROTA="0" TRAN="" FSTYPE="ext4" MOUNTPOINT="/mnt/models" PKNAME="nvme0n1p3"
'''
SWAPS = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n/swap.img                               file\t\t8388604\t\t0\t\t-1\n"


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def test_lvm_names_split_on_the_single_hyphen_only():
    assert storage.lvm_names("ubuntu--vg-ubuntu--lv") == ("ubuntu-vg", "ubuntu-lv") and storage.lvm_names("vg-models") == ("vg", "models")
    assert storage.lvm_names("nohyphen") is None and storage.lvm_names("a-b-c") is None


def test_the_three_disks_of_node_a_are_told_apart():
    built = storage.build(storage.parse_lsblk(LSBLK))
    kinds = {d["name"]: (d["kind"], d["bus"], d["model"]) for d in built["disks"]}
    assert kinds == {"sda": ("ssd", "sata", "CT500MX500SSD1"), "sdb": ("hdd", "sata", "ST320LT007-9ZV14"), "nvme0n1": ("nvme", "nvme", "SMI 2263XT")}
    assert [p["name"] for p in built["disks"][2]["partitions"]] == ["nvme0n1p1", "nvme0n1p2", "nvme0n1p3"]
    assert built["unmounted_filesystems"] == []


def test_the_volume_group_comes_from_lsblk_without_root():
    vg = storage.build(storage.parse_lsblk(LSBLK))["volume_groups"]
    assert len(vg) == 1 and vg[0]["name"] == "ubuntu-vg" and vg[0]["disks"] == ["nvme0n1"]
    assert {v["name"]: v["mountpoint"] for v in vg[0]["volumes"]} == {"ubuntu-lv": "/", "models": "/mnt/models"}


def test_a_filesystem_that_is_not_mounted_is_reported_but_lvm_members_and_swap_are_not():
    text = LSBLK + 'NAME="sdc" TYPE="disk" SIZE="1000" MODEL="X" SERIAL="" ROTA="1" TRAN="usb" FSTYPE="" MOUNTPOINT="" PKNAME=""\n' \
                   'NAME="sdc1" TYPE="part" SIZE="900" MODEL="" SERIAL="" ROTA="1" TRAN="" FSTYPE="ntfs" MOUNTPOINT="" PKNAME="sdc"\n' \
                   'NAME="sdc2" TYPE="part" SIZE="90" MODEL="" SERIAL="" ROTA="1" TRAN="" FSTYPE="swap" MOUNTPOINT="" PKNAME="sdc"\n'
    assert storage.build(storage.parse_lsblk(text))["unmounted_filesystems"] == [{"name": "sdc1", "fstype": "ntfs", "bytes": 900}]


def test_the_disk_under_a_path_is_found_by_the_longest_mount():
    mounts = {m["MOUNTPOINT"]: m["NAME"] for m in storage.parse_lsblk(LSBLK) if m["MOUNTPOINT"]}
    built = storage.build(storage.parse_lsblk(LSBLK))
    assert storage.disk_under("/mnt/docker", built["_disk_of_mount"]) == "sda" and storage.disk_under("/mnt/docker/overlay2", built["_disk_of_mount"]) == "sda"
    assert storage.disk_under("/var/lib/docker", built["_disk_of_mount"]) == "nvme0n1" and mounts


def test_swap_sizes_are_converted_from_kib():
    s = storage.parse_swaps(SWAPS)
    assert s == [{"path": "/swap.img", "type": "file", "bytes": 8388604 * 1024, "used_bytes": 0, "used_pct": 0.0, "priority": "-1"}]
    assert storage.parse_swaps("Filename Type Size Used Priority\n") == []


def test_smart_verdicts():
    assert storage.parse_smart("SMART overall-health self-assessment test result: PASSED\n") == "passed"
    assert storage.parse_smart("SMART overall-health self-assessment test result: FAILED!\n") == "failed"
    assert storage.parse_smart("SMART Health Status: OK\n") == "passed" and storage.parse_smart("Permission denied") is None


def test_warnings_name_each_problem_and_are_empty_for_a_healthy_machine():
    w = storage.warnings({"disks": [{"name": "sdb", "model": "M", "smart": "failed"}], "unmounted_filesystems": [{"name": "sdc1", "fstype": "ntfs"}],
                          "swap": [{"path": "/swap.img", "used_pct": 80.0}], "docker": {"root": "/mnt/d", "disk": "sdb", "disk_kind": "hdd"}})
    assert len(w) == 4 and "failing" in w[0] and "sdc1" in w[1] and "80%" in w[2] and "spinning" in w[3]
    assert storage.warnings({"disks": [{"name": "a", "smart": "passed"}], "unmounted_filesystems": [], "swap": [{"used_pct": 0.0}], "docker": {"disk_kind": "ssd"}}) == []


# ── the action ────────────────────────────────────────────────────────────────────────────────────
def build_service(make_service, hermetic_machine, smart=None, swaps=SWAPS):
    (hermetic_machine / "proc").mkdir(parents=True, exist_ok=True)
    if swaps is not None:
        (hermetic_machine / "proc" / "swaps").write_text(swaps)

    def handler(argv):
        a = tuple(argv)
        if a[0] == "lsblk":
            return CommandResult(a, 0, LSBLK, "")
        if a[:2] == ("docker", "info"):
            return CommandResult(a, 0, "/mnt/docker\n", "")
        if a[0] in ("smartctl", "sudo") and smart is not None:
            return smart(a)
        return None
    return make_service(executor=FakeExecutor(handler=handler))


def test_node_storage_on_a_machine_like_node_a_without_smartctl(make_service, hermetic_machine):
    out = build_service(make_service, hermetic_machine).dispatch("node_storage", {}, "t")
    assert [d["name"] for d in out["disks"]] == ["sda", "sdb", "nvme0n1"] and all(d["smart"] is None for d in out["disks"])
    assert "not installed" in out["smart_note"] and out["swap"][0]["path"] == "/swap.img"
    assert out["docker"] == {"root": "/mnt/docker", "disk": "sda", "disk_kind": "ssd"} and out["warnings"] == []


def test_smart_verdicts_reach_the_disks_and_a_failing_one_warns(make_service, hermetic_machine):
    def smart(a):
        return CommandResult(a, 0 if a[-1] != "/dev/sdb" else 4, "SMART overall-health self-assessment test result: " + ("FAILED!" if a[-1] == "/dev/sdb" else "PASSED") + "\n", "")
    out = build_service(make_service, hermetic_machine, smart=smart).dispatch("node_storage", {}, "t")
    assert {d["name"]: d["smart"] for d in out["disks"]} == {"sda": "passed", "sdb": "failed", "nvme0n1": "passed"} and "smart_note" not in out
    assert any("sdb" in w and "failing" in w for w in out["warnings"])


def test_smartctl_that_refuses_for_lack_of_root_is_explained(make_service, hermetic_machine):
    out = build_service(make_service, hermetic_machine, smart=lambda a: CommandResult(a, 4, "", "Permission denied")).dispatch("node_storage", {}, "t")
    assert all(d["smart"] is None for d in out["disks"]) and "--with-smart-rule" in out["smart_note"]


def test_with_the_sudoers_line_the_verdict_comes_from_the_sudo_call(make_service, hermetic_machine):
    def smart(a):
        if a[0] == "sudo":
            assert a[1] == "-n" and a[3:5] == ("-H", a[4]) and a[2].endswith("smartctl")
            return CommandResult(a, 0, "SMART overall-health self-assessment test result: PASSED\n", "")
        return CommandResult(a, 4, "", "Permission denied")
    svc = build_service(make_service, hermetic_machine, smart=smart)
    out = svc.dispatch("node_storage", {}, "t")
    assert {d["smart"] for d in out["disks"]} == {"passed"} and "smart_note" not in out
    assert not any(c[0] == "sudo" and c[3] != "-H" for c in svc.executor.calls)


def test_sudo_is_not_tried_when_smartctl_is_not_installed(make_service, hermetic_machine):
    svc = build_service(make_service, hermetic_machine)              # smartctl answers 127
    svc.dispatch("node_storage", {}, "t")
    assert not any(c[0] == "sudo" for c in svc.executor.calls)


def test_node_storage_with_no_tools_gives_nulls_not_an_error(make_service, hermetic_machine):
    out = make_service(executor=FakeExecutor()).dispatch("node_storage", {}, "t")
    assert out["disks"] is None and out["swap"] is None and out["docker"] is None and out["warnings"] == []


def test_node_storage_only_reads(make_service, hermetic_machine):
    svc = build_service(make_service, hermetic_machine, smart=lambda a: CommandResult(a, 0, "SMART Health Status: OK\n", ""))
    svc.dispatch("node_storage", {}, "t")
    assert {c[0] for c in svc.executor.calls} <= {"lsblk", "docker", "smartctl", "sudo"}
    assert all(c[:2] == ("smartctl", "-H") for c in svc.executor.calls if c[0] == "smartctl") and all(c[:2] == ("docker", "info") for c in svc.executor.calls if c[0] == "docker")

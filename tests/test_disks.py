from ainode import diskmon
from ainode.executor import CommandResult
from ainode.service import NodeService

from conftest import FakeExecutor, ok

GIB = 2**30
DF = """Filesystem      1-blocks        Used   Available Capacity Mounted on
/dev/nvme0n1p2 1000000000000 850000000000 150000000000      85% /
/dev/nvme0n1p2 1000000000000 850000000000 150000000000      85% /var/lib/docker/btrfs
/dev/sda1      2000000000000 1900000000000 100000000000     95% /data models
/dev/sdb1      500000000000  100000000000 400000000000      20% /mnt/scratch
"""


def test_levels_use_the_two_thresholds():
    assert [diskmon.level_of(p, 80, 90) for p in (0, 79.9, 80, 89.9, 90, 100)] == ["ok", "ok", "warn", "warn", "crit", "crit"]


def test_df_is_one_entry_per_device_and_keeps_spaces_in_mount_names():
    vols = diskmon.parse_df(DF, 80, 90)
    assert [(v["mount"], v["level"]) for v in vols] == [("/", "warn"), ("/data models", "crit"), ("/mnt/scratch", "ok")]
    assert vols[0]["used_pct"] == 85.0 and vols[0]["free_bytes"] == 150_000_000_000


def test_df_noise_is_ignored():
    assert diskmon.parse_df("", 80, 90) == [] and diskmon.parse_df("Filesystem 1-blocks\nnot a row\n", 80, 90) == []


def test_windows_volumes_and_a_zero_size_drive():
    system = {"disks": [{"name": "C:", "label": "OS", "size": 100 * GIB, "free": 5 * GIB}, {"name": "D:", "label": "", "size": 0, "free": 0}]}
    vols = diskmon.windows_volumes(system, 80, 90)
    assert len(vols) == 1 and vols[0]["mount"] == "C:" and vols[0]["level"] == "crit" and vols[0]["label"] == "OS"
    assert diskmon.windows_volumes(None, 80, 90) == [] and len(diskmon.windows_volumes({"disks": system["disks"][0]}, 80, 90)) == 1


def test_docker_sizes():
    assert diskmon.parse_size("30.5GB") == 30_500_000_000 and diskmon.parse_size("412MB") == 412_000_000
    assert diskmon.parse_size("1.2GiB") == int(1.2 * GIB) and diskmon.parse_size("weird") is None and diskmon.parse_size(None) is None


def test_folder_size_counts_files_and_stops_at_the_limit(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"1" * 100)
    (tmp_path / "y.bin").write_bytes(b"1" * 50)
    (tmp_path / "link").symlink_to(tmp_path / "a")
    assert diskmon.folder_size(tmp_path) == (150, True)
    total, complete = diskmon.folder_size(tmp_path, max_entries=1)
    assert complete is False and total <= 150
    assert diskmon.folder_size(tmp_path / "missing") == (0, True)


def test_size_cache_reuses_a_result(tmp_path):
    now = [0.0]
    cache = diskmon.SizeCache(seconds=60, clock=lambda: now[0])
    (tmp_path / "f").write_bytes(b"1" * 10)
    assert cache.size(tmp_path) == (10, True)
    (tmp_path / "g").write_bytes(b"1" * 10)
    assert cache.size(tmp_path) == (10, True)
    now[0] = 61
    assert cache.size(tmp_path) == (20, True)


def make_df_executor(df_text=DF, images=""):
    def handler(argv):
        if argv[:1] == ("df",):
            return ok(argv, df_text)
        if argv[:2] == ("docker", "images"):
            return ok(argv, images)
        return None
    return FakeExecutor(handler=handler)


def test_node_disks_reports_volumes_models_and_images(make_service, tmp_path):
    images = '{"Repository":"llama-cpp-rocm63","Tag":"v2","Size":"30.5GB"}\n{"Repository":"small","Tag":"1","Size":"412MB"}\nnot json\n'
    svc = make_service(executor=make_df_executor(images=images))
    result = svc.dispatch("node_disks", {}, "test")
    assert [v["level"] for v in result["volumes"]] == ["warn", "crit", "ok"]
    assert result["thresholds"] == {"warn_pct": 80, "crit_pct": 90}
    assert [i["image"] for i in result["docker_images"]] == ["llama-cpp-rocm63:v2", "small:1"]
    assert result["model_folders"] and result["model_folders"][0]["complete"] is True


def test_node_disks_says_so_when_df_fails(make_service):
    svc = make_service(executor=FakeExecutor())
    result = svc.dispatch("node_disks", {}, "test")
    assert result["volumes"] is None and "did not give" in result["error"]


def test_node_status_warns_about_full_disks(make_service):
    svc = make_service(executor=make_df_executor())
    warnings = svc.dispatch("node_status", {}, "test")["warnings"]
    assert any("/data models" in w and "critical" in w for w in warnings) and any(w.startswith("disk / ") for w in warnings)
    assert not any("/mnt/scratch" in w for w in warnings)


def test_thresholds_come_from_the_config(make_service):
    svc = make_service(executor=make_df_executor(), disk_warn_pct=30, disk_crit_pct=60)
    assert [v["level"] for v in svc.dispatch("node_disks", {}, "test")["volumes"]] == ["crit", "crit", "ok"]


def test_threshold_validation(tmp_path):
    import pytest
    from ainode.config import ConfigError, load_config
    from conftest import write_config
    for bad in ({"disk_warn_pct": 90, "disk_crit_pct": 80}, {"disk_warn_pct": 0}, {"disk_crit_pct": 101}, {"disk_warn_pct": "high"}, {"disk_warn_pct": True}):
        with pytest.raises(ConfigError, match="disk_warn_pct"):
            load_config(write_config(tmp_path, **bad))

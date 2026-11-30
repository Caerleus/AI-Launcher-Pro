"""PR F: the cpu backend, instruction-set awareness (from /proc/cpuinfo flags only), accelerators and CPU monitoring."""
import shutil
from pathlib import Path

import pytest
import yaml

from ainode import cpumon, inventory
from ainode.config import ConfigError, hash_token, load_config
from ainode.launcher import BadRequest
from ainode.presets import PresetError, load_presets

from conftest import FakeDocker, FakeExecutor, add_preset, add_profile, ok, prepare_presets, write_config

FIX = Path(__file__).parent / "fixtures" / "cpuinfo"
EXPECTED = {   # fixture -> (level, logical, physical, packages)   (the two real ones hold only the FIRST processor block: 1 logical CPU; their cores come from "cpu cores")
    "i5-8400_coffee_lake": ("avx2", 1, 6, 1),
    "xeon_e5-2670_v2": ("avx", 1, 10, 1),
    "zen2_ryzen_3700x": ("avx2", 16, 8, 1),
    "core_i9_10980xe_cascade_lake_x": ("avx512", 36, 18, 1),
    "zen4_ryzen_7950x": ("avx512", 32, 16, 1),
    "sapphire_rapids_xeon": ("amx", 16, 8, 1),
    "alder_lake_i7_12700k": ("avx2", 24, 12, 1),
}


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def proc_with(tmp_path, name_or_text, sub="proc", logical=None):
    """A /proc with this cpuinfo (a fixture name or the text itself). The real fixtures hold only the first processor block; `logical=N` repeats
    that real block N times (processor 0..N-1) the way /proc/cpuinfo lists every logical CPU."""
    proc = tmp_path / sub
    proc.mkdir(exist_ok=True)
    text = (FIX / f"{name_or_text}.txt").read_text() if (FIX / f"{name_or_text}.txt").exists() else name_or_text
    if logical:
        block = "\n".join(ln for ln in text.splitlines() if not ln.startswith("#")).strip()
        text = "\n\n".join(block.replace("processor\t: 0", f"processor\t: {n}", 1) for n in range(logical)) + "\n"
    (proc / "cpuinfo").write_text(text)
    return proc


def cpu_service(make_service, tmp_path, fixture="i5-8400_coffee_lake", ex=None, logical=None, **overrides):
    svc = make_service(ex or FakeDocker(), **overrides)
    proc = proc_with(tmp_path, fixture, logical=logical)
    svc.launcher.proc_root = proc
    svc._inventory_roots["proc"] = proc
    return svc


def add_cpu_preset(tmp_path, pid="tiny", port=8200, images=None, gpus=("cpu",), **extra):
    add_preset(tmp_path, pid, port, gpus=gpus)
    path = tmp_path / "presets" / f"{pid}.yaml"
    data = yaml.safe_load(path.read_text())
    del data["image"]
    data["images"] = images or {"cpu": {"baseline": "llama-cpu-base:1", "avx2": "llama-cpu-avx2:1", "avx512": "llama-cpu-avx512:1"}}
    data.update(extra)
    path.write_text(yaml.safe_dump(data))


# ── the real and the hand-written CPUs ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_cpuinfo_fixture_gives_its_level_and_cores(tmp_path, name):
    level, logical, physical, packages = EXPECTED[name]
    info = inventory.cpu_info(proc_with(tmp_path, name))
    assert (info["level"], info["logical_cores"], info["physical_cores"], info["packages"]) == (level, logical, physical, packages)
    assert info["x86"] is True


def test_the_two_real_machines_of_the_owner(tmp_path):
    coffee = inventory.cpu_info(proc_with(tmp_path, "i5-8400_coffee_lake"))
    assert {k for k, v in coffee["features"].items() if v} == {"fma", "sse4_2", "avx", "f16c", "avx2", "bmi2"}          # no avx512
    assert coffee["level"] == "avx2" and coffee["model"].startswith("Intel(R) Core(TM) i5-8400")
    old = inventory.cpu_info(proc_with(tmp_path, "xeon_e5-2670_v2", "proc2"))
    assert {k for k, v in old["features"].items() if v} == {"sse4_2", "avx", "f16c"}                                   # no avx2, no fma, no bmi2
    assert old["level"] == "avx"


def test_the_feature_booleans_of_the_big_cpus(tmp_path):
    spr = inventory.cpu_info(proc_with(tmp_path, "sapphire_rapids_xeon"))["features"]
    assert all(spr[k] for k in ("amx_tile", "amx_int8", "amx_bf16", "avx512_bf16", "avx512_vnni", "avx_vnni", "avx512f", "avx512bw", "avx512dq", "avx512vl")) and spr["avx10"] is False
    zen4 = inventory.cpu_info(proc_with(tmp_path, "zen4_ryzen_7950x", "p3"))["features"]
    assert zen4["avx512_bf16"] and zen4["avx512_vnni"] and not zen4["amx_tile"] and not zen4["avx_vnni"]
    alder = inventory.cpu_info(proc_with(tmp_path, "alder_lake_i7_12700k", "p4"))["features"]
    assert alder["avx_vnni"] and not alder["avx512f"]
    assert set(alder) >= {"sse4_2", "avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_vnni", "avx512_bf16", "avx_vnni",
                          "amx_tile", "amx_int8", "amx_bf16", "avx10"}


def test_avx10_is_true_when_the_kernel_lists_it(tmp_path):
    text = "processor\t: 0\nmodel name\t: Future\nflags\t\t: avx avx2 fma f16c bmi2 avx512f avx512bw avx512dq avx512vl avx10_1 avx10_2\n"
    f = inventory.cpu_info(proc_with(tmp_path, text))
    assert f["features"]["avx10"] is True and f["level"] == "avx512"


# ── the level calculation ─────────────────────────────────────────────────────────────────────────
def feats(*names):
    return inventory.cpu_features(set(names))


@pytest.mark.parametrize("flags,level", [
    ((), "baseline"), (("sse4_2",), "baseline"), (("avx",), "avx"), (("avx", "f16c", "sse4_2"), "avx"),
    (("avx", "avx2"), "avx"), (("avx", "avx2", "fma"), "avx"), (("avx", "avx2", "fma", "f16c"), "avx"),                 # avx2 needs all four
    (("avx", "avx2", "fma", "f16c", "bmi2"), "avx2"), (("avx2", "fma", "f16c", "bmi2"), "baseline"),                    # (and avx itself)
    (("avx", "avx2", "fma", "f16c", "bmi2", "avx512f"), "avx2"), (("avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq"), "avx2"),
    (("avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl"), "avx512"),
    (("avx512f", "avx512bw", "avx512dq", "avx512vl"), "baseline"),                                                       # avx512 without the levels below is not avx512
    (("avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl", "amx_tile"), "avx512"),
    (("avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl", "amx_tile", "amx_int8"), "avx512"),
    (("avx", "avx2", "fma", "f16c", "bmi2", "avx512f", "avx512bw", "avx512dq", "avx512vl", "amx_tile", "amx_int8", "amx_bf16"), "amx"),
    (("avx", "avx2", "fma", "f16c", "bmi2", "amx_tile", "amx_int8", "amx_bf16"), "avx2"),                              # amx without avx512 stays avx2
])
def test_the_level_needs_everything_the_level_below_needs(flags, level):
    assert inventory.cpu_level(feats(*flags)) == level


def test_levels_are_ordered():
    assert inventory.LEVELS == ("baseline", "avx", "avx2", "avx512", "amx")


def test_a_hybrid_cpu_gets_the_flags_every_core_has():
    text = "processor\t: 0\nmodel name\t: Hybrid\nflags\t\t: avx avx2 fma f16c bmi2 avx512f avx512bw avx512dq avx512vl\n\nprocessor\t: 1\nmodel name\t: Hybrid\nflags\t\t: avx avx2 fma f16c bmi2\n"
    info = inventory.parse_cpuinfo(text)
    assert "avx512f" not in info["flags"] and "avx2" in info["flags"]


def test_a_cpu_that_is_not_x86_has_no_levels_and_is_treated_as_baseline(tmp_path):
    arm = "processor\t: 0\nBogoMIPS\t: 50.00\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics\nCPU implementer\t: 0x41\n"
    info = inventory.cpu_info(proc_with(tmp_path, arm))
    assert info["x86"] is False and info["level"] == "baseline" and not any(info["features"].values()) and info["logical_cores"] == 1


def test_no_cpuinfo_at_all_is_not_an_error(tmp_path):
    info = inventory.cpu_info(tmp_path / "nowhere")
    assert info["model"] is None and info["level"] == "baseline" and info["logical_cores"] is None


def test_the_flags_are_read_from_the_text_never_by_running_code():
    import inspect
    src = inspect.getsource(inventory)
    assert "subprocess" not in src and "ctypes" not in src and "os.system" not in src


def test_node_inventory_and_node_info_report_the_cpu(make_service, tmp_path):
    svc = cpu_service(make_service, tmp_path, "zen4_ryzen_7950x")
    inv = svc.dispatch("node_inventory", {}, "t")["cpu"]
    assert inv["level"] == "avx512" and inv["features"]["avx512_bf16"] is True and inv["physical_cores"] == 16 and inv["avx_flags"]
    assert svc.dispatch("node_info", {}, "t")["cpu_level"] == "avx512"


# ── the cpu backend in the docker run line ────────────────────────────────────────────────────────
def test_a_model_on_the_cpu_gets_no_device_no_group_no_gpu_flags_and_its_threads(make_service, tmp_path):
    add_cpu_preset(tmp_path)
    svc = cpu_service(make_service, tmp_path, logical=6, gpus={})                          # a node with no GPU at all is valid (6 logical CPUs)
    a = list(svc.launcher.plan("tiny", "cpu").argv)
    for forbidden in ("--device", "--group-add", "--gpus", "/dev/kfd"):
        assert forbidden not in a
    assert a[a.index("--label") + 1] == "ainode.gpus=cpu" and a[a.index("-ngl") + 1] == "0"
    assert a[a.index("--threads") + 1] == "5"                                             # 6 physical cores - 1
    assert "llama-cpu-avx2:1" in a and "llama-cpu-avx512:1" not in a
    assert svc.launcher.plan("tiny", "cpu").cards == ("cpu",)


def test_gpu_runs_are_unchanged_and_get_no_threads_flag(make_service, tmp_path):
    svc = cpu_service(make_service, tmp_path)
    a = list(svc.launcher.plan("example-model", "0").argv)
    assert "--threads" not in a and a[a.index("-ngl") + 1] == "99" and "--label" not in a


@pytest.mark.parametrize("fixture,logical,configured,expected", [
    ("i5-8400_coffee_lake", 6, None, 5), ("xeon_e5-2670_v2", 20, None, 9), ("zen4_ryzen_7950x", None, None, 15), ("i5-8400_coffee_lake", 6, 2, 2),
    ("i5-8400_coffee_lake", 6, 6, 6), ("i5-8400_coffee_lake", 6, 64, 6),
    ("i5-8400_coffee_lake", None, None, 1),            # the file as it is: one logical CPU, so one thread at most
])
def test_threads_default_to_physical_cores_minus_one_and_never_exceed_the_cores(make_service, tmp_path, fixture, logical, configured, expected):
    svc = cpu_service(make_service, tmp_path, fixture, logical=logical, **({"cpu_threads": configured} if configured else {}))
    assert svc.launcher.cpu_threads() == expected


def test_a_single_core_machine_still_gets_one_thread(make_service, tmp_path):
    svc = cpu_service(make_service, tmp_path, "processor\t: 0\nmodel name\t: Tiny\nphysical id\t: 0\ncore id\t: 0\ncpu cores\t: 1\nflags\t\t: sse4_2\n")
    assert svc.launcher.cpu_threads() == 1


@pytest.mark.parametrize("value", [0, -1, "4", 4.5, True, 5000, [4]])
def test_cpu_threads_must_be_a_sensible_whole_number(tmp_path, value):
    with pytest.raises(ConfigError, match="cpu_threads"):
        load_config(write_config(tmp_path, cpu_threads=value))


def test_cpu_threads_is_optional(tmp_path):
    assert load_config(write_config(tmp_path)).cpu_threads is None and load_config(write_config(tmp_path, cpu_threads=4)).cpu_threads == 4


def test_a_preset_must_say_it_runs_on_the_cpu(make_service, tmp_path):
    svc = cpu_service(make_service, tmp_path)
    with pytest.raises(BadRequest, match="cannot run on the cpu"):
        svc.launcher.plan("example-model", "cpu")                                         # lists 0, 1, both only
    add_cpu_preset(tmp_path, "anywhere", 8201, gpus=())                                   # lists nothing, has a cpu image
    assert cpu_service(make_service, tmp_path).launcher.plan("anywhere", "cpu").image == "llama-cpu-avx2:1"
    add_preset(tmp_path, "gpu-image-only", 8202, gpus=())                                  # lists nothing, a single image, no cpu image
    with pytest.raises(BadRequest, match="cannot run on the cpu"):
        cpu_service(make_service, tmp_path).launcher.plan("gpu-image-only", "cpu")


def test_the_cpu_is_not_a_card_so_both_and_numbers_are_unaffected(make_service, tmp_path):
    svc = cpu_service(make_service, tmp_path)
    with pytest.raises(BadRequest, match="gpu must be one of"):
        svc.launcher.plan("example-model", "7")
    assert svc.launcher.plan("example-model", "both").cards == ("0", "1")


# ── image per CPU level ───────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("fixture,image", [
    ("i5-8400_coffee_lake", "llama-cpu-avx2:1"), ("zen2_ryzen_3700x", "llama-cpu-avx2:1"), ("zen4_ryzen_7950x", "llama-cpu-avx512:1"),
    ("core_i9_10980xe_cascade_lake_x", "llama-cpu-avx512:1"), ("sapphire_rapids_xeon", "llama-cpu-avx512:1"), ("alder_lake_i7_12700k", "llama-cpu-avx2:1"),
    ("processor\t: 0\nflags\t\t: sse4_2\n", "llama-cpu-base:1"),
])
def test_the_best_image_not_above_the_cpu_level_is_chosen(make_service, tmp_path, fixture, image):
    add_cpu_preset(tmp_path)
    assert cpu_service(make_service, tmp_path, fixture).launcher.plan("tiny", "cpu").image == image


def test_when_nothing_fits_the_load_is_refused_clearly_and_nothing_is_touched(make_service, tmp_path):
    add_cpu_preset(tmp_path, images={"cpu": {"avx2": "llama-cpu-avx2:1", "avx512": "llama-cpu-avx512:1"}})
    ex = FakeDocker()
    svc = cpu_service(make_service, tmp_path, "xeon_e5-2670_v2", ex)
    svc.running = None
    ex.running["ainode-other"] = "/dev/dri/card1 "                                         # a model is running on a GPU: it must stay
    with pytest.raises(BadRequest) as e:
        svc.launcher.plan("tiny", "cpu")
    assert str(e.value) == "this CPU is avx; preset 'tiny' needs avx2 or an image for the avx level"
    with pytest.raises(Exception, match="this CPU is avx"):
        svc.dispatch("preset_load_start", {"preset": "tiny", "gpu": "cpu"}, "t")
    assert ex.calls == [] or not any(c[:2] in (("docker", "rm"), ("docker", "run")) for c in ex.calls)
    assert "ainode-other" in ex.running


def test_a_single_image_for_the_cpu_ignores_the_level(make_service, tmp_path):
    add_cpu_preset(tmp_path, images={"cpu": "llama-cpu-any:1"})
    assert cpu_service(make_service, tmp_path, "xeon_e5-2670_v2").launcher.plan("tiny", "cpu").image == "llama-cpu-any:1"


def test_requires_cpu_is_checked_for_every_backend(make_service, tmp_path):
    add_preset(tmp_path, "needs-avx2", 8203, gpus=("0",), requires_cpu="avx2")
    ex = FakeDocker()
    with pytest.raises(BadRequest, match="this CPU is avx; preset 'needs-avx2' needs avx2 or an image for the avx level"):
        cpu_service(make_service, tmp_path, "xeon_e5-2670_v2", ex).launcher.plan("needs-avx2", "0")
    assert cpu_service(make_service, tmp_path, "i5-8400_coffee_lake").launcher.plan("needs-avx2", "0").gpu == "0"
    assert cpu_service(make_service, tmp_path, "sapphire_rapids_xeon").launcher.plan("needs-avx2", "0")           # a higher level satisfies a lower need


@pytest.mark.parametrize("bad", ["avx3", "AVX2", "", 2, "none"])
def test_requires_cpu_must_be_a_level(tmp_path, bad):
    add_preset(tmp_path, "p9", 8204, gpus=("0",), requires_cpu=bad)
    with pytest.raises(PresetError, match="requires_cpu"):
        load_presets(tmp_path / "presets")


@pytest.mark.parametrize("images,message", [
    ({"cpu": {"avx3": "x:1"}}, "CPU levels"), ({"cpu": {}}, "CPU levels"), ({"cpu": {"avx2": "bad image"}}, "CPU levels"), ({"cpu": {"avx2": 5}}, "CPU levels"),
    ({"rocm": {"avx2": "x:1"}}, "not a valid image name"), ({"cpu": [1]}, "not a valid image name"),
])
def test_bad_cpu_images_are_refused(tmp_path, images, message):
    add_cpu_preset(tmp_path, "bad", 8205, images=images)
    with pytest.raises(PresetError, match=message):
        load_presets(tmp_path / "presets")


def test_a_preset_that_lists_cpu_needs_a_cpu_image(tmp_path):
    add_cpu_preset(tmp_path, "bad", 8206, images={"rocm": "r:1"})
    with pytest.raises(PresetError, match="no image for the cpu"):
        load_presets(tmp_path / "presets")


def test_a_profile_step_on_the_cpu_needs_a_preset_that_can(make_service, tmp_path):
    add_cpu_preset(tmp_path)
    add_profile(tmp_path, "ok", [{"preset": "tiny", "gpu": "cpu"}, {"preset": "example-model", "gpu": "0"}])
    assert "ok" in make_service(gpus={"0": ["/dev/dri/card1"]}).profiles
    (tmp_path / "profiles" / "ok.yaml").unlink()
    add_profile(tmp_path, "bad", [{"preset": "example-model", "gpu": "cpu"}])
    from ainode.profiles import ProfileError
    with pytest.raises(ProfileError, match="does not allow gpu 'cpu'|cannot run on the cpu"):
        make_service()


# ── the cpu coexists with GPU containers; one cpu container at a time ─────────────────────────────
def test_a_cpu_load_does_not_free_a_gpu_and_a_gpu_load_does_not_free_the_cpu(make_service, tmp_path):
    add_cpu_preset(tmp_path)
    ex = FakeDocker()
    svc = cpu_service(make_service, tmp_path, ex=ex, health=lambda h, p: True)
    svc.launcher.load(svc.launcher.plan("example-model", "0"))
    out = svc.launcher.load(svc.launcher.plan("tiny", "cpu"))
    assert out["stopped"] == [] and sorted(ex.running) == ["ainode-example-model", "ainode-tiny"]
    add_preset(tmp_path, "second", 8207, gpus=("0",))
    svc = cpu_service(make_service, tmp_path, ex=ex, health=lambda h, p: True)
    out = svc.launcher.load(svc.launcher.plan("second", "0"))
    assert out["stopped"] == ["ainode-example-model"] and "ainode-tiny" in ex.running                  # only the container on that GPU went
    assert {c.name: c.gpus for c in svc.launcher.containers()} == {"ainode-tiny": ("cpu",), "ainode-second": ("0",)}


def test_only_one_cpu_container_at_a_time_unless_the_preset_says_otherwise(make_service, tmp_path):
    add_cpu_preset(tmp_path, "a", 8210)
    add_cpu_preset(tmp_path, "b", 8211)
    add_cpu_preset(tmp_path, "c", 8212, cpu_exclusive=False)
    ex = FakeDocker()
    svc = cpu_service(make_service, tmp_path, ex=ex, health=lambda h, p: True)
    svc.launcher.load(svc.launcher.plan("a", "cpu"))
    assert svc.launcher.load(svc.launcher.plan("b", "cpu"))["stopped"] == ["ainode-a"] and sorted(ex.running) == ["ainode-b"]
    assert svc.launcher.load(svc.launcher.plan("c", "cpu"))["stopped"] == [] and sorted(ex.running) == ["ainode-b", "ainode-c"]     # c shares the cpu
    assert svc.launcher.load(svc.launcher.plan("a", "cpu"))["stopped"] == ["ainode-b", "ainode-c"]                                      # but a asks to be alone


def test_node_status_shows_a_cpu_container_on_the_cpu(make_service, tmp_path):
    add_cpu_preset(tmp_path)
    ex = FakeDocker()
    svc = cpu_service(make_service, tmp_path, ex=ex, health=lambda h, p: True)
    svc.launcher.load(svc.launcher.plan("tiny", "cpu"))
    st = svc.dispatch("node_status", {}, "t")
    assert [(c["name"], c["gpus"]) for c in st["containers"]] == [("ainode-tiny", ["cpu"])]


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def doctor(tmp_path, fixture, drop_example=False, logical=None, **cfg):
    from ainode.cli import run_doctor
    tmp_path.mkdir(exist_ok=True)
    path = write_config(tmp_path, **cfg)
    if drop_example:
        (tmp_path / "presets" / "example-model.yaml").unlink()                              # (write_config puts the example preset back each time)
    return {c.name: c for c in run_doctor(str(path), FakeExecutor(), check_port=False, proc_root=proc_with(tmp_path, fixture, "dproc", logical=logical), sys_root=tmp_path / "dsys",
                                                                                                           host_root=tmp_path / "dhost")}


def test_doctor_shows_the_cpu_and_its_level(tmp_path):
    c = doctor(tmp_path, "i5-8400_coffee_lake", logical=6)["cpu"]
    assert c.status == "ok" and "i5-8400" in c.detail and "instruction-set level avx2" in c.detail and "6 logical / 6 physical" in c.detail


def test_doctor_warns_for_presets_no_image_of_this_cpu_can_run(tmp_path):
    add_cpu_preset(tmp_path, "needs-avx2", 8220, images={"cpu": {"avx2": "x:1"}})
    add_cpu_preset(tmp_path, "fine", 8221)
    add_preset(tmp_path, "gpu-avx512", 8222, gpus=("0",), requires_cpu="avx512")
    c = doctor(tmp_path, "xeon_e5-2670_v2")["preset cpu levels"]
    assert c.status == "warn" and "needs-avx2 (no image for the avx level)" in c.detail and "gpu-avx512 (needs avx512)" in c.detail
    assert "fine (" not in c.detail                                                         # that one has a baseline image
    ok_ = doctor(tmp_path, "sapphire_rapids_xeon")["preset cpu levels"]
    assert ok_.status == "ok"


def test_doctor_for_a_node_without_gpus(tmp_path):
    add_cpu_preset(tmp_path)
    c = doctor(tmp_path, "i5-8400_coffee_lake", drop_example=True, gpus={})                # the example preset wants GPUs this node does not have
    assert c["preset GPUs"].status == "ok" and "runs models on the cpu" in c["preset GPUs"].detail


def test_doctor_warns_about_cpu_threads_beyond_the_cores(tmp_path):
    c = doctor(tmp_path, "i5-8400_coffee_lake", logical=6, cpu_threads=12)
    assert c["cpu_threads"].status == "warn" and "6 will be used" in c["cpu_threads"].detail
    assert "cpu_threads" not in doctor(tmp_path / "y", "i5-8400_coffee_lake", logical=6, cpu_threads=4)


def test_physical_cores_from_core_ids_or_from_cpu_cores_or_not_at_all():
    two_threads = "".join(f"processor\t: {i}\nphysical id\t: 0\ncore id\t\t: {i // 2}\ncpu cores\t: 99\nflags\t\t: avx\n\n" for i in range(4))
    assert inventory.parse_cpuinfo(two_threads)["physical_cores"] == 2                                  # counted from the (package, core id) pairs, not from the 99
    vm = "".join(f"processor\t: {i}\ncpu cores\t: 4\nflags\t\t: avx\n\n" for i in range(8))               # a VM: no ids, but 'cpu cores'
    assert inventory.parse_cpuinfo(vm)["physical_cores"] == 4
    bare = "".join(f"processor\t: {i}\nflags\t\t: avx\n\n" for i in range(3))
    assert inventory.parse_cpuinfo(bare)["physical_cores"] is None and inventory.parse_cpuinfo(bare)["logical_cores"] == 3


def test_threads_when_the_physical_cores_are_unknown_use_the_logical_cores_minus_one(make_service, tmp_path):
    bare = "".join(f"processor\t: {i}\nflags\t\t: avx\n\n" for i in range(3))
    assert cpu_service(make_service, tmp_path, bare).launcher.cpu_threads() == 2

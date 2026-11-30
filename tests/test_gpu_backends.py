"""Item 3a: a backend for each GPU (rocm, nvidia, vulkan, intel) in the config, the presets and the docker run line."""
import pytest
import yaml

from ainode.config import ConfigError, load_config
from ainode.launcher import BadRequest
from ainode.presets import PresetError, load_presets

from conftest import GPUS, FakeDocker, FakeExecutor, add_preset, add_profile, prepare_presets, write_config

MIXED = {
    "0": {"backend": "rocm", "devices": ["/dev/dri/card1", "/dev/dri/renderD128"]},
    "1": {"backend": "nvidia", "index": 0},
    "2": {"backend": "vulkan", "devices": ["/dev/dri/renderD130"]},
    "3": {"backend": "intel", "devices": ["/dev/dri/renderD131"]},
    "4": {"backend": "nvidia", "index": 1},
}


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


IMAGES = {"rocm": "llama-rocm:t", "cuda": "llama-cuda:t", "vulkan": "llama-vulkan:t", "intel": "llama-intel:t"}


def multi(tmp_path, pid="multi", port=8090, **extra):
    """A preset with one image for each backend, allowed on every card."""
    add_preset(tmp_path, pid, port, gpus=("0", "1", "2", "3", "4", "both"), **extra)
    path = tmp_path / "presets" / f"{pid}.yaml"
    data = yaml.safe_load(path.read_text())
    del data["image"]
    data["images"] = IMAGES
    path.write_text(yaml.safe_dump(data))


def devices_of(argv):
    return [argv[i + 1] for i, x in enumerate(argv) if x == "--device"]


# ── the old form is unchanged ─────────────────────────────────────────────────────────────────────
def test_old_list_form_is_rocm_and_the_run_line_is_exactly_the_old_one(make_service, tmp_path):
    svc = make_service()
    assert svc.config.spec_for("0").backend == "rocm" and svc.config.gpus["0"] == ("/dev/dri/card1", "/dev/dri/renderD128")
    a = list(svc.launcher.plan("example-model", "0").argv)
    assert a[:5] == ["docker", "run", "--name=ainode-example-model", "--volume", f"{tmp_path / 'models'}:/models:ro"]
    assert a[5:16] == ["--network=bridge", "--workdir=/workspace/llama.cpp", "-p", "127.0.0.1:8084:8080",
                       "--device", "/dev/kfd:/dev/kfd", "--device", "/dev/dri/card1:/dev/dri/card1",
                       "--device", "/dev/dri/renderD128:/dev/dri/renderD128", "--group-add"]
    assert a[16:20] == ["video", "--detach=true", "llama-cpp-rocm63:v2", "/workspace/llama.cpp/build/bin/llama-server"]
    assert "--gpus" not in a and "--label" not in a and "--env" not in a


def test_the_new_form_with_rocm_gives_the_same_line(make_service):
    old = make_service().launcher.plan("example-model", "0").argv
    new = make_service(gpus={"0": {"backend": "rocm", "devices": GPUS["0"]}, "1": GPUS["1"]}).launcher.plan("example-model", "0").argv
    assert old == new


# ── one line for each backend ─────────────────────────────────────────────────────────────────────
def test_rocm_card_in_a_mixed_node(make_service, tmp_path):
    multi(tmp_path)
    a = list(make_service(gpus=MIXED).launcher.plan("multi", "0").argv)
    assert devices_of(a) == ["/dev/kfd:/dev/kfd", "/dev/dri/card1:/dev/dri/card1", "/dev/dri/renderD128:/dev/dri/renderD128"]
    assert a[a.index("--group-add") + 1] == "video" and "llama-rocm:t" in a


def test_nvidia_gpus_mode_passes_gpus_and_no_dri(make_service, tmp_path):
    multi(tmp_path)
    a = list(make_service(gpus=MIXED).launcher.plan("multi", "1").argv)
    assert a[a.index("--gpus") + 1] == "device=0"
    assert "--device" not in a and "--group-add" not in a
    assert not any("/dev/dri" in x or "/dev/kfd" in x for x in a)
    assert a[a.index("--label") + 1] == "ainode.gpus=1"
    assert "llama-cuda:t" in a and "llama-rocm:t" not in a


def test_nvidia_cdi_mode_passes_the_cdi_device(make_service, tmp_path):
    multi(tmp_path)
    a = list(make_service(gpus=MIXED, nvidia_mode="cdi").launcher.plan("multi", "1").argv)
    assert devices_of(a) == ["nvidia.com/gpu=0"] and "--gpus" not in a
    assert not any("/dev/dri" in x for x in a)


def test_two_nvidia_cards_in_one_model(make_service, tmp_path):
    multi(tmp_path)
    gpus = {"0": {"backend": "nvidia", "index": 0}, "1": {"backend": "nvidia", "index": 1}}
    svc = make_service(gpus=gpus)
    a = list(svc.launcher.plan("multi", "both").argv)
    assert a[a.index("--gpus") + 1] == '"device=0,1"'                       # quoted inside: docker reads the value as CSV
    assert a[a.index("--label") + 1] == "ainode.gpus=0,1"
    cdi = list(make_service(gpus=gpus, nvidia_mode="cdi").launcher.plan("multi", "both").argv)
    assert devices_of(cdi) == ["nvidia.com/gpu=0", "nvidia.com/gpu=1"]


def test_vulkan_and_intel_hand_over_only_their_render_nodes(make_service, tmp_path):
    multi(tmp_path)
    svc = make_service(gpus=MIXED)
    v = list(svc.launcher.plan("multi", "2").argv)
    assert devices_of(v) == ["/dev/dri/renderD130:/dev/dri/renderD130"] and "llama-vulkan:t" in v and "/dev/kfd:/dev/kfd" not in v
    i = list(svc.launcher.plan("multi", "3").argv)
    assert devices_of(i) == ["/dev/dri/renderD131:/dev/dri/renderD131"] and "llama-intel:t" in i


def test_plan_carries_the_image_of_the_backend(make_service, tmp_path):
    multi(tmp_path)
    svc = make_service(gpus=MIXED)
    assert [svc.launcher.plan("multi", k).image for k in "01234"] == ["llama-rocm:t", "llama-cuda:t", "llama-vulkan:t", "llama-intel:t", "llama-cuda:t"]


def test_a_single_image_serves_every_backend(make_service, tmp_path):
    add_preset(tmp_path, "one", 8091, gpus=("0", "1", "2"))
    svc = make_service(gpus=MIXED)
    assert {svc.launcher.plan("one", k).image for k in "012"} == {"llama:test"}


# ── mixed backends in one combination ─────────────────────────────────────────────────────────────
def test_both_across_two_backends_is_refused(make_service, tmp_path):
    multi(tmp_path)
    ex = FakeExecutor()
    with pytest.raises(BadRequest, match="different backends"):
        make_service(ex, gpus={"0": GPUS["0"], "1": {"backend": "nvidia", "index": 0}}).launcher.plan("multi", "both")
    assert ex.calls == []


def test_a_profile_step_on_a_mixed_both_is_refused_when_the_node_starts(make_service, tmp_path):
    multi(tmp_path)
    add_profile(tmp_path, "p", [{"preset": "multi", "gpu": "both"}])
    from ainode.profiles import ProfileError
    with pytest.raises(ProfileError, match="different backends"):
        make_service(gpus={"0": GPUS["0"], "1": {"backend": "nvidia", "index": 0}})


def test_a_profile_step_without_an_image_for_its_backend_is_refused_when_the_node_starts(make_service, tmp_path):
    add_preset(tmp_path, "rocm-only", 8092, gpus=("0", "1"))
    path = tmp_path / "presets" / "rocm-only.yaml"
    data = yaml.safe_load(path.read_text())
    del data["image"]
    data["images"] = {"rocm": "r:1"}
    path.write_text(yaml.safe_dump(data))
    add_profile(tmp_path, "p", [{"preset": "rocm-only", "gpu": "1"}])
    from ainode.profiles import ProfileError
    with pytest.raises(ProfileError, match="no image for backend nvidia"):
        make_service(gpus={"0": GPUS["0"], "1": {"backend": "nvidia", "index": 0}})


def test_a_preset_without_an_image_for_the_backend_says_so(make_service, tmp_path):
    add_preset(tmp_path, "rocm-only", 8092, gpus=("0", "1"))
    path = tmp_path / "presets" / "rocm-only.yaml"
    data = yaml.safe_load(path.read_text())
    del data["image"]
    data["images"] = {"rocm": "r:1"}
    path.write_text(yaml.safe_dump(data))
    svc = make_service(gpus={"0": GPUS["0"], "1": {"backend": "nvidia", "index": 0}})
    with pytest.raises(BadRequest, match="preset 'rocm-only' has no image for backend nvidia"):
        svc.launcher.plan("rocm-only", "1")
    assert svc.launcher.plan("rocm-only", "0").image == "r:1"


# ── per-backend extras ────────────────────────────────────────────────────────────────────────────
def test_backend_extras_are_added_only_for_that_backend(make_service, tmp_path):
    multi(tmp_path, backends={"nvidia": {"args": ["--no-mmap"], "env": {"CUDA_VISIBLE_DEVICES": "0", "GGML_CUDA_NO_PINNED": "1"}},
                              "rocm": {"env": {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"}}})
    svc = make_service(gpus=MIXED)
    n = list(svc.launcher.plan("multi", "1").argv)
    assert [n[i + 1] for i, x in enumerate(n) if x == "--env"] == ["CUDA_VISIBLE_DEVICES=0", "GGML_CUDA_NO_PINNED=1"]
    assert n[-1] == "--no-mmap"
    r = list(svc.launcher.plan("multi", "0").argv)
    assert [r[i + 1] for i, x in enumerate(r) if x == "--env"] == ["HSA_OVERRIDE_GFX_VERSION=11.0.0"] and "--no-mmap" not in r
    v = list(svc.launcher.plan("multi", "2").argv)
    assert "--env" not in v


# ── config rejections ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("gpus,message", [
    ({"0": {"backend": "tpu", "devices": ["/dev/dri/renderD128"]}}, "backend must be one of"),
    ({"0": {"devices": ["/dev/dri/renderD128"]}}, "backend must be one of"),
    ({"0": {"backend": "nvidia"}}, "index"),
    ({"0": {"backend": "nvidia", "index": -1}}, "index"),
    ({"0": {"backend": "nvidia", "index": "0"}}, "index"),
    ({"0": {"backend": "nvidia", "index": True}}, "index"),
    ({"0": {"backend": "nvidia", "index": 0, "devices": ["/dev/dri/card1"]}}, "no /dev/dri"),
    ({"0": {"backend": "vulkan", "index": 0}}, "only for backend nvidia"),
    ({"0": {"backend": "vulkan"}}, "list of device files"),
    ({"0": {"backend": "vulkan", "devices": ["/dev/kfd"]}}, "under /dev/dri/"),
    ({"0": {"backend": "intel", "devices": ["/dev/dri/../sda"]}}, "device files"),
    ({"0": {"backend": "rocm", "devices": ["relative"]}}, "device files"),
    ({"0": {"backend": "rocm", "devices": ["/dev/dri/card1"], "privileged": True}}, "unknown key"),
    ({"0": "nvidia"}, "must be a list"),
    ({"a": {"backend": "nvidia", "index": 0}}, "must be a number"),
])
def test_bad_gpu_entries_are_refused(tmp_path, gpus, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, gpus=gpus))


@pytest.mark.parametrize("mode", ["docker", "GPUS", 1, "cdi,gpus"])
def test_bad_nvidia_mode_is_refused(tmp_path, mode):
    with pytest.raises(ConfigError, match="nvidia_mode"):
        load_config(write_config(tmp_path, nvidia_mode=mode))


def test_nvidia_mode_defaults_to_gpus(tmp_path):
    assert load_config(write_config(tmp_path)).nvidia_mode == "gpus"


# ── preset rejections ─────────────────────────────────────────────────────────────────────────────
def write_preset(tmp_path, **changes):
    add_preset(tmp_path, "p1", 8095, gpus=("0",))
    path = tmp_path / "presets" / "p1.yaml"
    data = yaml.safe_load(path.read_text())
    for k, v in changes.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    path.write_text(yaml.safe_dump(data))
    return tmp_path / "presets"


@pytest.mark.parametrize("changes,message", [
    ({"images": {"rocm": "a:1"}}, "not both"),                                       # image + images
    ({"image": None}, "'image' or an 'images'"),
    ({"image": None, "images": {"hip": "a:1"}}, "images key 'hip'"),
    ({"image": None, "images": {"nvidia": "a:1"}}, "images key 'nvidia'"),           # the key is cuda, not nvidia
    ({"image": None, "images": {"cuda": "bad image"}}, "not a valid image name"),
    ({"backends": {"tpu": {"args": []}}}, "backends key 'tpu'"),
    ({"backends": {"nvidia": {"env": {"lower": "1"}}}}, "environment name"),
    ({"backends": {"nvidia": {"env": {"A B": "1"}}}}, "environment name"),
    ({"backends": {"nvidia": {"env": {"A;RM": "1"}}}}, "environment name"),
    ({"backends": {"nvidia": {"env": {"-X": "1"}}}}, "environment name"),
    ({"backends": {"nvidia": {"env": {"OK": "line1\nline2"}}}}, "single line"),
    ({"backends": {"nvidia": {"args": ["a\x00b"]}}}, "NUL"),
    ({"backends": {"nvidia": {"image": "x"}}}, "Extra inputs"),
])
def test_bad_presets_are_refused(tmp_path, changes, message):
    with pytest.raises(PresetError, match=message):
        load_presets(write_preset(tmp_path, **changes))


def test_good_images_mapping_loads(tmp_path):
    presets = load_presets(write_preset(tmp_path, image=None, images={"rocm": "a:1", "cuda": "b:1"}))
    assert presets["p1"].image_for("nvidia") == "b:1" and presets["p1"].image_for("rocm") == "a:1"


# ── the image pre-check and the container map work for every backend ──────────────────────────────
def test_missing_image_is_refused_before_freeing_gpus_for_each_backend(make_service, tmp_path):
    multi(tmp_path)
    for card, image in (("0", "llama-rocm:t"), ("1", "llama-cuda:t"), ("2", "llama-vulkan:t"), ("3", "llama-intel:t")):
        ex = FakeDocker()
        ex.images = set(IMAGES.values()) - {image}
        svc = make_service(ex, gpus=MIXED)
        plan = svc.launcher.plan("multi", card)
        with pytest.raises(Exception, match="not available on this machine") as e:
            svc.launcher.load(plan)
        assert image in str(e.value) and "Nothing was changed" in str(e.value)
        assert not any(c[:2] in (("docker", "rm"), ("docker", "run")) for c in ex.calls)


def test_loading_on_one_nvidia_card_frees_only_what_holds_that_card(make_service, tmp_path):
    multi(tmp_path)
    multi(tmp_path, "other", 8093)
    multi(tmp_path, "third", 8094)
    ex = FakeDocker()
    svc = make_service(ex, gpus=MIXED, health=lambda h, p: True)
    svc.launcher.load(svc.launcher.plan("multi", "1"))           # nvidia 0
    svc.launcher.load(svc.launcher.plan("other", "4"))           # nvidia 1: must not free the first
    svc.launcher.load(svc.launcher.plan("third", "0"))           # rocm: must not free either
    assert sorted(ex.running) == ["ainode-multi", "ainode-other", "ainode-third"]
    out = svc.launcher.load(svc.launcher.plan("third", "1"))     # nvidia 0 again: frees "multi" only
    assert out["stopped"] == ["ainode-multi"]
    assert sorted(ex.running) == ["ainode-other", "ainode-third"]
    assert {c.name: c.gpus for c in svc.launcher.containers()} == {"ainode-other": ("4",), "ainode-third": ("1",)}


def test_containers_report_their_cards_for_every_backend(make_service, tmp_path):
    multi(tmp_path)
    ex = FakeDocker()
    svc = make_service(ex, gpus=MIXED, health=lambda h, p: True)
    for pid, card in (("a", "0"), ("b", "1"), ("c", "2"), ("d", "3")):
        multi(tmp_path, pid, 8100 + ord(pid))
    svc = make_service(ex, gpus=MIXED, health=lambda h, p: True)
    for pid, card in (("a", "0"), ("b", "1"), ("c", "2"), ("d", "3")):
        svc.launcher.load(svc.launcher.plan(pid, card))
    assert {c.preset: c.gpus for c in svc.launcher.containers()} == {"a": ("0",), "b": ("1",), "c": ("2",), "d": ("3",)}


def test_the_example_multi_backend_preset_loads():
    from conftest import EXAMPLES
    import yaml as _y
    from ainode.presets import Preset
    p = Preset.model_validate(_y.safe_load((EXAMPLES / "presets" / "example-multi-backend.yaml").read_text()))
    assert p.image_for("nvidia") == "llama-cpp-cuda:v1" and p.image_for("rocm") == "llama-cpp-rocm63:v2"

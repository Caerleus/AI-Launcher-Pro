"""The engine binary is not at the same place in every image: the node's own images keep it in /workspace/llama.cpp/build/bin,
the public ones (ghcr.io/ggml-org/llama.cpp:server, :full, :full-vulkan) in /app."""
import pytest
import yaml

from ainode.config import ConfigError, load_config

from conftest import add_preset, prepare_presets, write_config

PUBLIC = "ghcr.io/ggml-org/llama.cpp:server"


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def public_preset(tmp_path, pid="pub", image=PUBLIC, **extra):
    add_preset(tmp_path, pid, 8300, gpus=("cpu",), **extra)
    path = tmp_path / "presets" / f"{pid}.yaml"
    data = yaml.safe_load(path.read_text())
    data["image"] = image
    path.write_text(yaml.safe_dump(data))


def test_the_default_is_unchanged(make_service, tmp_path):
    a = list(make_service().launcher.plan("example-model", "0").argv)
    assert a[a.index("--workdir=/workspace/llama.cpp"):][0] == "--workdir=/workspace/llama.cpp"
    assert "/workspace/llama.cpp/build/bin/llama-server" in a and "/app/llama-server" not in a


def test_a_public_image_with_its_engine_path_gets_the_exact_run_line(make_service, tmp_path):
    public_preset(tmp_path)
    svc = make_service(engine_paths={PUBLIC: "/app/llama-server"})
    a = list(svc.launcher.plan("pub", "cpu").argv)
    assert a[:3] == ["docker", "run", "--name=ainode-pub"]
    assert a[3:8] == ["--volume", f"{tmp_path / 'models'}:/models:ro", "--network=bridge", "--workdir=/app", "-p"]
    assert a[a.index("--detach=true"):a.index("--detach=true") + 3] == ["--detach=true", PUBLIC, "/app/llama-server"]
    assert "/workspace/llama.cpp/build/bin/llama-server" not in a and "--workdir=/workspace/llama.cpp" not in a
    assert a[a.index("/app/llama-server") + 1:a.index("/app/llama-server") + 3] == ["-m", "/models/pub.gguf"]       # everything after the binary is as before


def test_only_the_listed_image_changes_and_the_rest_keep_the_default(make_service, tmp_path):
    public_preset(tmp_path)
    svc = make_service(engine_paths={PUBLIC: "/app/llama-server"})
    other = list(svc.launcher.plan("example-model", "0").argv)
    assert "/workspace/llama.cpp/build/bin/llama-server" in other and "--workdir=/workspace/llama.cpp" in other


def test_each_image_can_have_its_own_path(make_service, tmp_path):
    public_preset(tmp_path, "full", "ghcr.io/ggml-org/llama.cpp:full")
    public_preset(tmp_path, "vk", "ghcr.io/ggml-org/llama.cpp:full-vulkan")
    paths = {"ghcr.io/ggml-org/llama.cpp:full": "/app/llama-server", "ghcr.io/ggml-org/llama.cpp:full-vulkan": "/app/build/bin/llama-server"}
    svc = make_service(engine_paths=paths)
    assert "--workdir=/app" in svc.launcher.plan("full", "cpu").argv
    vk = svc.launcher.plan("vk", "cpu").argv
    assert "--workdir=/app/build/bin" in vk and "/app/build/bin/llama-server" in vk


def test_the_path_follows_the_image_chosen_for_the_backend(make_service, tmp_path):
    add_preset(tmp_path, "multi", 8301, gpus=("0", "cpu"))
    path = tmp_path / "presets" / "multi.yaml"
    data = yaml.safe_load(path.read_text())
    del data["image"]
    data["images"] = {"rocm": "my/rocm:1", "cpu": PUBLIC}
    path.write_text(yaml.safe_dump(data))
    svc = make_service(engine_paths={PUBLIC: "/app/llama-server"})
    assert "/app/llama-server" in svc.launcher.plan("multi", "cpu").argv
    assert "/workspace/llama.cpp/build/bin/llama-server" in svc.launcher.plan("multi", "0").argv


def test_the_image_check_still_asks_about_the_image(make_service, tmp_path):
    public_preset(tmp_path)
    svc = make_service(engine_paths={PUBLIC: "/app/llama-server"})
    assert svc.launcher.plan("pub", "cpu").image == PUBLIC


def test_no_engine_paths_is_the_default(tmp_path):
    assert load_config(write_config(tmp_path)).engine_paths == {}


@pytest.mark.parametrize("value", [
    "/app/llama-server", ["/app/llama-server"], {"bad image": "/app/llama-server"}, {PUBLIC: "app/llama-server"}, {PUBLIC: "/app/../bin/sh"},
    {PUBLIC: "/"}, {PUBLIC: "/app/"}, {PUBLIC: "/app/llama server"}, {PUBLIC: "/app/llama-server; id"}, {PUBLIC: "/app/$(id)"}, {PUBLIC: 5}, {5: "/app/x"},
    {PUBLIC: "/app/llama\nserver"}, {PUBLIC: "-/app"}, {"": "/app/x"}, {PUBLIC: "/" + "a" * 300}, {PUBLIC: ""},
])
def test_bad_engine_paths_are_refused(tmp_path, value):
    with pytest.raises(ConfigError, match="engine_paths"):
        load_config(write_config(tmp_path, engine_paths=value))


def test_a_good_engine_path_is_accepted(tmp_path):
    cfg = load_config(write_config(tmp_path, engine_paths={PUBLIC: "/app/llama-server", "my/img:1": "/opt/llama.cpp/bin/llama-server"}))
    assert cfg.engine_paths == {PUBLIC: "/app/llama-server", "my/img:1": "/opt/llama.cpp/bin/llama-server"}

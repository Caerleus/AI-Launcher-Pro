"""Where llama-server lives inside an image: found and checked by the node, remembered in engines.json, config.yaml still wins.
Also the Docker rule for containers that use a GPU: never `--user` (the GPU is not seen and everything runs on the cpu without an error)."""
import json
from pathlib import Path

import pytest

from ainode.engines import KNOWN_ENGINE_PATHS, EngineStore, detect, images_of, looks_like_a_server, probe
from ainode.executor import CommandResult
from ainode.launcher import ENGINE_BINARY
from ainode.service import ActionFailed, BadArguments, PermissionDenied

from conftest import FakeExecutor, add_preset, ok, prepare_presets

PUBLIC = "ghcr.io/ggml-org/llama.cpp:server"
FULL = "ghcr.io/ggml-org/llama.cpp:full-vulkan"


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def use_image(tmp_path, pid, image, port=8300):
    """A preset on the cpu that runs `image`."""
    import yaml
    add_preset(tmp_path, pid, port, gpus=("cpu",))
    path = tmp_path / "presets" / f"{pid}.yaml"
    data = yaml.safe_load(path.read_text())
    data["image"] = image
    path.write_text(yaml.safe_dump(data))


def docker_with(engines: dict[str, set[str]], missing_test: str | None = None):
    """A docker where each image has some executable files; `docker run ... test -x PATH` answers like the real one (exit 1, no text, when it is not there)."""
    def handler(argv):
        a = list(argv)
        if a[:2] == ["docker", "run"] and "--entrypoint" in a:
            if missing_test:
                return CommandResult(tuple(a), 127, "", missing_test)
            image, path = a[-3], a[-1]
            return ok(a) if path in engines.get(image, set()) else CommandResult(tuple(a), 1, "", "")
        return None
    return FakeExecutor(handler=handler)


# ── the file ──────────────────────────────────────────────────────────────────────────────────────
def test_the_store_remembers_replaces_and_forgets(tmp_path):
    store = EngineStore(tmp_path / "engines.json")
    assert store.all() == {} and store.get(PUBLIC) is None
    assert store.set(PUBLIC, "/app/llama-server") is None
    assert store.set(PUBLIC, "/app/build/bin/llama-server") == "/app/llama-server"          # says what it had before
    assert EngineStore(tmp_path / "engines.json").get(PUBLIC) == "/app/build/bin/llama-server"    # it is a file, not memory
    assert store.remove(PUBLIC) is True and store.remove(PUBLIC) is False and store.all() == {}


@pytest.mark.parametrize("content", ["", "not json", "[1, 2]", '{"x": 5}', '{"img:1": {"path": "relative/llama-server"}}', '{"img:1": {"path": "/a/../b/llama-server"}}'])
def test_a_damaged_or_unsafe_file_is_an_empty_one(tmp_path, content):
    (tmp_path / "engines.json").write_text(content)
    assert EngineStore(tmp_path / "engines.json").all() == {}


def test_a_good_entry_survives_a_bad_neighbour(tmp_path):
    (tmp_path / "engines.json").write_text(json.dumps({"a:1": {"path": "/app/llama-server"}, "b:1": {"path": "nope"}}))
    assert EngineStore(tmp_path / "engines.json").all() == {"a:1": "/app/llama-server"}


def test_only_a_file_that_says_server_is_a_server():
    assert looks_like_a_server("/app/llama-server") and looks_like_a_server("/opt/tandem/tandem-server")
    assert not looks_like_a_server("/bin/sh") and not looks_like_a_server("/usr/bin/python3") and not looks_like_a_server("/app/server/run")


# ── who decides ───────────────────────────────────────────────────────────────────────────────────
def test_the_default_is_the_default(make_service):
    assert make_service().launcher.engine_of(PUBLIC) == (None, "default")


def test_a_registered_path_changes_the_run_line_and_only_for_that_image(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service()
    svc.launcher.engines.set(PUBLIC, "/app/llama-server")
    a = list(svc.launcher.plan("pub", "cpu").argv)
    assert "--workdir=/app" in a and a[a.index("--detach=true") + 1:a.index("--detach=true") + 3] == [PUBLIC, "/app/llama-server"]
    other = list(svc.launcher.plan("example-model", "0").argv)
    assert ENGINE_BINARY in other and "--workdir=/workspace/llama.cpp" in other


def test_config_yaml_wins_over_the_registered_path(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(engine_paths={PUBLIC: "/app/llama-server"})
    svc.launcher.engines.set(PUBLIC, "/somewhere/else-server")
    assert svc.launcher.engine_of(PUBLIC) == ("/app/llama-server", "config")
    assert "/somewhere/else-server" not in svc.launcher.plan("pub", "cpu").argv


def test_images_of_lists_every_image_of_a_preset(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service()
    assert images_of(svc.presets["pub"]) == [PUBLIC]
    assert len(images_of(svc.presets["example-model"])) >= 1


# ── looking inside an image ───────────────────────────────────────────────────────────────────────
def test_the_probe_is_a_quiet_one_shot_container():
    ex = docker_with({PUBLIC: {"/app/llama-server"}})
    assert probe(ex, PUBLIC, "/app/llama-server") == (True, "")
    argv = list(ex.calls[0])
    assert argv == ["docker", "run", "--rm", "--pull=never", "--network=none", "--entrypoint", "test", PUBLIC, "-x", "/app/llama-server"]
    assert not {"--volume", "--user", "--device", "-p", "--privileged"} & set(argv)          # nothing mounted, no gpu, no port


def test_the_probe_tells_missing_from_could_not_check():
    assert probe(docker_with({}), PUBLIC, "/app/llama-server") == (False, "")
    found, why = probe(docker_with({}, missing_test='exec: "test": executable file not found in $PATH'), PUBLIC, "/app/llama-server")
    assert found is None and "executable file not found" in why


def test_detect_tries_the_candidates_in_order_and_stops_at_the_first():
    ex = docker_with({FULL: {"/app/build/bin/llama-server", "/usr/local/bin/llama-server"}})
    assert detect(ex, FULL, (ENGINE_BINARY, *KNOWN_ENGINE_PATHS)) == ("/app/build/bin/llama-server", None)
    assert [c[-1] for c in ex.calls] == [ENGINE_BINARY, "/app/llama-server", "/app/build/bin/llama-server"]


def test_detect_gives_up_on_an_image_it_cannot_run():
    ex = docker_with({}, missing_test="boom")
    assert detect(ex, PUBLIC, KNOWN_ENGINE_PATHS) == (None, "boom") and len(ex.calls) == 1


# ── image_engine_register ─────────────────────────────────────────────────────────────────────────
def register(svc, image, path=None):
    return svc.dispatch("image_engine_register", {"image": image, **({"path": path} if path else {})}, "test")


def test_register_finds_the_server_and_the_next_load_uses_it(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_with({PUBLIC: {"/app/llama-server"}}))
    r = register(svc, PUBLIC)
    assert r["engine"] == "/app/llama-server" and r["source"] == "registered" and r["registered"] and r["checked"] and r["previous"] is None
    assert json.loads((tmp_path / "engines.json").read_text())[PUBLIC]["path"] == "/app/llama-server"
    argv = list(svc.launcher.plan("pub", "cpu").argv)
    assert argv.count("/app/llama-server") == 1 and "--workdir=/app" in argv


def test_register_a_given_path_checks_that_exact_file(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_with({PUBLIC: {"/opt/tandem/tandem-server"}})
    svc = make_service(ex)
    assert register(svc, PUBLIC, "/opt/tandem/tandem-server")["engine"] == "/opt/tandem/tandem-server"
    assert [c[-1] for c in ex.calls if c[:2] == ("docker", "run") and "test" in c] == ["/opt/tandem/tandem-server"]          # it looked at that path only


def test_register_says_when_the_default_is_already_right_and_writes_nothing(make_service, tmp_path):
    use_image(tmp_path, "own", "llama-cpp-rocm63:v2")
    svc = make_service(docker_with({"llama-cpp-rocm63:v2": {ENGINE_BINARY}}))
    svc.launcher.engines.set("llama-cpp-rocm63:v2", "/old/llama-server")
    r = register(svc, "llama-cpp-rocm63:v2")
    assert r["registered"] is False and r["source"] == "default"
    assert svc.launcher.engines.all() == {}                      # the stale entry for the default is gone


def test_register_finds_nothing_and_changes_nothing(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_with({}))
    with pytest.raises(ActionFailed, match="no llama-server found"):
        register(svc, PUBLIC)
    with pytest.raises(ActionFailed, match="no engine at /app/llama-server"):
        register(svc, PUBLIC, "/app/llama-server")
    assert not (tmp_path / "engines.json").exists()


def test_register_reports_an_image_it_cannot_run(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_with({}, missing_test="exec format error"))
    with pytest.raises(ActionFailed, match="could not look inside.*exec format error"):
        register(svc, PUBLIC)
    assert not (tmp_path / "engines.json").exists()


def test_register_refuses_an_image_that_is_not_on_this_machine(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_with({PUBLIC: {"/app/llama-server"}})
    ex.images = set()
    with pytest.raises(ActionFailed, match="not available on this machine"):
        register(make_service(ex), PUBLIC)
    assert not any(c[:2] == ("docker", "run") for c in ex.calls)          # no container was started for an image that is not there


def test_register_refuses_an_image_the_owner_did_not_list(make_service, tmp_path):
    ex = docker_with({"evil/img:1": {"/app/llama-server"}})
    with pytest.raises(PermissionDenied, match="not one the owner listed"):
        register(make_service(ex), "evil/img:1")
    assert not any(c[:2] == ("docker", "run") for c in ex.calls)


def test_register_accepts_an_image_listed_in_recipe_images(make_service):
    svc = make_service(docker_with({PUBLIC: {"/app/llama-server"}}), recipe_images=[PUBLIC])
    assert register(svc, PUBLIC)["registered"] is True


def test_register_refuses_what_config_yaml_already_says(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_with({PUBLIC: {"/app/llama-server"}}), engine_paths={PUBLIC: "/app/llama-server"})
    with pytest.raises(ActionFailed, match="engine_paths in config.yaml"):
        register(svc, PUBLIC, "/opt/other/llama-server")


def test_an_engine_named_in_config_is_looked_at_but_not_registered(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_scanning({PUBLIC: {"/app/llama-server"}})
    ex.images = {PUBLIC}
    svc = make_service(ex, engine_paths={PUBLIC: "/app/llama-server"})
    out = register(svc, PUBLIC)
    assert out["source"] == "config" and out["registered"] is False and out["caps"]["targets"] == ["gfx906"]
    assert svc.launcher.engines.all() == {}                                      # engines.json is left alone
    row = next(r for r in svc.dispatch("image_engines", {}, "test") if r["image"] == PUBLIC)
    assert row["source"] == "config" and row["scanned"] and row["backend"] == "rocm"


@pytest.mark.parametrize("path", ["/bin/sh", "/usr/bin/python3", "relative/llama-server", "/app/../llama-server", "/app/llama server", "/app/llama-server/", "/app/;rm-server"])
def test_register_refuses_a_path_that_is_not_a_plain_server_path(make_service, tmp_path, path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_with({PUBLIC: {path}})
    with pytest.raises(BadArguments):
        register(make_service(ex), PUBLIC, path)
    assert not any(c[:2] == ("docker", "run") for c in ex.calls) and not (tmp_path / "engines.json").exists()


def test_register_needs_the_operational_mode_and_nothing_runs_without_it(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_with({PUBLIC: {"/app/llama-server"}})
    svc = make_service(ex, mode="read_only")
    with pytest.raises(PermissionDenied):
        register(svc, PUBLIC)
    with pytest.raises(PermissionDenied):
        svc.dispatch("image_engine_forget", {"image": PUBLIC}, "test")
    assert ex.calls == [] and not (tmp_path / "engines.json").exists()


def test_register_is_in_the_audit_log(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_with({PUBLIC: {"/app/llama-server"}}))
    register(svc, PUBLIC)
    lines = [json.loads(x) for x in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert any(x["action"] == "image_engine_register" and x["ok"] and x["args"]["image"] == PUBLIC for x in lines)


# ── image_engine_forget and image_engines ─────────────────────────────────────────────────────────
def test_forget_goes_back_to_the_default(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_with({PUBLIC: {"/app/llama-server"}}))
    register(svc, PUBLIC)
    assert svc.dispatch("image_engine_forget", {"image": PUBLIC}, "test")["forgotten"] is True
    assert svc.launcher.engine_of(PUBLIC) == (None, "default")


def test_forget_says_where_a_config_entry_is(make_service):
    svc = make_service(engine_paths={PUBLIC: "/app/llama-server"})
    with pytest.raises(ActionFailed, match="config.yaml has it"):
        svc.dispatch("image_engine_forget", {"image": PUBLIC}, "test")
    with pytest.raises(ActionFailed, match="nothing is registered"):
        svc.dispatch("image_engine_forget", {"image": "other:1"}, "test")


def test_image_engines_lists_every_image_with_who_decided(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    use_image(tmp_path, "full", FULL, port=8301)
    ex = docker_with({})
    ex.images = {PUBLIC}
    svc = make_service(ex, engine_paths={FULL: "/app/build/bin/llama-server"})
    svc.launcher.engines.set(PUBLIC, "/app/llama-server")
    rows = {r["image"]: r for r in svc.dispatch("image_engines", {}, "test")}
    assert rows[PUBLIC] == {"image": PUBLIC, "engine": "/app/llama-server", "source": "registered", "used_by": ["pub"], "present": True, "listed": True,
                            "scanned": False, "backend": None, "targets": None, "version": None, "mtp": None}
    assert rows[FULL]["source"] == "config" and rows[FULL]["present"] is False and rows[FULL]["used_by"] == ["full"]
    own = next(r for r in rows.values() if "example-model" in r["used_by"])
    assert own["source"] == "default" and own["engine"] == ENGINE_BINARY


def test_image_engines_works_in_read_only_mode_and_starts_no_container(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_with({})
    make_service(ex, mode="read_only").dispatch("image_engines", {}, "test")
    assert not any(c[:2] == ("docker", "run") for c in ex.calls)


def test_the_preview_says_where_the_engine_path_came_from(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service()
    first = svc.dispatch("preset_preview", {"preset": "pub", "gpu": "cpu"}, "test")
    assert first["engine"] == ENGINE_BINARY and first["engine_source"] == "default"
    svc.launcher.engines.set(PUBLIC, "/app/llama-server")
    second = svc.dispatch("preset_preview", {"preset": "pub", "gpu": "cpu"}, "test")
    assert second["engine"] == "/app/llama-server" and second["engine_source"] == "registered" and "/app/llama-server" in second["command"]


# ── the rule for containers that use a GPU ────────────────────────────────────────────────────────
def test_a_model_container_never_runs_with_user(make_service):
    """`--user 1000:1000` in a container with a GPU: the card is not seen and the model runs on the cpu without an error. Root, /dev/kfd, /dev/dri and
    the video and render groups are what works; nothing the node builds may add --user."""
    svc = make_service()
    for gpu in ("0", "1", "both", "cpu"):
        try:
            argv = list(svc.launcher.plan("example-model", gpu).argv)
        except Exception:
            continue                                       # a combination this preset does not allow
        assert "--user" not in argv and not any(a.startswith("--user=") or a in ("-u",) for a in argv)
    argv = list(svc.launcher.plan("example-model", "0").argv)
    assert "--group-add" in argv and "video" in argv


def test_no_source_file_builds_a_user_flag_for_a_run_container():
    src = Path(__file__).resolve().parent.parent / "src" / "ainode"
    for name in ("launcher.py", "gpubackends.py"):
        text = (src / name).read_text(encoding="utf-8")
        assert '"--user"' not in text and "'--user'" not in text and "--user=" not in text, f"{name} must not pass --user to a run container"


# ── what an image can run: version, backend and the GPU families the engine was built for ─────────────────────────────────────────────────
from ainode.engines import CapsStore, local_images, parse_caps, scan

SCAN_OUT = "VERSION=version: 5123 (abc1234)\nBACKEND=hip\nTARGET=gfx906\nTARGET=gfx906\n"


def docker_scanning(engines, scan_out=SCAN_OUT, scan_fail=None):
    """docker_with, plus the scan run (`--entrypoint sh`) answering with `scan_out`."""
    base = docker_with(engines)
    plain = base.handler

    def handler(argv):
        a = list(argv)
        if a[:2] == ["docker", "run"] and "sh" in a and "--entrypoint" in a:
            return CommandResult(tuple(a), 1, "", scan_fail) if scan_fail else ok(a, scan_out)
        return plain(argv)
    base.handler = handler
    return base


def test_parse_caps_reads_version_backend_and_targets():
    assert parse_caps(SCAN_OUT) == {"version": "version: 5123 (abc1234)", "backend": "rocm", "targets": ["gfx906"], "mtp": None, "scan": 2}
    assert parse_caps("TARGET=sm_86\nBACKEND=cuda") == {"version": None, "backend": "cuda", "targets": ["sm_86"], "mtp": None, "scan": 2}
    assert parse_caps("TARGET=gfx1030")["backend"] == "rocm"                       # a gfx target means rocm even when no library says so
    assert parse_caps("") == {"version": None, "backend": "cpu", "targets": [], "mtp": None, "scan": 2}
    assert parse_caps("MTP=yes")["mtp"] is True and parse_caps("MTP=no")["mtp"] is False and parse_caps("MTP=maybe")["mtp"] is None   # the engine's own help decides; anything else is unknown
    assert parse_caps("TARGET=rm -rf\nBACKEND=evil")["targets"] == []              # only what looks like a GPU family or a known backend is kept


def test_scan_runs_one_locked_down_container_and_passes_only_the_path():
    ex = docker_scanning({PUBLIC: {"/app/llama-server"}})
    caps, why = scan(ex, PUBLIC, "/app/llama-server")
    argv = next(c for c in ex.calls if c[:2] == ("docker", "run"))
    assert caps["backend"] == "rocm" and why == ""
    for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--pull=never", "--security-opt=no-new-privileges"):
        assert flag in argv
    assert argv[-1] == "/app/llama-server" and "--gpus" not in argv and "--device" not in argv and "--volume" not in argv


def test_scan_says_why_when_the_image_cannot_be_looked_into():
    ex = docker_scanning({PUBLIC: {"/app/llama-server"}}, scan_fail="sh: not found")
    assert scan(ex, PUBLIC, "/app/llama-server") == (None, "sh: not found")


def test_local_images_keeps_only_tagged_images():
    ex = FakeExecutor(handler=lambda a: ok(a, "a/b:one 111\n<none>:<none> 222\nbad name:x 333\nc:two 444\n") if a[:2] == ("docker", "images") else None)
    assert local_images(ex) == {"a/b:one": "111", "c:two": "444"}


def test_caps_hide_after_the_image_is_rebuilt(tmp_path):
    store = CapsStore(tmp_path / "caps.json")
    store.set(PUBLIC, "id1", "/app/llama-server", {"version": "v", "backend": "rocm", "targets": ["gfx906"]})
    assert store.get(PUBLIC, "id1")["targets"] == ["gfx906"]
    assert store.get(PUBLIC, "id2") is None and store.get(PUBLIC, None) is None and store.get("other", "id1") is None


def test_register_stores_what_the_image_can_run_and_the_list_shows_it(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    ex = docker_scanning({PUBLIC: {"/app/llama-server"}})
    ex.images = {PUBLIC}
    svc = make_service(ex)
    out = register(svc, PUBLIC)
    assert out["caps"] == {"version": "version: 5123 (abc1234)", "backend": "rocm", "targets": ["gfx906"], "mtp": None, "scan": 2} and out["caps_note"] is None
    row = next(r for r in svc.dispatch("image_engines", {}, "test") if r["image"] == PUBLIC)
    assert row["scanned"] and row["backend"] == "rocm" and row["targets"] == ["gfx906"] and row["version"].startswith("version: 5123")


def test_a_failed_scan_does_not_refuse_the_registration(make_service, tmp_path):
    use_image(tmp_path, "pub", PUBLIC)
    svc = make_service(docker_scanning({PUBLIC: {"/app/llama-server"}}, scan_fail="no shell here"))
    out = register(svc, PUBLIC)
    assert out["registered"] and out["caps"] is None and out["caps_note"] == "no shell here"


def test_an_image_nobody_listed_is_shown_but_not_scanned_unless_the_owner_allows_it(make_service, tmp_path):
    ex = docker_scanning({"stranger/llama:x": {"/app/llama-server"}})
    ex.images = {"stranger/llama:x"}
    svc = make_service(ex)
    row = next(r for r in svc.dispatch("image_engines", {}, "test") if r["image"] == "stranger/llama:x")
    assert row["listed"] is False and row["source"] == "unknown" and row["engine"] is None and row["scanned"] is False
    with pytest.raises(PermissionDenied, match="engine_scan_unlisted"):
        register(svc, "stranger/llama:x")
    svc2 = make_service(ex, engine_scan_unlisted=True)
    assert register(svc2, "stranger/llama:x")["caps"]["backend"] == "rocm"


def test_engine_scan_settings_are_checked(tmp_path):
    from ainode.config import ConfigError, load_config
    from conftest import write_config
    with pytest.raises(ConfigError, match="engine_scan_unlisted"):
        load_config(write_config(tmp_path, engine_scan_unlisted="yes"))
    with pytest.raises(ConfigError, match="engine_caps_file"):
        load_config(write_config(tmp_path, engine_caps_file="../x.json"))

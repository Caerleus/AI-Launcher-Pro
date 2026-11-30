"""Gap 3 of next-steps section 11: preset_preview shows the exact `docker run` and which engine argument wins."""
import shlex

import pytest
import yaml

from ainode import preview
from ainode.service import ActionFailed, BadArguments

from conftest import FakeExecutor


def add_preset(tmp_path, preset_id="p2", args=(), backends=None, port=8091):
    """A second preset next to the example one, using the same (empty) model file that conftest puts in tmp_path/models."""
    models, presets = tmp_path / "models", tmp_path / "presets"
    models.mkdir(exist_ok=True)
    presets.mkdir(exist_ok=True)
    (models / "m.gguf").write_bytes(b"")
    data = {"id": preset_id, "description": "test", "file": "m.gguf", "folders": [str(models)], "image": "llama-cpp-rocm63:v2", "port": port,
            "context": 32768, "cache": {"k": "q8_0", "v": "q8_0"}, "gpus": {"0": {}}, "args": list(args)}
    if backends:
        data["backends"] = backends
    (presets / f"{preset_id}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def run(make_service, tmp_path, args=(), backends=None, **overrides):
    add_preset(tmp_path, args=args, backends=backends)
    svc = make_service(FakeExecutor(), **overrides)
    return svc, svc.dispatch("preset_preview", {"preset": "p2", "gpu": "0"}, "t")


def by_flag(items, flag):
    return next(i for i in items if i["flag"] == flag)


def test_the_command_is_exactly_what_the_load_would_run(make_service):
    svc = make_service()
    result = svc.dispatch("preset_preview", {"preset": "example-model", "gpu": "0"}, "t")
    plan = svc.launcher.plan("example-model", "0")
    assert shlex.split(result["command"]) == list(plan.argv) == result["argv"]
    assert result["command"].startswith("docker run --name=ainode-example-model")
    assert (result["image"], result["backend"], result["port"], result["context"]) == (plan.image, "rocm", 8084, 32768)


def test_engine_args_are_split_by_who_wrote_them(make_service, tmp_path):
    _, r = run(make_service, tmp_path, args=["--temp", "0.7"], backends={"rocm": {"args": ["--no-mmap"]}})
    assert r["engine_args"]["node"][:2] == ["-m", "/models/m.gguf"]
    assert r["engine_args"]["preset"] == ["--temp", "0.7"] and r["engine_args"]["backend"] == ["--no-mmap"]


def test_nothing_is_overridden_when_the_preset_adds_only_new_arguments(make_service, tmp_path):
    _, r = run(make_service, tmp_path, args=["--temp", "0.7"])
    assert r["overridden"] == [] and r["warnings"] == []
    assert by_flag(r["effective"], "-ngl") == {"flag": "-ngl", "value": "99", "from": "node"}
    assert by_flag(r["effective"], "--parallel")["value"] == "1"


def test_ngl_auto_in_the_preset_wins_over_the_nodes_99(make_service, tmp_path):
    """The case seen on NODE_A with the flint-stock preset."""
    _, r = run(make_service, tmp_path, args=["-ngl", "auto"])
    o = by_flag(r["overridden"], "-ngl")
    assert o["wins"] == {"value": "auto", "from": "preset", "written_as": "-ngl"}
    assert o["replaced"] == [{"value": "99", "from": "node"}]
    assert by_flag(r["effective"], "-ngl") == {"flag": "-ngl", "value": "auto", "from": "preset"}
    assert r["command"].index("-ngl 99") < r["command"].index("-ngl auto")         # both are in the line: the later one wins


@pytest.mark.parametrize("args,flag,value", [
    (["--n-gpu-layers", "auto"], "-ngl", "auto"),            # another spelling of the same option
    (["--gpu-layers", "20"], "-ngl", "20"),
    (["-np", "4"], "--parallel", "4"),
    (["--ctx-size=8192"], "--ctx-size", "8192"),             # the --name=value form
    (["-c", "4096"], "--ctx-size", "4096"),
    (["-ctk", "f16"], "--cache-type-k", "f16"),
    (["-fa", "off"], "--flash-attn", "off"),
    (["--no-jinja"], "--jinja", "off"),                      # an option with no value
])
def test_every_spelling_of_an_option_is_recognised(make_service, tmp_path, args, flag, value):
    _, r = run(make_service, tmp_path, args=args)
    assert by_flag(r["effective"], flag)["value"] == value and by_flag(r["effective"], flag)["from"] == "preset"
    assert by_flag(r["overridden"], flag)["wins"]["value"] == value


def test_the_same_value_is_not_reported_as_an_override(make_service, tmp_path):
    _, r = run(make_service, tmp_path, args=["-ngl", "99"])
    assert r["overridden"] == []


def test_backend_extras_win_over_the_preset(make_service, tmp_path):
    _, r = run(make_service, tmp_path, args=["--threads", "4"], backends={"rocm": {"args": ["--threads", "8"]}})
    o = by_flag(r["overridden"], "--threads")
    assert o["wins"]["from"] == "backend rocm" and o["wins"]["value"] == "8"
    assert o["replaced"] == [{"value": "4", "from": "preset"}]


def test_an_unknown_option_and_its_value_are_skipped_and_the_next_known_one_is_still_read(make_service, tmp_path):
    _, r = run(make_service, tmp_path, args=["--some-new-flag", "auto", "-np", "2"])
    assert by_flag(r["effective"], "--parallel") == {"flag": "--parallel", "value": "2", "from": "preset"}
    assert by_flag(r["effective"], "-ngl")["from"] == "node"           # the unknown option's value ("auto") was not taken for an option of ours
    assert [o["flag"] for o in r["overridden"]] == ["--parallel"]


def test_changing_host_port_or_model_gives_a_warning(make_service, tmp_path):
    _, r = run(make_service, tmp_path, args=["--port", "9000", "-m", "/models/other.gguf", "--host", "127.0.0.1"])
    text = " ".join(r["warnings"])
    assert "--port" in text and "--host" in text and "-m" in text and len(r["warnings"]) == 3


def test_secret_looking_environment_values_are_hidden_in_the_view_but_not_in_the_real_command(make_service, tmp_path):
    svc, r = run(make_service, tmp_path, backends={"rocm": {"env": {"HF_TOKEN": "hunter2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}}})
    assert "hunter2" not in r["command"] and "hunter2" not in str(r["argv"])
    assert "HF_TOKEN=***" in r["command"] and "HSA_OVERRIDE_GFX_VERSION=10.3.0" in r["command"]
    assert "HF_TOKEN=hunter2" in svc.launcher.plan("p2", "0").argv                 # what actually runs is untouched


def test_it_is_read_only_and_works_in_read_only_mode(make_service, tmp_path):
    ex = FakeExecutor()
    add_preset(tmp_path)
    svc = make_service(ex, mode="read_only")
    assert svc.dispatch("preset_preview", {"preset": "p2", "gpu": "0"}, "t")["preset"] == "p2"
    assert not [c for c in ex.calls if c[:2] in (("docker", "run"), ("docker", "rm"), ("docker", "stop"))]        # nothing started, nothing freed


def test_it_reports_a_missing_image_without_failing(make_service, tmp_path):
    add_preset(tmp_path)
    ex = FakeExecutor()
    ex.images = set()                                                        # no image exists on this machine
    r = make_service(ex).dispatch("preset_preview", {"preset": "p2", "gpu": "0"}, "t")
    assert r["image_available"] is False and "llama-cpp-rocm63:v2" in r["image_note"]
    assert make_service().dispatch("preset_preview", {"preset": "example-model", "gpu": "0"}, "t")["image_available"] is True


def test_bad_requests_are_refused_like_the_load_would_refuse_them(make_service, tmp_path):
    svc = make_service()
    with pytest.raises(BadArguments):
        svc.dispatch("preset_preview", {"preset": "nope", "gpu": "0"}, "t")
    with pytest.raises(BadArguments):
        svc.dispatch("preset_preview", {"preset": "example-model", "gpu": "9"}, "t")
    with pytest.raises(BadArguments):
        svc.dispatch("preset_preview", {"preset": "example-model", "gpu": "0", "context": 100}, "t")
    (tmp_path / "models" / "example-model-Q4_K_M.gguf").unlink()
    with pytest.raises(ActionFailed):
        svc.dispatch("preset_preview", {"preset": "example-model", "gpu": "0"}, "t")


def test_context_can_be_previewed(make_service):
    r = make_service().dispatch("preset_preview", {"preset": "example-model", "gpu": "0", "context": 16384}, "t")
    assert by_flag(r["effective"], "--ctx-size")["value"] == "16384"


# ── the parser on its own ────────────────────────────────────────────────────────────────────────
def test_parse_keeps_order_and_source():
    got = preview.parse(["-ngl", "99", "--jinja", "--no-jinja", "--port=8080"], "node")
    assert [(g["flag"], g["value"]) for g in got] == [("-ngl", "99"), ("--jinja", "on"), ("--jinja", "off"), ("--port", "8080")]
    assert all(g["from"] == "node" for g in got)


def test_parse_of_a_value_less_end_does_not_crash():
    assert preview.parse(["-ngl"], "preset")[0]["value"] is None
    assert preview.parse([], "preset") == []

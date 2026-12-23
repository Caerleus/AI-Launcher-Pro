import pytest

from ainode.launcher import BadRequest, Busy, LaunchError
from ainode.models import link_volumes

from conftest import FakeExecutor, ok
from ainode.executor import CommandResult

NAMES = ("docker", "ps", "--filter", "name=^ainode-", "--format", "{{.Names}}")


def svc_and_launcher(make_service, executor=None, **kw):
    svc = make_service(executor, **kw)
    return svc, svc.launcher


# ── planning ──────────────────────────────────────────────────────────────────────────────────────
def test_plan_builds_the_run_command_for_one_gpu(make_service, tmp_path):
    _, launcher = svc_and_launcher(make_service)
    plan = launcher.plan("example-model", "0")
    a = list(plan.argv)
    assert a[:3] == ["docker", "run", "--name=ainode-example-model"]
    assert ["--volume", f"{tmp_path / 'models'}:/models:ro"] == a[3:5]
    assert a[a.index("-p") + 1] == "127.0.0.1:8084:8080"                 # published on the node's own address only
    devices = [a[i + 1] for i, x in enumerate(a) if x == "--device"]
    assert devices == ["/dev/kfd:/dev/kfd", "/dev/dri/card1:/dev/dri/card1", "/dev/dri/renderD128:/dev/dri/renderD128"]
    assert a[a.index("--ctx-size") + 1] == "32768" and a[a.index("--cache-type-k") + 1] == "q8_0"
    assert a[-4:] == ["--temp", "0.7", "--top-p", "0.95"]                  # preset arguments come last, untouched


def test_plan_for_both_gpus_uses_the_variant(make_service):
    plan = svc_and_launcher(make_service)[1].plan("example-model", "both")
    a = list(plan.argv)
    assert a[a.index("--ctx-size") + 1] == "65536" and a[a.index("--cache-type-k") + 1] == "f16"
    assert len([x for x in a if x == "--device"]) == 5                    # kfd + two devices for each of the two cards


def test_publish_all_drops_the_address(make_service):
    a = svc_and_launcher(make_service, publish="all")[1].plan("example-model", "1").argv
    assert a[a.index("-p") + 1] == "8084:8080"


def test_context_within_limits_is_accepted(make_service):
    assert svc_and_launcher(make_service)[1].plan("example-model", "0", 16000).context == 16000


@pytest.mark.parametrize("preset,gpu,context", [
    ("nope", "0", None), ("example-model", "5", None), ("example-model", "0; rm", None), ("example-model", "0", 100),
    ("example-model", "0", 70000), ("example-model", "0", -5)])
def test_bad_requests_are_refused_before_anything_runs(make_service, preset, gpu, context):
    ex = FakeExecutor()
    with pytest.raises(BadRequest):
        svc_and_launcher(make_service, ex)[1].plan(preset, gpu, context)
    assert ex.calls == []


def test_both_needs_two_gpus(make_service):
    with pytest.raises(BadRequest, match="at least two"):
        svc_and_launcher(make_service, gpus={"0": ["/dev/dri/renderD128"]})[1].plan("example-model", "both")


def test_missing_model_file_is_reported(make_service, tmp_path):
    svc, launcher = svc_and_launcher(make_service)
    for f in (tmp_path / "models").iterdir():
        f.unlink()
    with pytest.raises(LaunchError, match="not found"):
        launcher.plan("example-model", "0")


def volumes_of(plan):
    return [plan.argv[i + 1] for i, x in enumerate(plan.argv) if x == "--volume"]


def test_a_model_linked_from_another_disk_is_mounted_where_the_link_points(make_service, tmp_path):
    _, launcher = svc_and_launcher(make_service)
    file = tmp_path / "models" / launcher.presets["example-model"].file
    other = tmp_path / "other-disk" / file.name
    other.parent.mkdir()
    file.rename(other)
    file.symlink_to(other)
    plan = launcher.plan("example-model", "0")
    assert volumes_of(plan) == [f"{tmp_path / 'models'}:/models:ro", f"{other}:{other}:ro"]
    assert plan.argv.index(f"{other}:{other}:ro") < plan.argv.index("--detach=true")          # an option of docker, not an argument of the engine


def test_link_volumes_follows_relative_links_shards_and_draft_models(tmp_path):
    models, away = tmp_path / "a" / "models", tmp_path / "away"
    models.mkdir(parents=True)
    away.mkdir()
    for n in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "draft.gguf"):
        (away / n).write_bytes(b"x")
    (models / "m-00001-of-00002.gguf").write_bytes(b"x")                                   # one shard is here, the other is a relative link out of the folder
    (models / "m-00002-of-00002.gguf").symlink_to("../../away/m-00002-of-00002.gguf")
    (models / "draft.gguf").symlink_to("alias.gguf")                                        # a link to a link
    (models / "alias.gguf").symlink_to(away / "draft.gguf")
    (models / "plain.gguf").write_bytes(b"x")
    (models / "here.gguf").symlink_to("plain.gguf")
    (models / "gone.gguf").symlink_to(away / "gone.gguf")
    (models / "loop.gguf").symlink_to("loop.gguf")
    words = ["-m", "/models/m-00001-of-00002.gguf", "--model-draft=/models/draft.gguf", "--mmproj", "/models/here.gguf", "--lora", "/models/gone.gguf", "--x", "/models/loop.gguf"]
    assert link_volumes(models, words) == [f"{away}/m-00002-of-00002.gguf:/away/m-00002-of-00002.gguf:ro", f"{away}/draft.gguf:{away}/draft.gguf:ro"]


# ── loading ───────────────────────────────────────────────────────────────────────────────────────
def executor_with(containers: dict[str, str], run_ok: bool = True, calls_log=None):
    """containers: name -> devices string, as docker inspect would print them."""
    def handler(argv):
        if argv == NAMES or argv == ("docker", "ps", "-a", *NAMES[2:]):
            return ok(argv, "\n".join(containers))
        if argv[:2] == ("docker", "inspect"):
            return ok(argv, "\n".join(f"/{n}|running|{d}" for n, d in containers.items()))
        if argv[:2] == ("docker", "run"):
            return ok(argv, "abc123") if run_ok else CommandResult(argv, 125, "", "docker: image not found")
        if argv[:2] == ("docker", "logs"):
            return ok(argv, "loading tensors...")
        if argv[:2] == ("docker", "rm"):
            return ok(argv)
        return None
    return FakeExecutor(handler=handler)


def test_load_frees_only_the_requested_gpus_then_starts_and_waits(make_service):
    ex = executor_with({"ainode-big": "/dev/dri/card1 /dev/dri/renderD128 /dev/kfd ", "ainode-small": "/dev/dri/card2 /dev/dri/renderD129 /dev/kfd "})
    answers = iter([False, False, True])
    svc, launcher = svc_and_launcher(make_service, ex, health=lambda host, port: next(answers), health_interval_seconds=1)
    result = launcher.load(launcher.plan("example-model", "0"))
    assert result["ready"] is True and result["stopped"] == ["ainode-big"] and result["port"] == 8084
    removed = [c[3] for c in ex.calls if c[:3] == ("docker", "rm", "-f")]
    assert removed == ["ainode-big", "ainode-example-model"]                # not ainode-small (other card); own old container last
    assert any(c[:2] == ("docker", "run") for c in ex.calls)


def test_load_also_frees_a_container_on_another_card_that_holds_the_port(make_service):
    ex = executor_with({"ainode-other": "/dev/dri/card2 /dev/dri/renderD129 /dev/kfd "})
    svc, launcher = svc_and_launcher(make_service, ex)
    launcher.presets["other"] = launcher.presets["example-model"]               # another preset with the same port, on the other card
    result = launcher.load(launcher.plan("example-model", "0"))
    assert result["ready"] is True and result["stopped"] == ["ainode-other"]


def test_load_both_frees_everything(make_service):
    ex = executor_with({"ainode-a": "/dev/dri/renderD128 ", "ainode-b": "/dev/dri/renderD129 "})
    svc, launcher = svc_and_launcher(make_service, ex)
    assert sorted(launcher.load(launcher.plan("example-model", "both"))["stopped"]) == ["ainode-a", "ainode-b"]


def test_failed_docker_run_leaves_nothing_and_does_not_wait(make_service):
    probes = []
    ex = executor_with({}, run_ok=False)
    svc, launcher = svc_and_launcher(make_service, ex, health=lambda h, p: probes.append(1) or True)
    with pytest.raises(LaunchError, match="image not found"):
        launcher.load(launcher.plan("example-model", "0"))
    assert probes == []


def test_model_that_never_answers_is_removed_not_left_half_started(make_service):
    ex = executor_with({})
    svc, launcher = svc_and_launcher(make_service, ex, health=lambda h, p: False)
    with pytest.raises(LaunchError, match="(?s)was not ready.*loading tensors"):
        launcher.load(launcher.plan("example-model", "0"))
    assert ex.calls[-1] == ("docker", "rm", "-f", "ainode-example-model")


def test_only_one_load_at_a_time(make_service):
    svc, launcher = svc_and_launcher(make_service, executor_with({}))
    plan = launcher.plan("example-model", "0")
    assert launcher._lock.acquire(blocking=False)
    try:
        with pytest.raises(Busy):
            launcher.load(plan)
        with pytest.raises(Busy):
            launcher.stop("example-model")
    finally:
        launcher._lock.release()


def test_stop_and_logs(make_service):
    ex = executor_with({})
    svc, launcher = svc_and_launcher(make_service, ex)
    assert launcher.stop("example-model") == {"stopped": "ainode-example-model"}
    assert launcher.logs("example-model", 5)["log"] == "loading tensors..."
    with pytest.raises(BadRequest):
        launcher.stop("nope")


def test_containers_report_gpu_and_port(make_service):
    ex = executor_with({"ainode-example-model": "/dev/dri/card2 /dev/dri/renderD129 /dev/kfd "})
    c = svc_and_launcher(make_service, ex)[1].containers()
    assert [(x.name, x.preset, x.state, x.gpus, x.port) for x in c] == [("ainode-example-model", "example-model", "running", ("1",), 8084)]

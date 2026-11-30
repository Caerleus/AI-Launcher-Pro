"""A missing Docker image must be refused before anything is freed: a failed load must not cost a model that is running."""
import pytest

from ainode.launcher import ImageUnavailable
from ainode.service import ActionFailed, PermissionDenied

from conftest import FakeDocker, add_preset, add_profile, prepare_presets


def changed_something(ex):
    """True if the fake docker was asked to remove, start or list containers (anything that could change or depend on state)."""
    return [c for c in ex.calls if c[:2] in (("docker", "rm"), ("docker", "run"), ("docker", "stop"), ("docker", "ps"), ("docker", "kill"))]


def bystanders():
    return {"ainode-bystander-a": "/dev/dri/renderD128 ", "ainode-bystander-b": "/dev/dri/renderD129 "}


@pytest.fixture
def world(tmp_path):
    prepare_presets(tmp_path)                                   # example-model: image llama-cpp-rocm63:v2
    add_preset(tmp_path, "small-model", 8085)                   # image llama:test
    add_profile(tmp_path, "duo", [{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "1"}])
    return tmp_path


def test_unknown_image_is_refused_at_once_and_nothing_is_touched(world, make_service):
    ex = FakeDocker()
    ex.running, ex.images = bystanders(), {"some-other-image"}
    svc = make_service(ex)
    with pytest.raises(ActionFailed) as e:
        svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "t")
    assert "llama-cpp-rocm63:v2" in str(e.value) and "not available" in str(e.value) and "Nothing was changed" in str(e.value)
    assert changed_something(ex) == [] and ex.running == bystanders()                  # no docker rm at all, the model on GPU 0 is still there


def test_profile_with_one_missing_image_does_not_start_even_the_first_step(world, make_service):
    ex = FakeDocker()
    ex.running, ex.images = bystanders(), {"llama-cpp-rocm63:v2"}                      # step 1's image exists, step 2's (llama:test) does not
    svc = make_service(ex)
    with pytest.raises(ActionFailed) as e:
        svc.dispatch("profile_load_start", {"profile": "duo"}, "t")
    assert "llama:test" in str(e.value) and "llama-cpp-rocm63:v2" not in str(e.value) and "Nothing was changed" in str(e.value)
    assert changed_something(ex) == [] and ex.running == bystanders()                  # neither GPU was freed


def test_every_missing_image_of_a_profile_is_listed_together(world, make_service):
    ex = FakeDocker()
    ex.images = set()
    with pytest.raises(ActionFailed) as e:
        make_service(ex).dispatch("profile_load_start", {"profile": "duo"}, "t")
    assert "llama-cpp-rocm63:v2" in str(e.value) and "llama:test" in str(e.value)


def test_an_image_that_disappears_after_the_first_check_still_frees_nothing(world, make_service):
    """The load checks again under its own lock, right before freeing anything."""
    ex = FakeDocker()
    ex.running = bystanders()
    svc = make_service(ex)
    plan = svc.launcher.plan("example-model", "0")
    plans = [svc.launcher.plan(s.preset, s.gpu, s.context) for s in svc.profiles["duo"].steps]
    ex.images = set()                                                                  # removed in the meantime
    with pytest.raises(ImageUnavailable):
        svc.launcher.load(plan)
    with pytest.raises(ImageUnavailable):
        svc.launcher.load_many(plans)
    assert changed_something(ex) == [] and ex.running == bystanders()


def test_docker_that_cannot_be_asked_is_also_a_refusal(world, make_service):
    ex = FakeDocker()
    ex.image_error = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
    ex.running = bystanders()
    with pytest.raises(ActionFailed) as e:
        make_service(ex).dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "t")
    assert "could not check image" in str(e.value) and "Cannot connect" in str(e.value) and "Nothing was changed" in str(e.value)
    assert changed_something(ex) == [] and ex.running == bystanders()


def test_the_refusal_is_in_the_audit_log(world, make_service):
    ex = FakeDocker()
    ex.images = set()
    svc = make_service(ex)
    with pytest.raises(ActionFailed):
        svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "mcp")
    last = svc.audit.tail(1)[0]
    assert last["action"] == "preset_load_start" and last["ok"] is False and "not available" in last["error"]


def test_with_the_images_present_everything_loads_as_before(world, make_service):
    ex = FakeDocker()
    ex.images = {"llama-cpp-rocm63:v2", "llama:test"}
    svc = make_service(ex)
    started = svc.dispatch("profile_load_start", {"profile": "duo"}, "t")
    done = svc.dispatch("job_result", {"job_id": started["job_id"], "wait": 10}, "t")
    assert done["state"] == "done" and sorted(ex.running) == ["ainode-example-model", "ainode-small-model"]


def test_each_distinct_image_is_inspected_once_per_check(world, make_service):
    add_preset(world, "twin-model", 8086)                                              # same image as small-model
    add_profile(world, "same-image", [{"preset": "small-model", "gpu": "0"}, {"preset": "twin-model", "gpu": "1"}])
    ex = FakeDocker()
    svc = make_service(ex)
    started = svc.dispatch("profile_load_start", {"profile": "same-image"}, "t")
    svc.dispatch("job_result", {"job_id": started["job_id"], "wait": 10}, "t")
    inspects = [c for c in ex.calls if c[:3] == ("docker", "image", "inspect")]
    assert len(inspects) == 2 and {c[-1] for c in inspects} == {"llama:test"}                                    # the image is the last argument
    assert all(c[3:5] == ("--format", "{{.Id}}") for c in inspects)                                              # only the id is asked for           # once when asked, once under the load's lock


def test_read_only_mode_refuses_before_any_docker_call(world, make_service):
    ex = FakeDocker()
    svc = make_service(ex, mode="read_only")
    with pytest.raises(PermissionDenied):
        svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "t")
    assert ex.calls == []


def test_a_missing_model_file_is_still_refused_first(world, make_service):
    ex = FakeDocker()
    svc = make_service(ex)
    (world / "models" / "small-model.gguf").unlink()
    with pytest.raises(ActionFailed, match="model file"):
        svc.dispatch("preset_load_start", {"preset": "small-model", "gpu": "0"}, "t")
    assert not [c for c in ex.calls if c[:3] == ("docker", "image", "inspect")]        # the cheap file check came first

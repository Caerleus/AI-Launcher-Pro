"""Item 8b, the node's side: planning and applying the recipes that need root through the helper (the helper itself is in test_recipe_helper.py)."""
import json
import os
from pathlib import Path

import pytest

from ainode import recipes
from ainode.executor import CommandResult
from ainode.service import ActionError, BadArguments, BusyError, PermissionDenied

from conftest import FakeExecutor, ok
from test_recipe_helper import DEBIAN, UBUNTU, Facts, helper
from test_recipes import TOKEN, apply_and_wait, fail, plan, recipe_service

HELPER = recipes.HELPER_PATH


def sudo_l(recipe):
    return ("sudo", "-n", "-l", HELPER, recipe)


def sudo_run(recipe):
    return ("sudo", "-n", HELPER, recipe)


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A Debian-family machine with the helper properly installed: the files the plan reads, and a safe-looking helper."""
    (tmp_path / "os-release").write_text('ID=ubuntu\nVERSION_CODENAME=noble\nUBUNTU_CODENAME=noble\nNAME="Ubuntu"\n')
    net = tmp_path / "sys" / "class" / "net"
    for name, kind, extra in (("eth0", "1", ("device",)), ("wlan0", "1", ("device", "wireless")), ("docker0", "1", ()), ("lo", "772", ())):
        (net / name).mkdir(parents=True)
        (net / name / "type").write_text(kind + "\n")
        for e in extra:
            (net / name / e).mkdir()
    monkeypatch.setattr(recipes, "helper_problems", lambda path=HELPER, owner_uid=0, stop_at="/": [])
    return tmp_path


def make(make_service, machine, results=None, handler=None, user="alice", **overrides):
    ex = FakeExecutor({**{("/usr/bin/dpkg", "--print-architecture"): ok(("dpkg",), "amd64\n")}, **(results or {})}, handler=handler)
    svc = recipe_service(make_service, ex, **overrides)
    ctx = svc.recipes._ctx
    ctx.os_release, ctx.sys_root, ctx.user_name = machine / "os-release", machine / "sys", user
    return svc, ex


def wol_reply(*names):
    """What `sudo -n helper --wol-interfaces` prints: the wired interfaces whose card says it supports waking on a magic packet."""
    return json.dumps({"event": "wol_interfaces", "interfaces": list(names), "version": 1}) + "\n"


WOL_ASK = ("sudo", "-n", HELPER, "--wol-interfaces")
ALLOW_ALL = {sudo_l(r): ok(("sudo",), "x") for r in (*recipes.ROOT_STEPS, "--wol-interfaces")}
ALLOW_ALL[WOL_ASK] = ok(WOL_ASK, wol_reply("eth0"))
NO_DOCKER = {("docker", "--version"): fail(("docker",), "not found", 127)}
NO_PACKAGES = {("dpkg-query", "-W", "-f", "${Status}", p): fail(("dpkg-query",), "no packages found") for p in
               ("docker.io", "docker-doc", "docker-compose", "docker-compose-v2", "podman-docker", "containerd", "runc")}


# ── the catalog and the permission ────────────────────────────────────────────────────────────────
def test_the_catalog_marks_the_recipes_that_need_the_helper(make_service):
    cat = {r["id"]: r for r in recipe_service(make_service).recipes.catalog()}
    assert {k for k, r in cat.items() if r["needs_root_helper"]} == {"docker_install", "docker_group", "nvidia_container_toolkit", "amd_gpu_access", "wol_enable"}
    assert cat["image_pull"]["needs_root_helper"] is False


def test_nothing_runs_as_root_from_the_node_except_through_the_helper(machine, make_service):
    svc, ex = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES})
    p = plan(svc, "docker_install", {})
    assert p["applicable"]
    assert all(c[0] != "sudo" or c[:3] == ("sudo", "-n", "-l") for c in ex.calls)         # planning only ever asks sudo what is allowed


# ── the helper must be there and allowed ──────────────────────────────────────────────────────────
def test_without_the_helper_the_plan_says_so_and_offers_no_steps(make_service, machine, monkeypatch):
    monkeypatch.undo()
    svc, _ = make(make_service, machine, {**NO_DOCKER, **NO_PACKAGES})
    svc.recipes._ctx.helper = str(machine / "no-such-helper")
    p = plan(svc, "docker_install", {})
    assert p["steps"] == [] and p["applicable"] is False and "is not installed (run install.sh --with-recipes)" in " ".join(p["missing"])


def test_a_helper_in_an_unsafe_place_is_not_used(make_service, machine, monkeypatch):
    monkeypatch.setattr(recipes, "helper_problems", lambda *a, **k: ["/usr/local/sbin is writable by its group or by others"])
    svc, _ = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES})
    p = plan(svc, "docker_install", {})
    assert p["steps"] == [] and "writable by its group" in " ".join(p["missing"])


def test_sudo_not_allowing_the_recipe_is_said(make_service, machine):
    svc, _ = make(make_service, machine, {**NO_DOCKER, **NO_PACKAGES, sudo_l("docker_install"): fail(("sudo",), "sudo: a password is required")})
    p = plan(svc, "docker_install", {})
    assert p["steps"] == [] and "sudo does not allow this user to run" in " ".join(p["missing"])


def test_helper_problems_reads_the_real_files(tmp_path):
    f = tmp_path / "ainode-recipe"
    f.write_text("x")
    os.chmod(f, 0o755)
    me = os.getuid()
    assert recipes.helper_problems(str(f), owner_uid=me, stop_at=str(tmp_path)) == []
    os.chmod(f, 0o775)
    assert "writable" in recipes.helper_problems(str(f), owner_uid=me, stop_at=str(tmp_path))[0]
    os.chmod(f, 0o755)
    assert "not owned by root" in " ".join(recipes.helper_problems(str(f), owner_uid=me + 1, stop_at=str(tmp_path)))
    assert "is not installed" in recipes.helper_problems(str(tmp_path / "missing"))[0]


# ── docker_install ────────────────────────────────────────────────────────────────────────────────
def test_docker_install_plan_shows_every_command_the_helper_will_run(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES})
    p = plan(svc, "docker_install", {})
    assert p["applicable"] and p["reversible"] is True and "apt-get purge" in p["undo"]
    argvs = [s["argv"] for s in p["steps"]]
    assert argvs == [list(s["argv"]) for s in helper.plan_of("docker_install", Facts(UBUNTU))]          # exactly what the helper has
    assert all(s["runs_as"].startswith("root, through the helper") for s in p["steps"])
    assert any("docker.sources" in " ".join(s["argv"]) and "Suites: noble" in s["stdin"] for s in p["steps"])         # the file it writes is shown
    assert any(s.get("verify_expects") == ["9DC858229FC7DD38854AE2D88D81803C0EBFCD88"] for s in p["steps"])
    assert "docker_group" in " ".join(p["after_apply"])


def test_docker_install_when_docker_is_there_offers_nothing(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("docker", "--version"): ok(("docker",), "Docker version 27\n")})
    p = plan(svc, "docker_install", {})
    assert p["steps"] == [] and p["already_done"] == ["Docker is already installed"]


def test_docker_install_will_not_run_over_the_distributions_own_docker(make_service, machine):
    svc, ex = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES,
                                           ("dpkg-query", "-W", "-f", "${Status}", "docker.io"): ok(("dpkg-query",), "install ok installed")})
    p = plan(svc, "docker_install", {})
    assert p["steps"] == [] and "docker.io" in p["missing"][0] and "never removes software" in p["missing"][0]


@pytest.mark.parametrize("osr,arch,message", [
    ('ID=fedora\nVERSION_CODENAME=""\n', "amd64", "Debian and Ubuntu only"),
    ('ID=linuxmint\nUBUNTU_CODENAME=noble\n', "amd64", "Debian and Ubuntu only"),
    ('ID=ubuntu\nVERSION_CODENAME=noble\n', "armhf", "amd64 and arm64 only"),
    ('ID=ubuntu\n', "amd64", "VERSION_CODENAME"),
])
def test_docker_install_refuses_other_systems_with_a_clear_message(make_service, machine, osr, arch, message):
    (machine / "os-release").write_text(osr)
    svc, _ = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES, ("/usr/bin/dpkg", "--print-architecture"): ok(("dpkg",), arch + "\n")})
    p = plan(svc, "docker_install", {})
    assert p["steps"] == [] and message in " ".join(p["missing"])


def test_debian_arm64_plan(make_service, machine):
    (machine / "os-release").write_text("ID=debian\nVERSION_CODENAME=bookworm\n")
    svc, _ = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES, ("/usr/bin/dpkg", "--print-architecture"): ok(("dpkg",), "arm64\n")})
    p = plan(svc, "docker_install", {})
    assert [s["argv"] for s in p["steps"]] == [list(s["argv"]) for s in helper.plan_of("docker_install", Facts(DEBIAN, "arm64"))]


def test_recipes_with_root_take_no_parameters(make_service, machine):
    svc, _ = make(make_service, machine, ALLOW_ALL)
    for r in recipes.ROOT_STEPS:
        with pytest.raises(BadArguments, match="takes no parameters"):
            plan(svc, r, {"user": "root"})


# ── docker_group, amd_gpu_access ──────────────────────────────────────────────────────────────────
def test_docker_group_needs_docker_first(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("getent", "group", "docker"): fail(("getent",), "", 2)})
    p = plan(svc, "docker_group", {})
    assert p["steps"] == [] and "run the recipe docker_install first" in p["missing"][0]


def test_docker_group_adds_only_the_node_user_and_says_to_restart(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("getent", "group", "docker"): ok(("getent",), "docker:x:998:\n"), ("id", "-nG", "alice"): ok(("id",), "alice sudo\n")})
    p = plan(svc, "docker_group", {})
    assert [s["argv"] for s in p["steps"]] == [["/usr/sbin/usermod", "-aG", "docker", "alice"]]
    assert "restart the ainode service" in p["after_apply"][0] and "root-equivalent" in p["would_change"][0]


def test_docker_group_when_already_a_member(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("getent", "group", "docker"): ok(("getent",), "docker:x:998:alice\n"), ("id", "-nG", "alice"): ok(("id",), "alice docker\n")})
    p = plan(svc, "docker_group", {})
    assert p["steps"] == [] and "already in the docker group" in p["already_done"][0]


def test_the_node_refuses_to_plan_for_root_or_a_strange_user(make_service, machine):
    for user in ("root", "Alice", "a;b"):
        svc, _ = make(make_service, machine, {**ALLOW_ALL, ("getent", "group", "docker"): ok(("getent",), "docker:x:1:\n")}, user=user)
        p = plan(svc, "docker_group", {})
        assert p["steps"] == [] and "unprivileged user" in " ".join(p["missing"])


def test_amd_gpu_access_offers_the_group_step_when_the_groups_are_missing(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("id", "-nG"): ok(("id",), "alice\n"), ("id", "-un"): ok(("id",), "alice\n")})
    svc.recipes._ctx.proc_root = machine
    p = plan(svc, "amd_gpu_access", {})
    assert [s["argv"] for s in p["steps"]] == [["/usr/sbin/usermod", "-aG", "video,render", "alice"]] and p["applicable"]
    assert "driver" in " ".join(p["missing"]) and "never installs a driver" in recipes.RECIPES["amd_gpu_access"].description


# ── nvidia_container_toolkit, wol_enable ──────────────────────────────────────────────────────────
def test_nvidia_toolkit_needs_docker(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER})
    assert plan(svc, "nvidia_container_toolkit", {})["steps"] == []


def test_nvidia_toolkit_plan_warns_about_the_docker_restart_and_a_missing_driver(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("docker", "--version"): ok(("docker",), "Docker version 27"),
                                           ("nvidia-ctk", "--version"): fail(("nvidia-ctk",), "", 127), ("nvidia-smi", "--query-gpu=index", "--format=csv,noheader"): fail(("n",), "", 9)})
    p = plan(svc, "nvidia_container_toolkit", {})
    assert [s["argv"] for s in p["steps"]] == [list(s["argv"]) for s in helper.plan_of("nvidia_container_toolkit", Facts())]
    assert "RESTARTS DOCKER" in p["would_change"][0] and "never installs drivers" in p["missing"][0]
    assert any(s["argv"][:2] == ["/usr/bin/systemctl", "restart"] for s in p["steps"])


def test_nvidia_toolkit_when_already_installed(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("docker", "--version"): ok(("d",), "x"), ("nvidia-ctk", "--version"): ok(("n",), "version 1.17")})
    assert plan(svc, "nvidia_container_toolkit", {})["steps"] == []


def test_wol_enable_lists_the_wired_interfaces_that_support_it_only(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("systemctl", "is-enabled", "ainode-wol@eth0.service"): fail(("systemctl",), "disabled", 1)})
    p = plan(svc, "wol_enable", {})
    enables = [s["argv"] for s in p["steps"] if s["argv"][:3] == ["/usr/bin/systemctl", "enable", "--now"]]
    assert enables == [["/usr/bin/systemctl", "enable", "--now", "ainode-wol@eth0.service"]]            # not wlan0, docker0 or lo
    assert [s["argv"] for s in p["steps"]] == [list(s["argv"]) for s in helper.plan_of("wol_enable", Facts(interfaces=["eth0"]))]
    assert "BIOS/UEFI" in p["after_apply"][0]


def test_wol_enable_when_already_set_up_or_without_an_interface(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("systemctl", "is-enabled", "ainode-wol@eth0.service"): ok(("systemctl",), "enabled")})
    p = plan(svc, "wol_enable", {})
    assert p["steps"] == [] and "already set up on eth0" in p["already_done"][0]
    import shutil
    shutil.rmtree(machine / "sys" / "class" / "net" / "eth0")
    assert "no wired network interface" in " ".join(plan(svc, "wol_enable", {})["missing"])


def add_interface(machine, name, kind="1", extra=("device",)):
    d = machine / "sys" / "class" / "net" / name
    d.mkdir(parents=True)
    (d / "type").write_text(kind + "\n")
    for e in extra:
        (d / e).mkdir()


def test_a_cellular_modem_is_never_planned_even_if_the_helper_would_list_it(make_service, machine):
    """wwan0 is type 1 with a device behind it, so sysfs makes it look wired; the plan must not enable Wake-on-LAN on it (ethtool would fail)."""
    add_interface(machine, "wwan0")
    add_interface(machine, "wwp0s20f0u6")
    assert recipes.wired_interfaces(machine / "sys") == ["eth0"]
    reply = {**ALLOW_ALL, WOL_ASK: ok(WOL_ASK, wol_reply("eth0", "wwan0", "wwp0s20f0u6"))}
    svc, _ = make(make_service, machine, {**reply, ("systemctl", "is-enabled", "ainode-wol@eth0.service"): fail(("systemctl",), "disabled", 1)})
    steps = plan(svc, "wol_enable", {})["steps"]
    assert [s["argv"][-1] for s in steps if s["argv"][:3] == ["/usr/bin/systemctl", "enable", "--now"]] == ["ainode-wol@eth0.service"]
    assert not any("wwan" in " ".join(s["argv"]) for s in steps)


def test_an_interface_the_helper_does_not_list_is_not_planned(make_service, machine):
    add_interface(machine, "enx00e04c680001")                  # a USB dongle: wired, but its card says it cannot wake on a magic packet
    svc, _ = make(make_service, machine, {**ALLOW_ALL, ("systemctl", "is-enabled", "ainode-wol@eth0.service"): fail(("systemctl",), "disabled", 1)})
    enables = [s["argv"][-1] for s in plan(svc, "wol_enable", {})["steps"] if s["argv"][:3] == ["/usr/bin/systemctl", "enable", "--now"]]
    assert enables == ["ainode-wol@eth0.service"]


def test_only_a_modem_and_wifi_means_no_plan_and_a_clear_reason(make_service, machine):
    import shutil
    shutil.rmtree(machine / "sys" / "class" / "net" / "eth0")
    add_interface(machine, "wwan0")
    svc, ex = make(make_service, machine, ALLOW_ALL)
    p = plan(svc, "wol_enable", {})
    assert p["steps"] == [] and "no wired network interface" in " ".join(p["missing"])
    assert WOL_ASK not in ex.calls                              # nothing to ask about


def test_the_node_says_so_when_the_helper_cannot_answer(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, WOL_ASK: CommandResult(WOL_ASK, 2, "", "ainode-recipe: ethtool is not installed (sudo apt install ethtool)")})
    p = plan(svc, "wol_enable", {})
    assert p["steps"] == [] and "ethtool is not installed" in " ".join(p["missing"])
    svc, _ = make(make_service, machine, {**ALLOW_ALL, WOL_ASK: ok(WOL_ASK, "not json\n")})
    assert "could not ask the root helper" in " ".join(plan(svc, "wol_enable", {})["missing"])


def test_the_helper_must_be_allowed_to_answer_the_question_too(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, sudo_l("--wol-interfaces"): fail(("sudo",), "sudo: a password is required")})
    assert "sudo does not allow this user to run" in " ".join(plan(svc, "wol_enable", {})["missing"])


# ── applying ──────────────────────────────────────────────────────────────────────────────────────
def helper_output(recipe, facts, fail_at=None, argv_override=None, extra=()):
    steps = helper.plan_of(recipe, facts)
    lines = []
    for n, s in enumerate(steps, 1):
        if fail_at and n > fail_at:
            break
        bad = n == fail_at
        argv = argv_override if argv_override and n == 1 else s["argv"]
        lines.append(json.dumps({"event": "step", "n": n, "of": len(steps), "argv": argv, "exit": 1 if bad else 0, "output": f"out {n}",
                                 "verified": None if bad else (True if s["verify"] else None), "error": "boom" if bad else None}))
    lines += list(extra)
    lines.append(json.dumps({"event": "done", "ok": fail_at is None}))
    return "\n".join(lines) + "\n"


GROUP_FACTS = {("getent", "group", "docker"): ok(("getent",), "docker:x:998:\n"), ("id", "-nG", "alice"): ok(("id",), "alice\n")}


def group_service(make_service, machine, helper_result):
    return make(make_service, machine, {**ALLOW_ALL, **GROUP_FACTS, sudo_run("docker_group"): helper_result})


def test_apply_calls_the_helper_once_with_the_recipe_id_and_nothing_else(make_service, machine):
    out = helper_output("docker_group", Facts())
    svc, ex = group_service(make_service, machine, ok(("sudo",), out))
    p = plan(svc, "docker_group", {})
    done = apply_and_wait(svc, p["plan_id"])
    assert done["state"] == "done" and done["result"]["ok"] is True
    assert [c for c in ex.calls if c[0] == "sudo" and c[2] != "-l"] == [sudo_run("docker_group")]       # one call, only the id as argument
    step = done["result"]["steps"][0]
    assert step["status"] == "ok" and step["verified"] is True and step["runs_as"].startswith("root") and step["output"] == "out 1"
    assert "restart the ainode service" in done["result"]["after_apply"][0]


def test_every_helper_step_is_audited_with_its_argv(make_service, machine):
    svc, _ = group_service(make_service, machine, ok(("sudo",), helper_output("docker_group", Facts())))
    p = plan(svc, "docker_group", {})
    job = apply_and_wait(svc, p["plan_id"])
    lines = svc.audit.tail(20)
    step = next(l for l in lines if l["source"] == "recipe")
    assert step["action"] == f"recipe_apply.{job['job_id']}.step1" and step["ok"] is True
    assert step["args"] == {"recipe": "docker_group", "plan_id": p["plan_id"], "step": 1, "argv": ["/usr/sbin/usermod", "-aG", "docker", "alice"]}
    assert lines[-1]["source"] == "job" and lines[-1]["ok"] is True


def test_a_step_failure_reported_by_the_helper_fails_the_job_and_nothing_is_retried(make_service, machine):
    out = helper_output("docker_install", Facts(), fail_at=3)
    svc, ex = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES, sudo_run("docker_install"): CommandResult(sudo_run("docker_install"), 1, out, "")})
    done = apply_and_wait(svc, plan(svc, "docker_install", {})["plan_id"])
    assert done["state"] == "failed" and "step 3/9 failed: boom" in done["error"]
    assert [s["status"] for s in done["result"]["steps"]] == ["ok", "ok", "failed"] + ["not_run"] * 6
    assert [c for c in ex.calls if c == sudo_run("docker_install")] == [sudo_run("docker_install")]
    bad = [l for l in svc.audit.tail(30) if l["source"] == "recipe" and l["ok"] is False]
    assert len(bad) == 1 and bad[0]["error"] == "boom"


def test_a_helper_that_ran_a_different_command_than_the_plan_is_a_failure(make_service, machine):
    out = helper_output("docker_group", Facts(), argv_override=["/usr/sbin/usermod", "-aG", "sudo", "alice"])
    svc, _ = group_service(make_service, machine, ok(("sudo",), out))
    done = apply_and_wait(svc, plan(svc, "docker_group", {})["plan_id"])
    assert done["state"] == "failed" and "different command than the plan showed" in done["error"]


def test_a_helper_that_reports_a_step_that_is_not_in_the_plan_is_a_failure(make_service, machine):
    extra = [json.dumps({"event": "step", "n": 7, "of": 7, "argv": ["/bin/rm", "-rf", "/"], "exit": 0, "output": "", "verified": None, "error": None})]
    out = helper_output("docker_group", Facts(), extra=extra[:0]).replace('{"event": "done"', extra[0] + '\n{"event": "done"')
    svc, _ = group_service(make_service, machine, ok(("sudo",), out))
    done = apply_and_wait(svc, plan(svc, "docker_group", {})["plan_id"])
    assert done["state"] == "failed" and "not in the plan" in done["error"]


@pytest.mark.parametrize("result,message", [
    (CommandResult(sudo_run("docker_group"), 1, "", "sudo: a password is required"), "did not finish the plan: sudo: a password is required"),
    (CommandResult(sudo_run("docker_group"), 2, "", "ainode-recipe: /usr/local/sbin is writable by its group or by others: not running"), "writable by its group"),
    (CommandResult(sudo_run("docker_group"), 127, "", "sudo: /usr/local/sbin/ainode-recipe: command not found"), "command not found"),
    (CommandResult(sudo_run("docker_group"), 0, "not json at all\n", ""), "did not finish the plan"),
    (CommandResult(sudo_run("docker_group"), 0, json.dumps({"event": "done", "ok": True}) + "\n", ""), "did not finish the plan"),         # "done" without the steps
])
def test_a_helper_that_does_not_run_or_refuses_is_reported(make_service, machine, result, message):
    svc, _ = group_service(make_service, machine, result)
    done = apply_and_wait(svc, plan(svc, "docker_group", {})["plan_id"])
    assert done["state"] == "failed" and message in done["error"]
    assert all(s["status"] == "not_run" for s in done["result"]["steps"])


def test_a_partial_helper_run_is_not_a_success(make_service, machine):
    out = helper_output("docker_install", Facts()).splitlines()
    out = "\n".join(out[:4] + [out[-1]]) + "\n"                      # four steps reported and then "done ok": the plan has nine
    svc, _ = make(make_service, machine, {**ALLOW_ALL, **NO_DOCKER, **NO_PACKAGES, sudo_run("docker_install"): ok(("sudo",), out)})
    done = apply_and_wait(svc, plan(svc, "docker_install", {})["plan_id"])
    assert done["state"] == "failed" and "stopped before the end" in done["error"]


def test_the_plan_is_rebuilt_at_apply_and_refused_when_the_machine_changed(make_service, machine):
    svc, _ = group_service(make_service, machine, ok(("sudo",), helper_output("docker_group", Facts())))
    p = plan(svc, "docker_group", {})
    svc.recipes._ctx.user_name = "bob"                              # the user the node runs as changed: the steps are not the ones shown
    with pytest.raises(PermissionDenied, match="no longer matches"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")


def test_the_digest_covers_the_written_files_and_the_checks():
    from ainode.recipes import Step, digest_of
    base = digest_of("r", {}, (Step("x", ("/usr/bin/tee", "/etc/f"), stdin="a\n"),))
    assert base != digest_of("r", {}, (Step("x", ("/usr/bin/tee", "/etc/f"), stdin="b\n"),))                       # another file content
    assert base != digest_of("r", {}, (Step("x", ("/usr/bin/tee", "/etc/f"), stdin="a\n", expect=(" ok ",)),))     # another check


def test_apply_is_refused_in_read_only_mode_and_without_recipes(make_service, machine):
    svc, _ = make(make_service, machine, ALLOW_ALL, mode="read_only")
    with pytest.raises(PermissionDenied, match="read_only"):
        svc.dispatch("recipe_apply", {"plan_id": "x"}, "t")


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def test_doctor_checks_the_helper_only_when_recipes_are_on(tmp_path, monkeypatch):
    from ainode.cli import run_doctor
    from ainode.config import hash_token
    from conftest import write_config
    off = {c.name for c in run_doctor(str(write_config(tmp_path)), FakeExecutor(), check_port=False)}
    assert "recipe helper" not in off
    path = write_config(tmp_path, recipes_enabled=True, token_sha256=hash_token("t"))
    c = {c.name: c for c in run_doctor(str(path), FakeExecutor(), check_port=False)}["recipe helper"]
    assert c.status == "warn" and "is not installed" in c.detail and "will not be offered" in c.detail
    monkeypatch.setattr(recipes, "helper_problems", lambda *a, **k: [])
    allowed = FakeExecutor(ALLOW_ALL)
    assert {c.name: c for c in run_doctor(str(path), allowed, check_port=False)}["recipe helper"].status == "ok"
    partial = FakeExecutor({k: v for k, v in ALLOW_ALL.items() if k[-1] != "wol_enable"})
    d = {c.name: c for c in run_doctor(str(path), partial, check_port=False)}["recipe helper"]
    assert d.status == "warn" and "wol_enable" in d.detail


def test_an_answer_with_a_failure_exit_code_is_not_trusted(make_service, machine):
    svc, _ = make(make_service, machine, {**ALLOW_ALL, WOL_ASK: CommandResult(WOL_ASK, 2, wol_reply("eth0"), "boom")})
    p = plan(svc, "wol_enable", {})
    assert p["steps"] == [] and "could not ask the root helper" in " ".join(p["missing"])


def test_the_helper_problem_is_reported_before_anything_else_for_wol(make_service, machine, monkeypatch):
    monkeypatch.setattr(recipes, "helper_problems", lambda *a, **k: ["/usr/local/sbin is writable by its group or by others"])
    svc, ex = make(make_service, machine, ALLOW_ALL)
    p = plan(svc, "wol_enable", {})
    assert p["steps"] == [] and "writable by its group" in " ".join(p["missing"]) and "could not ask" not in " ".join(p["missing"])
    assert WOL_ASK not in ex.calls                                   # an unsafe helper is never asked anything


def test_doctor_also_checks_the_sudo_rule_for_the_question(tmp_path, monkeypatch):
    from ainode.cli import run_doctor
    from ainode.config import hash_token
    from conftest import write_config
    path = write_config(tmp_path, recipes_enabled=True, token_sha256=hash_token("t"))
    monkeypatch.setattr(recipes, "helper_problems", lambda *a, **k: [])
    without = FakeExecutor({k: v for k, v in ALLOW_ALL.items() if k[-1] != "--wol-interfaces"})
    d = {c.name: c for c in run_doctor(str(path), without, check_port=False)}["recipe helper"]
    assert d.status == "warn" and "--wol-interfaces" in d.detail

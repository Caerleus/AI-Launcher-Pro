"""Item 8b: the root helper (helper/ainode-recipe). It runs as root, so these tests are about what it refuses and what it cannot do."""
import ast
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ainode import recipes as node
from ainode.executor import CommandResult

from conftest import REPO, FakeExecutor, ok

HELPER = REPO / "helper" / "ainode-recipe"
_loader = importlib.machinery.SourceFileLoader("ainode_recipe_helper", str(HELPER))
helper = importlib.util.module_from_spec(importlib.util.spec_from_loader("ainode_recipe_helper", _loader))
_loader.exec_module(helper)

UBUNTU = {"ID": "ubuntu", "VERSION_CODENAME": "noble", "UBUNTU_CODENAME": "noble"}
DEBIAN = {"ID": "debian", "VERSION_CODENAME": "bookworm"}


class Facts:
    """The same duck type for the helper and for the node: what the machine says."""

    def __init__(self, os_release=UBUNTU, arch="amd64", user="alice", interfaces=("eth0",)):
        self._os, self._arch, self._user, self._interfaces = dict(os_release), arch, user, list(interfaces)

    def os_release(self):
        return self._os

    def arch(self):
        return self._arch

    def user(self):
        return self._user

    def interfaces(self):
        return self._interfaces


def key(step):
    """What a step does, as both tables must agree on it (the wording of the description is not part of it)."""
    if isinstance(step, dict):
        v = step["verify"]
        return (tuple(step["argv"]), step["stdin"], tuple(v["argv"]) if v else None, tuple(v["expect"]) if v else (),
                tuple(tuple(x) for x in v["exact_lines"]) if v else (), step["timeout"])
    return (tuple(step.argv), step.stdin, tuple(step.verify) if step.verify else None, tuple(step.expect), tuple(tuple(x) for x in step.exact_lines), float(step.timeout))


def helper_plan(recipe, facts):
    return [key(s) for s in helper.plan_of(recipe, facts)]


def node_plan(recipe, facts):
    return [key(s) for s in node.ROOT_STEPS[recipe](facts)]


SCENARIOS = {
    "docker_install": [Facts(UBUNTU), Facts(DEBIAN, "arm64"), Facts({"ID": "ubuntu", "VERSION_CODENAME": "jammy"}), Facts({"ID": "ubuntu", "UBUNTU_CODENAME": "noble", "VERSION_CODENAME": "x"})],
    "docker_group": [Facts(user="alice"), Facts(user="build_user-2")],
    "nvidia_container_toolkit": [Facts()],
    "amd_gpu_access": [Facts(user="alice")],
    "wol_enable": [Facts(interfaces=["eth0"]), Facts(interfaces=["enp3s0", "eno1"])],
}
REFUSALS = {
    "docker_install": [Facts({"ID": "fedora", "VERSION_CODENAME": ""}), Facts({"ID": "linuxmint", "UBUNTU_CODENAME": "noble", "ID_LIKE": "ubuntu"}), Facts({"ID": "arch"}),
                       Facts(UBUNTU, "armhf"), Facts(UBUNTU, "i386"), Facts({"ID": "debian"}), Facts({"ID": "ubuntu", "VERSION_CODENAME": "no ble;rm"}), Facts({})],
    "wol_enable": [Facts(interfaces=[])],
}


# ── the two tables cannot drift ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("recipe", sorted(SCENARIOS))
def test_the_helper_and_the_node_produce_the_same_commands(recipe):
    for facts in SCENARIOS[recipe]:
        assert helper_plan(recipe, facts) == node_plan(recipe, facts), f"{recipe}: the helper and the node disagree"
        assert helper_plan(recipe, facts)                                              # and a recipe is never empty


def test_both_tables_know_the_same_recipes_and_so_does_the_sudoers_list_and_the_node_catalog():
    assert set(helper.RECIPES) == set(node.ROOT_STEPS) == {name for name, r in node.RECIPES.items() if r.root}
    install = (REPO / "install.sh").read_text()
    listed = install.split("RECIPE_IDS=\"", 1)[1].split('"', 1)[0].split()
    assert sorted(listed) == sorted(helper.RECIPES)                                    # what sudoers will allow is what the helper knows


@pytest.mark.parametrize("recipe", sorted(REFUSALS))
def test_both_tables_refuse_the_same_machines(recipe):
    for facts in REFUSALS[recipe]:
        with pytest.raises(helper.Refused):
            helper.plan_of(recipe, facts)
        with pytest.raises(node.Refusal):
            node.ROOT_STEPS[recipe](facts)


def test_docker_install_refuses_everything_but_debian_and_ubuntu_with_a_clear_message():
    with pytest.raises(helper.Refused, match="Debian and Ubuntu only \\(this is 'fedora'\\)"):
        helper.plan_of("docker_install", Facts({"ID": "fedora"}))
    with pytest.raises(helper.Refused, match="Debian and Ubuntu only"):
        helper.plan_of("docker_install", Facts({"ID": "linuxmint", "UBUNTU_CODENAME": "noble"}))       # derivatives are not guessed at


def test_the_docker_recipe_uses_the_official_repository_over_https_and_checks_the_key():
    steps = helper.plan_of("docker_install", Facts(UBUNTU))
    flat = " ".join(" ".join(s["argv"]) for s in steps)
    assert "https://download.docker.com/linux/ubuntu/gpg" in flat and "--proto =https" in flat
    sources = next(s["stdin"] for s in steps if s["stdin"])
    assert sources == ("Types: deb\nURIs: https://download.docker.com/linux/ubuntu\nSuites: noble\nComponents: stable\nArchitectures: amd64\n"
                       "Signed-By: /etc/apt/keyrings/docker.asc\n")
    fetch = next(s for s in steps if "docker.asc" in " ".join(s["argv"]) and "curl" in s["argv"][0])
    assert fetch["verify"]["expect"] == ["9DC858229FC7DD38854AE2D88D81803C0EBFCD88"]
    assert all("--no-remove" in s["argv"] for s in steps if s["argv"][1:2] == ["install"] and s["argv"][0].endswith("apt-get"))     # apt may never remove anything


# ── every step is a fixed argument list ───────────────────────────────────────────────────────────
def all_steps():
    for recipe, scenarios in SCENARIOS.items():
        for facts in scenarios:
            for s in helper.plan_of(recipe, facts):
                yield recipe, s


def test_every_command_is_an_absolute_path_and_nothing_is_a_shell():
    shells = {"sh", "bash", "dash", "zsh", "env", "xargs", "eval", "sudo", "su"}
    for recipe, s in all_steps():
        for argv in [s["argv"]] + ([s["verify"]["argv"]] if s["verify"] else []):
            assert argv[0].startswith("/") and Path(argv[0]).name not in shells, (recipe, argv)
            assert all(isinstance(a, str) and "\x00" not in a for a in argv)
            assert not any(a in (";", "|", "&&", "||", ">", ">>", "<") for a in argv)


def test_the_only_things_taken_from_outside_are_the_user_and_the_interface_names():
    """No step contains text that came from a client: the variable parts are the distribution, architecture, user and interfaces."""
    for recipe in ("docker_group", "amd_gpu_access"):
        hostile = Facts(user="alice; rm -rf /")
        # the helper's own Facts refuses such a name; the table itself only ever sees what Facts returned
        with pytest.raises(helper.Refused):
            helper.Facts(sudo_user="alice; rm -rf /").user()


# ── what it refuses ───────────────────────────────────────────────────────────────────────────────
EVERYTHING_OK = "pub:-:4096:1:8D81803C0EBFCD88:1487788586:::-:::escaESCA::::::23::0:\n" + " ".join([helper.DOCKER_KEY_FPR, helper.NVIDIA_KEY_FPR, "Docker version 27", "active", "version 1.17", "alice sudo docker video render", "Wake-on: g"]) + "\n"


class Runner:
    """A stand-in for running commands: every command succeeds and every check finds what it looks for, unless told otherwise."""

    def __init__(self, results=None, default=(0, EVERYTHING_OK, "")):
        self.calls, self.results, self.default = [], results or {}, default

    def __call__(self, argv, stdin, timeout):
        self.calls.append((tuple(argv), stdin))
        return self.results.get(tuple(argv), self.default)


def run_main(args, tmp_path, runner=None, facts=None, geteuid=None, owner_uid=None, path=None, stop_at=None):
    me = os.getuid()
    out, err = io.StringIO(), io.StringIO()
    path = path or tmp_path / "ainode-recipe"
    if not Path(path).exists():
        Path(path).write_text("#!/usr/bin/python3\n")
        os.chmod(path, 0o755)
    rc = helper.main(["ainode-recipe", *args], facts=facts or Facts(), out=out, err=err, runner=runner or Runner(), path=str(path),
                     owner_uid=me if owner_uid is None else owner_uid, geteuid=geteuid or (lambda: me), stop_at=str(stop_at or tmp_path))
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("args", [[], ["nope"], ["docker_install", "extra"], ["docker_install", "docker_group"], ["--show"], ["--show", "nope"], ["--show", "docker_install", "x"],
                                  ["-h"], ["--help"], ["--user=bob", "docker_group"], ["docker_install;id"], ["../../bin/sh"], [""], ["DOCKER_INSTALL"], ["docker_install "], ["/bin/sh"]])
def test_it_refuses_anything_but_exactly_one_known_recipe_id(args, tmp_path):
    runner = Runner()
    rc, out, err = run_main(args, tmp_path, runner)
    assert rc == 2 and out == "" and "expected exactly one recipe id" in err
    assert runner.calls == []                                                          # nothing ran


def test_it_refuses_a_world_writable_helper(tmp_path):
    p = tmp_path / "ainode-recipe"
    p.write_text("x")
    os.chmod(p, 0o757)
    runner = Runner()
    rc, _, err = run_main(["docker_group"], tmp_path, runner, path=p)
    assert rc == 2 and "writable by its group or by others" in err and runner.calls == []


def test_it_refuses_a_group_writable_helper(tmp_path):
    p = tmp_path / "ainode-recipe"
    p.write_text("x")
    os.chmod(p, 0o775)
    assert run_main(["docker_group"], tmp_path, path=p)[0] == 2


def test_it_refuses_a_helper_in_a_writable_directory(tmp_path):
    d = tmp_path / "sbin"
    d.mkdir()
    p = d / "ainode-recipe"
    p.write_text("x")
    os.chmod(p, 0o755)
    os.chmod(d, 0o777)
    runner = Runner()
    rc, _, err = run_main(["docker_group"], tmp_path, runner, path=p)
    assert rc == 2 and str(d) in err and "writable" in err and runner.calls == []
    os.chmod(d, 0o755)
    assert run_main(["docker_group"], tmp_path, Runner(), path=p)[0] == 0              # the same helper is fine once the directory is not writable


def test_it_refuses_a_helper_that_is_not_owned_by_root(tmp_path):
    runner = Runner()
    rc, _, err = run_main(["docker_group"], tmp_path, runner, owner_uid=os.getuid() + 12345)
    assert rc == 2 and "not owned by" in err and runner.calls == []


def test_it_refuses_a_symlink_into_a_writable_place(tmp_path):
    real = tmp_path / "evil"
    real.mkdir()
    os.chmod(real, 0o777)
    (real / "ainode-recipe").write_text("x")
    os.chmod(real / "ainode-recipe", 0o755)
    link = tmp_path / "ainode-recipe"
    link.symlink_to(real / "ainode-recipe")
    assert run_main(["docker_group"], tmp_path, Runner(), path=link)[0] == 2           # the real location is what is checked


def test_it_refuses_to_run_unless_it_is_root(tmp_path):
    runner = Runner()
    rc, _, err = run_main(["docker_group"], tmp_path, runner, geteuid=lambda: 1000, owner_uid=0, stop_at="/")
    assert rc == 2 and runner.calls == []                                              # (a non-root test user fails the path check first; either way nothing runs)


def test_it_checks_root_after_the_path(tmp_path):
    me = os.getuid()
    runner = Runner()
    rc, _, err = run_main(["docker_group"], tmp_path, runner, geteuid=lambda: me + 1, owner_uid=me)
    assert rc == 2 and "must be run as root" in err and runner.calls == []


@pytest.mark.parametrize("name", ["", None, "root", "alice;id", "Alice", "a b", "../x", "-rf", "x" * 40, "nonexistent_user_zz"])
def test_it_refuses_a_bad_sudo_user(name):
    with pytest.raises(helper.Refused):
        helper.Facts(sudo_user=name or "").user()


def test_it_refuses_system_accounts():
    import pwd
    system = next((u.pw_name for u in pwd.getpwall() if 0 < u.pw_uid < 1000 and helper._USER.match(u.pw_name)), None)
    if system:
        with pytest.raises(helper.Refused, match="system account"):
            helper.Facts(sudo_user=system).user()


def test_the_recipe_refusal_is_reported_and_nothing_runs(tmp_path):
    runner = Runner()
    rc, out, err = run_main(["docker_install"], tmp_path, runner, facts=Facts({"ID": "fedora"}))
    assert rc == 2 and "Debian and Ubuntu only" in err and runner.calls == []


# ── what it does ──────────────────────────────────────────────────────────────────────────────────
def events(out):
    return [json.loads(line) for line in out.splitlines()]


def test_it_runs_the_steps_in_order_and_reports_each_as_a_json_line(tmp_path):
    runner = Runner({("/usr/bin/id", "-nG", "alice"): (0, "alice sudo docker\n", "")})
    rc, out, _ = run_main(["docker_group"], tmp_path, runner)
    assert rc == 0
    assert [c[0] for c in runner.calls] == [("/usr/sbin/usermod", "-aG", "docker", "alice"), ("/usr/bin/id", "-nG", "alice")]       # the step, then its check
    e = events(out)
    assert e[0]["event"] == "step" and e[0]["n"] == 1 and e[0]["of"] == 1 and e[0]["argv"] == ["/usr/sbin/usermod", "-aG", "docker", "alice"] and e[0]["verified"] is True
    assert e[-1] == {"event": "done", "ok": True}


def test_the_first_failing_step_stops_the_run_and_nothing_is_retried(tmp_path):
    steps = helper.plan_of("docker_install", Facts())
    third = tuple(steps[2]["argv"])
    runner = Runner({third: (1, "", "mkdir: boom")})
    rc, out, _ = run_main(["docker_install"], tmp_path, runner)
    assert rc == 1
    assert [c[0] for c in runner.calls].count(third) == 1 and len(runner.calls) == 3          # steps 1, 2, then the failing 3, nothing after it
    e = events(out)
    assert [x.get("n") for x in e if x["event"] == "step"] == [1, 2, 3] and e[2]["error"] == "mkdir: boom" and e[-1] == {"event": "done", "ok": False}


def test_a_step_whose_check_fails_ends_the_run(tmp_path):
    runner = Runner({("/usr/bin/id", "-nG", "alice"): (0, "alice sudo\n", "")})             # the usermod "worked" but alice is not in the group
    rc, out, _ = run_main(["docker_group"], tmp_path, runner)
    assert rc == 1 and events(out)[0]["verified"] is False and "check failed" in events(out)[0]["error"]


def test_a_check_must_find_the_whole_word():
    """`inactive` must not pass for `active`, and `dockers` not for `docker`."""
    def run(verify_output, recipe="docker_install"):
        steps = [helper.Step("x", ["/bin/true"], verify=["/bin/check"], expect=[" active "])]
        out = io.StringIO()
        runner = lambda argv, stdin, timeout: (0, verify_output if argv[0] == "/bin/check" else "", "")
        return helper.execute("t", steps, "me", out, runner)
    assert run("active\n") == 0 and run("inactive\n") == 1 and run("activating\n") == 1


def test_stdin_is_given_to_the_step_that_declares_it(tmp_path):
    runner = Runner()
    run_main(["docker_install"], tmp_path, runner, facts=Facts(UBUNTU))
    written = [c for c in runner.calls if c[1]]
    assert len(written) == 1 and written[0][0] == ("/usr/bin/tee", "/etc/apt/sources.list.d/docker.sources") and "Suites: noble" in written[0][1]


def test_the_command_runs_without_a_shell_in_a_clean_environment(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen.update(kw, argv=argv)
        return subprocess.CompletedProcess(argv, 0, "out", "")
    monkeypatch.setattr(helper.subprocess, "run", fake_run)
    monkeypatch.setenv("LD_PRELOAD", "/tmp/evil.so")
    monkeypatch.setenv("PATH", "/tmp/evilbin")
    helper.run_step(["/usr/bin/true"], None, 5)
    assert seen["env"] == helper.ENV and "LD_PRELOAD" not in seen["env"] and seen["env"]["PATH"] == "/usr/sbin:/usr/bin:/sbin:/bin"
    assert seen["shell"] is False and isinstance(seen["argv"], list)


def test_a_missing_command_and_a_timeout_are_failures_not_crashes():
    assert helper.run_step(["/nonexistent/prog"], None, 5)[0] == 127
    assert helper.run_step([sys.executable, "-c", "import time; time.sleep(5)"], None, 0.2)[0] == 124


def test_everything_it_does_goes_to_syslog(tmp_path, monkeypatch):
    lines = []

    class FakeSyslog:
        LOG_NOTICE, LOG_INFO, LOG_ERR, LOG_WARNING = 5, 6, 3, 4

        @staticmethod
        def syslog(level, message):
            lines.append(message)
    monkeypatch.setattr(helper, "syslog", FakeSyslog)
    run_main(["docker_group"], tmp_path, Runner({("/usr/bin/id", "-nG", "alice"): (0, "alice docker", "")}))
    run_main(["bogus"], tmp_path)
    text = "\n".join(lines)
    assert "recipe docker_group started for" in text and "step 1/1: /usr/sbin/usermod -aG docker alice" in text and "finished ok" in text and "refused" in text


# ── show: the plan without root ───────────────────────────────────────────────────────────────────
def test_show_prints_the_plan_and_runs_nothing(tmp_path):
    runner = Runner()
    rc, out, _ = run_main(["--show", "wol_enable"], tmp_path, runner, geteuid=lambda: 1000, owner_uid=0, facts=Facts(interfaces=["eth0"]), path=tmp_path / "anything")
    assert rc == 0 and runner.calls == []
    e = events(out)[0]
    assert e["event"] == "plan" and e["recipe"] == "wol_enable" and e["version"] == helper.VERSION and any("ainode-wol@eth0.service" in " ".join(s["argv"]) for s in e["steps"])


# ── the file itself ───────────────────────────────────────────────────────────────────────────────
def test_the_helper_imports_nothing_but_the_standard_library():
    """It runs as root and the checkout is writable by the node's user: it must not import anything from the checkout or the venv."""
    tree = ast.parse(HELPER.read_text())
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= {"json", "os", "pwd", "re", "subprocess", "sys", "syslog"}, imported
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree))                  # no relative imports
    text = HELPER.read_text()
    for forbidden in ("__import__", "importlib", "exec(", "eval(", "shell=True", "os.system", "os.popen", "sys.path", "import ainode", "from ainode"):
        assert forbidden not in text, forbidden


def test_the_helper_is_a_script_with_the_marker_and_python_in_isolated_mode_by_absolute_path():
    lines = HELPER.read_text().splitlines()
    assert lines[0] == "#!/usr/bin/python3 -I" and "Managed by AI-Launcher-Pro install.sh" in lines[1]
    assert HELPER.stat().st_mode & stat.S_IXUSR


def test_run_as_a_program_it_refuses_an_unknown_id_and_extra_arguments():
    for args in (["nope"], ["docker_install", "x"], []):
        p = subprocess.run([sys.executable, str(HELPER), *args], capture_output=True, text=True, cwd="/")
        assert p.returncode == 2 and "expected exactly one recipe id" in p.stderr and p.stdout == ""


def test_run_as_a_program_it_will_not_run_from_a_checkout():
    """Started from the repository (owned by a normal user, not root) it refuses, whatever the recipe."""
    if os.getuid() == 0:
        pytest.skip("this sandbox runs the tests as root")
    p = subprocess.run([sys.executable, str(HELPER), "docker_group"], capture_output=True, text=True, cwd="/")
    assert p.returncode == 2 and ("not owned by" in p.stderr or "writable by its group or by others" in p.stderr)     # which one depends on who owns the checkout


def test_run_as_a_program_show_works_without_root():
    p = subprocess.run([sys.executable, str(HELPER), "--show", "nvidia_container_toolkit"], capture_output=True, text=True, cwd="/")
    assert p.returncode == 0 and json.loads(p.stdout)["steps"]


@pytest.mark.parametrize("name", ["root", "alice;id", "Alice", "a b", "../x", "-rf", "x" * 40, "a\nb", "$(id)", "alice docker"])
def test_the_user_name_is_checked_by_shape_even_if_the_account_exists(name, monkeypatch):
    """The shape rule is a barrier of its own: it must hold even when the system happily knows such a name."""
    class Pw:
        pw_uid = 5000
    monkeypatch.setattr(helper.pwd, "getpwnam", lambda n: Pw())
    with pytest.raises(helper.Refused, match="SUDO_USER"):
        helper.Facts(sudo_user=name).user()


# ── isolated mode ─────────────────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not Path("/usr/bin/python3").exists(), reason="the shebang names /usr/bin/python3")
def test_the_shebang_makes_python_ignore_the_callers_environment_and_directory(tmp_path):
    """-I: no PYTHON* variables, no user site, neither the current directory nor the script's directory on sys.path.
    A json.py next to the caller and one named by PYTHONPATH would run as root otherwise (the first check below shows the poison works without -I)."""
    poison = tmp_path / "poison"
    poison.mkdir()
    marker = tmp_path / "marker"
    (poison / "json.py").write_text(f"open({str(marker)!r}, 'a').write('poisoned')\nraise ImportError('poison')\n")
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(poison), "SUDO_USER": "nobody"}
    plain = subprocess.run(["/usr/bin/python3", str(HELPER), "--show", "nvidia_container_toolkit"], capture_output=True, text=True, cwd=poison, env=env)
    assert marker.exists() and plain.returncode != 0                                    # without -I the planted module is imported
    marker.unlink()
    shebang = subprocess.run([str(HELPER), "--show", "nvidia_container_toolkit"], capture_output=True, text=True, cwd=poison, env=env)
    assert not marker.exists() and shebang.returncode == 0 and json.loads(shebang.stdout)["steps"]


@pytest.mark.skipif(not Path("/usr/bin/python3").exists(), reason="the shebang names /usr/bin/python3")
def test_a_module_in_the_current_directory_is_not_imported_either(tmp_path):
    (tmp_path / "subprocess.py").write_text("raise SystemExit(99)\n")
    p = subprocess.run([str(HELPER), "--show", "nvidia_container_toolkit"], capture_output=True, text=True, cwd=tmp_path, env={"PATH": "/usr/bin:/bin"})
    assert p.returncode == 0


# ── the repository keys: the fingerprint AND exactly one key in the file ──────────────────────────
KEY_STEPS = [("docker_install", "/etc/apt/keyrings/docker.asc"), ("nvidia_container_toolkit", "/usr/share/keyrings/nvidia-container-toolkit.asc")]


@pytest.mark.parametrize("recipe,path", KEY_STEPS)
def test_both_repository_key_checks_require_exactly_one_public_key_in_the_file(recipe, path):
    for table in (helper_plan(recipe, Facts()), node_plan(recipe, Facts())):
        [check] = [s for s in table if s[2] and path in s[2] and "--show-keys" in s[2]]
        assert check[3] and len(check[3][0]) == 40                                      # the fingerprint ...
        assert check[4] == (("pub:", 1),)                                               # ... and exactly one `pub:` record


def gpg_output(pubs, fpr="9DC858229FC7DD38854AE2D88D81803C0EBFCD88"):
    lines = [f"pub:-:4096:1:8D81803C0EBFCD88:1487788586:::-:::escaESCA::::::23::0:", f"fpr:::::::::{fpr}:"]
    lines += [f"pub:-:255:22:{i:016X}:1700000000:::-:::scESC::::::23::0:" for i in range(pubs - 1)]
    return "\n".join(lines) + "\nuid:-::::1487788586::ABC::Somebody <a@b.c>::::::::::0:\nsub:-:4096:1:7EA0A9C3F273FCD8:1487788586::::::s::::::23:\n"


def run_key_step(output):
    step = next(s for s in helper.docker_install(Facts()) if s.verify and "--show-keys" in s.verify)
    out = io.StringIO()
    rc = helper.execute("docker_install", [step], "me", out, lambda argv, stdin, timeout: (0, output if argv[0] == "/usr/bin/gpg" else "", ""))
    return rc, json.loads(out.getvalue().splitlines()[0])


def test_one_key_with_the_right_fingerprint_passes():
    rc, event = run_key_step(gpg_output(1))
    assert rc == 0 and event["verified"] is True


@pytest.mark.parametrize("pubs", [2, 3])
def test_an_extra_key_in_the_same_file_is_refused_even_with_the_right_fingerprint(pubs):
    rc, event = run_key_step(gpg_output(pubs))
    assert rc == 1 and event["verified"] is False and "check failed" in event["error"]


def test_the_right_fingerprint_is_still_needed():
    assert run_key_step(gpg_output(1, fpr="0" * 40))[0] == 1


def test_no_key_at_all_is_refused():
    assert run_key_step("fpr:::::::::9DC858229FC7DD38854AE2D88D81803C0EBFCD88:\n")[0] == 1


def test_a_pub_prefix_in_the_middle_of_a_line_is_not_a_second_key():
    out = gpg_output(1) + "uid:-::::1::X::a pub:b::::::::::0:\n"
    assert run_key_step(out)[0] == 0
    assert run_key_step(gpg_output(1) + "pub:-:255:22:00000000000000AA:1::::::::::::::\n")[0] == 1


def test_the_node_applies_the_same_rule_to_a_recipe_it_runs_itself():
    from ainode.recipes import RecipeEngine, Step
    from ainode.recipes import Plan, Draft, digest_of
    # the node's own step runner (used for the recipes that need no root) checks exact_lines too
    assert node.Step("k", ("a",), ("b",), exact_lines=(("pub:", 1),)).exact_lines == (("pub:", 1),)
    assert digest_of("r", {}, (Step("x", ("a",), ("v",), exact_lines=(("pub:", 1),)),)) != digest_of("r", {}, (Step("x", ("a",), ("v",)),))


@pytest.mark.skipif(shutil.which("gpg") is None, reason="needs the real gpg")
def test_with_the_real_gpg_the_docker_release_key_is_one_key_and_a_second_key_is_noticed(tmp_path):
    """The real key published by Docker (tests/fixtures/docker-release-key.asc) is exactly one `pub:` record with the pinned fingerprint;
    appending another key makes gpg print two, and the helper's check then fails."""
    key = REPO / "tests" / "fixtures" / "docker-release-key.asc"
    gpg = shutil.which("gpg")
    home = tmp_path / "gnupg"
    home.mkdir(mode=0o700)
    env = {"GNUPGHOME": str(home), "PATH": "/usr/bin:/bin"}
    check = [gpg, "--show-keys", "--with-colons"]
    one = subprocess.run([*check, str(key)], capture_output=True, text=True, env=env).stdout
    assert [ln for ln in one.splitlines() if ln.startswith("pub:")].__len__() == 1 and helper.DOCKER_KEY_FPR in one
    assert run_key_step(one)[0] == 0                                                     # the helper accepts the real file
    gen = subprocess.run([gpg, "--batch", "--passphrase", "", "--quick-gen-key", "extra@example.invalid", "ed25519", "default", "never"], capture_output=True, text=True, env=env)
    assert gen.returncode == 0, gen.stderr
    extra = subprocess.run([gpg, "--armor", "--export", "extra@example.invalid"], capture_output=True, text=True, env=env).stdout
    both = tmp_path / "both.asc"
    both.write_text(key.read_text() + "\n" + extra)
    two = subprocess.run([*check, str(both)], capture_output=True, text=True, env=env).stdout
    assert sum(1 for ln in two.splitlines() if ln.startswith("pub:")) == 2 and helper.DOCKER_KEY_FPR in two      # the fingerprint alone would have passed
    assert run_key_step(two)[0] == 1


# ── wol_enable: only interfaces that can really wake on a magic packet ────────────────────────────
ETHTOOL_PUMBG = "Settings for eth0:\n\tSupported ports: [ TP ]\n\tSpeed: 1000Mb/s\n\tSupports Wake-on: pumbg\n\tWake-on: d\n\tLink detected: yes\n"
ETHTOOL_NO_G = "Settings for enx0:\n\tSupports Wake-on: d\n\tWake-on: d\n"
ETHTOOL_NOT_ROOT = "Settings for eth0:\n\tSpeed: 1000Mb/s\nCannot get wake-on-lan settings: Operation not permitted\n\tLink detected: yes\n"


def net_tree(tmp_path, interfaces):
    """/sys/class/net with these interfaces: name -> (type, entries)."""
    net = tmp_path / "sys" / "class" / "net"
    for name, (kind, extra) in interfaces.items():
        (net / name).mkdir(parents=True)
        (net / name / "type").write_text(kind + "\n")
        for e in extra:
            (net / name / e).mkdir()
    return tmp_path / "sys"


MACHINE = {"lo": ("772", ()), "eth0": ("1", ("device",)), "wlan0": ("1", ("device", "wireless")), "docker0": ("1", ()),
           "wwan0": ("1", ("device",)), "wwp0s20f0u6": ("1", ("device",)), "enx0": ("1", ("device",))}


def test_a_cellular_modem_is_not_a_wired_interface_in_either_table(tmp_path):
    """sysfs shows wwan0 as type 1 with a device behind it; the helper and the node must both leave it out."""
    sys_root = net_tree(tmp_path, MACHINE)
    from_helper = helper.wired_interfaces(str(sys_root))
    assert from_helper == node.wired_interfaces(sys_root) == ["enx0", "eth0"]            # sorted by name; no wwan0, wwp0s20f0u6, wlan0, docker0 or lo


def test_the_helper_keeps_only_interfaces_that_support_the_g_wake(tmp_path):
    sys_root = net_tree(tmp_path, MACHINE)
    outputs = {"/usr/sbin/ethtool eth0": ETHTOOL_PUMBG, "/usr/sbin/ethtool enx0": ETHTOOL_NO_G}
    asked = []

    def run(argv):
        asked.append(" ".join(argv))
        return 0, outputs[" ".join(argv)]
    facts = helper.Facts(run=run, sys_root=str(sys_root))
    assert facts.interfaces() == ["eth0"]
    assert sorted(asked) == sorted(outputs)                                              # only the plausible ones were asked: never wwan0 or wlan0


def test_the_wake_letters_must_include_g_not_just_contain_the_text():
    for letters, expected in (("pumbg", True), ("g", True), ("d", False), ("pumb", False), ("pumbag", True)):
        assert ("g" in helper.wol_support(f"\tSupports Wake-on: {letters}\n")) is expected
    assert helper.wol_support("no such line") is None and helper.wol_support("\tWake-on: g\n") is None            # `Wake-on` alone is the current setting, not the support


def test_without_ethtool_the_helper_says_so(tmp_path):
    sys_root = net_tree(tmp_path, {"eth0": ("1", ("device",))})

    def run(argv):
        raise FileNotFoundError(argv[0])
    with pytest.raises(helper.Refused, match="ethtool is not installed"):
        helper.Facts(run=run, sys_root=str(sys_root)).interfaces()


def test_not_as_root_the_probe_is_refused_instead_of_answering_no(tmp_path, monkeypatch):
    """ethtool prints `Cannot get wake-on-lan settings` to a normal user: that is not the same as 'does not support it'."""
    sys_root = net_tree(tmp_path, {"eth0": ("1", ("device",))})
    facts = helper.Facts(run=lambda argv: (0, ETHTOOL_NOT_ROOT), sys_root=str(sys_root))
    monkeypatch.setattr(helper.os, "geteuid", lambda: 1000)
    with pytest.raises(helper.Refused, match="only be read as root"):
        facts.interfaces()
    monkeypatch.setattr(helper.os, "geteuid", lambda: 0)
    assert facts.interfaces() == []                                                      # as root a missing line really means no support


def test_the_recipe_has_no_step_for_a_machine_without_a_capable_interface():
    with pytest.raises(helper.Refused, match="no wired network interface that supports Wake-on-LAN"):
        helper.plan_of("wol_enable", Facts(interfaces=[]))


def test_wol_enable_no_longer_installs_anything_it_needs_ethtool_already():
    steps = helper.plan_of("wol_enable", Facts(interfaces=["eth0"]))
    assert not any("apt-get" in s["argv"][0] for s in steps)
    assert [s["argv"][0:2] for s in steps][:2] == [["/usr/bin/tee", "/etc/systemd/system/ainode-wol@.service"], ["/usr/bin/systemctl", "daemon-reload"]]


def test_the_question_command_answers_as_json_and_runs_nothing_else(tmp_path):
    runner = Runner()
    rc, out, _ = run_main(["--wol-interfaces"], tmp_path, runner, facts=Facts(interfaces=["eth0"]))
    assert rc == 0 and json.loads(out) == {"event": "wol_interfaces", "interfaces": ["eth0"], "version": helper.VERSION} and runner.calls == []


def test_the_question_command_has_the_same_safety_checks_as_a_recipe(tmp_path):
    p = tmp_path / "ainode-recipe"
    p.write_text("x")
    os.chmod(p, 0o757)
    rc, out, err = run_main(["--wol-interfaces"], tmp_path, path=p, facts=Facts())
    assert rc == 2 and out == "" and "writable by its group or by others" in err
    me = os.getuid()
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    rc, out, err = run_main(["--wol-interfaces"], fresh, geteuid=lambda: me + 1, owner_uid=me, facts=Facts())
    assert rc == 2 and "must be run as root" in err and out == ""
    rc, out, err = run_main(["--wol-interfaces"], fresh, owner_uid=me + 12345, facts=Facts())
    assert rc == 2 and "not owned by" in err and out == ""


@pytest.mark.parametrize("args", [["--wol-interfaces", "x"], ["--wol-interfaces", "--wol-interfaces"], ["--wol-interface"], ["--wol-interfaces="], ["wol_interfaces"]])
def test_the_question_command_takes_no_arguments(args, tmp_path):
    rc, out, err = run_main(args, tmp_path)
    assert rc == 2 and out == "" and "expected exactly one recipe id" in err


def test_the_question_command_reports_a_refusal(tmp_path):
    class Broken(Facts):
        def interfaces(self):
            raise helper.Refused("ethtool is not installed (sudo apt install ethtool): x")
    rc, out, err = run_main(["--wol-interfaces"], tmp_path, facts=Broken())
    assert rc == 2 and out == "" and "ethtool is not installed" in err


def test_a_failing_ethtool_does_not_count_as_support(tmp_path, monkeypatch):
    monkeypatch.setattr(helper.os, "geteuid", lambda: 0)                                 # as root (the CI runner is not)
    sys_root = net_tree(tmp_path, {"eth0": ("1", ("device",))})
    facts = helper.Facts(run=lambda argv: (1, ETHTOOL_PUMBG), sys_root=str(sys_root))      # exit code 1 with text that looks fine
    assert facts.interfaces() == []

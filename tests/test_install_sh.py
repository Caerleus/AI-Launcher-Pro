"""Item 6: install.sh, run against stubs (no root, no systemd, no docker, no network) in a temporary root."""
import os
import shutil
import socket
import stat
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "install.sh"
SHELLCHECK = shutil.which("shellcheck")

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def stub(path: Path, body: str):
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class Env:
    """A fake machine: a checkout, stub commands on PATH, and the directories install.sh writes to."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.root = tmp / "checkout"
        self.root.mkdir()
        (self.root / "pyproject.toml").write_text("[project]\nname='x'\n")
        (self.root / "helper").mkdir()
        shutil.copy(REPO / "helper" / "ainode-recipe", self.root / "helper" / "ainode-recipe")
        self.helper_dir = tmp / "sbin"
        self.helper_dir.mkdir()
        self.helper_dir.chmod(0o755)
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.state = tmp / "state"      # what the stubs remember
        self.state.mkdir()
        self.systemd = tmp / "systemd"
        self.sudoers = tmp / "sudoers.d"
        self.runtime = tmp / "run-systemd"
        self.runtime.mkdir()
        self.dri = tmp / "dri"
        self.dri.mkdir()
        self.log = self.state / "calls.log"
        self.log.write_text("")
        self.user = "alice"
        self.docker_group = True
        self.user_groups = "alice docker"
        self.visudo_fails = False
        self._stubs()

    def _stubs(self):
        b, log = self.bin, self.log
        # every command that would change the machine only writes a line to the log
        for name in ("usermod", "gpasswd", "chown", "chmod_never"):
            stub(b / name, f'echo "{name} $*" >>"{log}"\n')
        stub(b / "runuser", f'echo "runuser $*" >>"{log}"\nshift 3\nexec "$@"\n')   # runuser -u USER -- cmd...
        stub(b / "id", f'''case "$*" in
  "-u") echo "${{STUB_UID:-0}}" ;;
  "-un") echo bob ;;
  "-nG alice") echo "$STUB_GROUPS" ;;
  *) /usr/bin/id "$@" ;;
esac
''')
        stub(b / "getent", f'''case "$1 $2" in
  "passwd alice"|"passwd bob") exit 0 ;;
  "group docker") [ "$STUB_DOCKER_GROUP" = 1 ] && exit 0 || exit 2 ;;
  *) exit 2 ;;
esac
''')
        stub(b / "visudo", f'''echo "visudo $*" >>"{log}"
[ "$STUB_VISUDO_FAILS" = 1 ] && {{ echo "visudo: syntax error" >&2; exit 1; }}
cp "$3" "{self.state}/visudo-checked"
exit 0
''')
        stub(b / "systemctl", f'''echo "systemctl $*" >>"{log}"
S="{self.state}"
case "$1" in
  is-active) [ -f "$S/active" ]; exit $? ;;
  is-enabled) [ -f "$S/enabled" ]; exit $? ;;
  enable) touch "$S/enabled" ;;
  start|restart) touch "$S/active" ;;
  disable) rm -f "$S/enabled" "$S/active" ;;
esac
exit 0
''')
        stub(b / "docker", 'echo "Docker version 99.0.0 (stub)"\n')
        stub(b / "smartctl", 'echo "smartctl stub"\n')
        stub(b / "lsblk", 'printf "sda disk\\nsda1 part\\nnvme0n1 disk\\nloop0 loop\\n"\n')
        stub(b / "ip", 'echo "2: eth0    inet ${STUB_IP:-172.16.3.7}/24 brd 172.16.3.255 scope global eth0"\n')
        stub(b / "hostname", 'if [ "$1" = "-s" ]; then echo "${STUB_HOSTNAME:-testbox}"; else echo "${STUB_IP:-172.16.3.7}"; fi\n')
        # the python install.sh uses: real python for its own checks, a fake `-m venv`, and a fake ainode inside the venv
        stub(b / "py", f'''if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
  mkdir -p "$3/bin"
  printf '#!/usr/bin/env bash\\nexit 0\\n' >"$3/bin/python"
  printf '#!/usr/bin/env bash\\necho "pip $*" >>"{log}"\\ntouch "$(dirname "$0")/ainode"\\ncp "{self.state}/ainode-template" "$(dirname "$0")/ainode"\\nchmod +x "$(dirname "$0")/ainode"\\n' >"$3/bin/pip"
  chmod +x "$3/bin/python" "$3/bin/pip"
  echo "python -m venv $3" >>"{log}"
  exit 0
fi
exec {os.sys.executable} "$@"
''')
        stub(self.state / "ainode-template", f'''echo "ainode $*" >>"{log}"
case "$1" in
  token) printf 'token_sha256: abc\\n' >>"$3"; echo SECRET-TOKEN-VALUE >"$(dirname "$3")/token.txt"; chmod 600 "$(dirname "$3")/token.txt"; echo "token: SECRET-TOKEN-VALUE" ;;
  doctor) echo "ok   all good"; exit ${{STUB_DOCTOR_RC:-0}} ;;
  shell) echo "ACCETTO typed" ; printf 'shell_access: true\\n' >>"$4" ;;
  identity) echo "interface: eth0"; echo "mac: 00:11:22:33:44:55"; echo "broadcast: 172.16.3.255" ;;
esac
''')
        (self.state / "ainode-template").chmod(0o755)

    def run(self, *args, extra_env=None, uid="0", python="py", stdin=None):
        env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.tmp),
            "AINODE_SYSTEMD_DIR": str(self.systemd),
            "AINODE_SUDOERS_DIR": str(self.sudoers),
            "AINODE_SYSTEMD_RUNTIME_DIR": str(self.runtime),
            "AINODE_DRI_DIR": str(self.dri),
            "AINODE_DOCKER": "docker",
            "AINODE_HELPER_DIR": str(self.helper_dir),
            "AINODE_ROOT_UID": str(os.getuid()),                 # the stub chown does nothing, so "root" is whoever runs the tests
            "AINODE_CHECK_TOP": str(self.tmp),
            "AINODE_PYTHON": str(self.bin / python),
            "AINODE_HEALTH_TRIES": "1",
            "SUDO_USER": self.user,
            "STUB_UID": uid,
            "STUB_GROUPS": self.user_groups,
            "STUB_DOCKER_GROUP": "1" if self.docker_group else "0",
            "STUB_VISUDO_FAILS": "1" if self.visudo_fails else "0",
        }
        env.update(extra_env or {})
        return subprocess.run(["bash", str(SCRIPT), "--root", str(self.root), *args], env=env, capture_output=True, text=True, timeout=60, stdin=stdin)

    def calls(self):
        """Every logged command except the read-only systemctl questions."""
        return [c for c in self.log.read_text().splitlines() if not c.startswith(("systemctl is-active", "systemctl is-enabled"))]


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def install(env, *extra, **kw):
    return env.run("--yes", "--bind", "127.0.0.1", "--port", str(kw.pop("port", 8741)), "--name", "n1", *extra, **kw)


# ── dry run ───────────────────────────────────────────────────────────────────────────────────────
def test_dry_run_prints_the_plan_and_changes_nothing(env):
    before = sorted(p.name for p in env.root.iterdir())
    r = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--name", "n1", uid="1000")   # no root needed
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for expected in ("create the virtual environment", "pip install -e", "write " + str(env.root / "config.yaml"), "mode read_only, network private",
                     "make the token", "visudo -c", "/usr/sbin/shutdown -h +1 Shutdown-requested-by-ainode, /usr/sbin/shutdown -c and /usr/bin/systemctl suspend", "write " + str(env.systemd / "ainode.service"),
                     "run: ainode doctor", "systemctl enable", "never the token"):
        assert expected in out, expected
    assert "bind 127.0.0.1, port 8741" in out
    assert sorted(p.name for p in env.root.iterdir()) == before          # nothing written in the checkout
    assert not env.systemd.exists() and not env.sudoers.exists()
    assert env.calls() == []                                              # no command that changes the machine was run


def test_dry_run_uses_the_bundled_wheels_when_the_checkout_has_them(env):
    """An offline bundle (scripts/build_linux_bundle.py) carries a wheels folder: pip must not go to the network."""
    (env.root / "wheels").mkdir()
    r = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--name", "n1", uid="1000")
    assert r.returncode == 0, r.stderr
    assert "(offline" in r.stdout and "from " + str(env.root / "wheels") in r.stdout and "pip install -e" in r.stdout


def test_dry_run_without_wheels_installs_online_as_before(env):
    r = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--name", "n1", uid="1000")
    assert "offline" not in r.stdout and "pip install -e" in r.stdout


def test_dry_run_with_no_token_and_docker_group_missing(env):
    env.user_groups = "alice"
    r = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--no-token", uid="1000")
    assert r.returncode == 0
    assert "make the token" not in r.stdout and "--no-token" in r.stdout
    assert "add 'alice' to the docker group" in r.stdout


def test_dry_run_detects_the_private_address_without_asking(env):
    r = env.run("--dry-run", "--port", str(free_port()), uid="1000", extra_env={"STUB_IP": "10.1.2.3"})
    # 10.1.2.3 is not on this machine, so the port test reports it; the detection itself is what is checked
    assert "listening on 10.1.2.3" in r.stdout


# ── a first install ───────────────────────────────────────────────────────────────────────────────
def test_install_creates_everything_and_never_prints_the_token(env):
    r = install(env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SECRET-TOKEN-VALUE" not in r.stdout + r.stderr
    cfg = (env.root / "config.yaml").read_text()
    assert 'name: "n1"' in cfg and "bind: 127.0.0.1" in cfg and "port: 8741" in cfg
    assert "mode: read_only" in cfg and "network: private" in cfg
    assert (env.root / ".venv/bin/ainode").exists()
    assert "token_sha256: abc" in cfg
    assert "http://127.0.0.1:8741" in r.stdout and "http://127.0.0.1:8741/mcp" in r.stdout
    assert str(env.root / "token.txt") in r.stdout
    assert "00:11:22:33:44:55" in r.stdout and "172.16.3.255" in r.stdout          # MAC and broadcast
    assert "clients/claude-desktop" in r.stdout
    calls = env.calls()
    assert any(c.startswith("systemctl enable") for c in calls) and "systemctl start ainode.service" in calls
    assert any(c.startswith("systemctl daemon-reload") for c in calls)


def test_sudoers_file_has_only_the_two_shutdown_commands_and_was_checked(env):
    assert install(env).returncode == 0
    f = env.sudoers / "ainode"
    lines = [ln for ln in f.read_text().splitlines() if ln and not ln.startswith("#")]
    assert lines == ["alice ALL=(root) NOPASSWD: /usr/sbin/shutdown -h +1 Shutdown-requested-by-ainode, /usr/sbin/shutdown -c, /usr/bin/systemctl suspend"]
    assert "*" not in "".join(lines)                                                  # no wildcard: only the exact arguments the node passes
    assert oct(f.stat().st_mode & 0o777) == "0o440"
    assert any(c.startswith("visudo -c -f") for c in env.calls())
    assert (env.state / "visudo-checked").read_text() == f.read_text()               # what was checked is what was installed


def allowed_commands(sudoers_text):
    """The commands a sudoers line allows, as the argument strings sudo compares (sudo joins the arguments with spaces)."""
    line = next(ln for ln in sudoers_text.splitlines() if ln and not ln.startswith("#"))
    return [c.strip() for c in line.split("NOPASSWD:", 1)[1].split(",")]


def test_the_sudoers_line_allows_exactly_what_the_node_runs_and_nothing_else(env):
    """node_shutdown and node_shutdown_cancel build their command in service.py; the installer must allow those and only those."""
    from ainode import service
    assert install(env).returncode == 0
    allowed = allowed_commands((env.sudoers / "ainode").read_text())
    node_runs = [" ".join(["sudo", "-n", service.SHUTDOWN_BIN, "-h", "+1", service.SHUTDOWN_MESSAGE]),
                 " ".join(["sudo", "-n", service.SHUTDOWN_BIN, "-c"]),
                 " ".join(service.SUSPEND_COMMAND)]
    assert sorted(a for a in allowed) == sorted(c.removeprefix("sudo -n ") for c in node_runs)
    assert 'SHUTDOWN_MESSAGE="%s"' % service.SHUTDOWN_MESSAGE in SCRIPT.read_text()    # the script's copy of the message cannot drift


def test_the_node_passes_the_message_as_one_plain_argument(make_service):
    """The sudoers words are matched literally, so the message must carry no character that sudoers treats specially."""
    from ainode import service
    assert not any(ch in service.SHUTDOWN_MESSAGE for ch in "*?[]\\,:=!\"'#$")


def test_the_shutdown_message_is_a_single_word():
    """Seen on NODE_A (Ubuntu 26.04, sudo-rs): with a message of several words, `sudo -n shutdown -h +1 "<message>"` was refused with
    "interactive authentication is required" although the sudoers line was spelled out exactly, while `shutdown -c` (no spaces) passed.
    `sudo -l` said yes anyway. A one-word message is read the same by classic sudo and sudo-rs."""
    from ainode import service
    assert service.SHUTDOWN_MESSAGE and not any(ch.isspace() for ch in service.SHUTDOWN_MESSAGE)


@pytest.mark.skipif(shutil.which("visudo") is None, reason="needs the real visudo")
def test_the_real_visudo_accepts_the_generated_file(env):
    assert install(env).returncode == 0
    r = subprocess.run(["visudo", "-c", "-f", str(env.sudoers / "ainode")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_an_older_wildcard_sudoers_file_made_by_the_installer_is_replaced(env):
    assert install(env).returncode == 0
    f = env.sudoers / "ainode"
    f.chmod(0o644)                                                                   # the installer makes it 0440; a non-root test user could not write it
    f.write_text("# Managed by AI-Launcher-Pro install.sh\nalice ALL=(root) NOPASSWD: /usr/sbin/shutdown -h +1 *, /usr/sbin/shutdown -c\n")
    r = install(env)
    assert r.returncode == 0 and "*" not in f.read_text()
    assert "Shutdown-requested-by-ainode" in f.read_text()


def test_a_sudoers_file_that_visudo_rejects_is_never_installed(env):
    env.visudo_fails = True
    r = install(env)
    assert r.returncode != 0 and "visudo rejected" in r.stderr
    assert not (env.sudoers / "ainode").exists()
    assert not env.systemd.exists()                                                  # stopped before the unit


def test_unit_runs_as_the_user_not_as_root_and_has_no_nonewprivileges(env):
    assert install(env).returncode == 0
    unit = (env.systemd / "ainode.service").read_text()
    assert "User=alice" in unit and "User=root" not in unit
    assert f"ExecStart={env.root}/.venv/bin/ainode serve --config {env.root}/config.yaml" in unit
    assert "NoNewPrivileges=true" not in unit.replace(" ", "")
    assert "Restart=on-failure" in unit and "WantedBy=multi-user.target" in unit


def test_config_lists_gpu_device_files_found_as_a_hint(env):
    (env.dri / "card1").write_text("")
    (env.dri / "renderD128").write_text("")
    assert install(env).returncode == 0
    cfg = (env.root / "config.yaml").read_text()
    assert f"#   {env.dri}/card1" in cfg and f"#   {env.dri}/renderD128" in cfg


def test_no_token_flag_skips_the_token_and_says_so(env):
    r = install(env, "--no-token")
    assert r.returncode == 0
    assert not any(c.startswith("ainode token") for c in env.calls())
    assert "token_sha256" not in (env.root / "config.yaml").read_text()
    assert "none (anyone on the LAN" in r.stdout


def test_adds_the_user_to_the_docker_group_when_needed_and_remembers_it(env):
    env.user_groups = "alice"
    assert install(env).returncode == 0
    assert "usermod -aG docker alice" in env.calls()
    assert "docker_group_added=alice" in (env.root / ".ainode-installer").read_text()


def test_no_docker_group_only_warns(env):
    env.docker_group = False
    r = install(env)
    assert r.returncode == 0 and "no 'docker' group yet" in r.stderr
    assert not any(c.startswith("usermod") for c in env.calls())


def test_missing_docker_only_warns_and_never_installs_anything(env):
    r = install(env, extra_env={"AINODE_DOCKER": "no-such-docker"})
    assert r.returncode == 0 and "Docker was not found" in r.stderr
    assert not any(w in " ".join(env.calls()) for w in ("apt", "dpkg", "curl", "wget"))


def test_with_docker_only_prints_guidance(env):
    r = install(env, "--with-docker")
    assert r.returncode == 0
    assert "does not install Docker" in r.stdout and "is planned" in r.stdout


# ── idempotence ───────────────────────────────────────────────────────────────────────────────────
def test_second_run_changes_nothing(env):
    assert install(env).returncode == 0
    cfg = (env.root / "config.yaml").read_text()
    unit = (env.systemd / "ainode.service").read_text()
    sudo = (env.sudoers / "ainode").read_text()
    env.log.write_text("")
    r = install(env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (env.root / "config.yaml").read_text() == cfg
    assert (env.systemd / "ainode.service").read_text() == unit and (env.sudoers / "ainode").read_text() == sudo
    mutating = [c for c in env.calls() if c.split()[0] in ("usermod", "gpasswd") or c.startswith(("systemctl enable", "systemctl start", "systemctl restart", "systemctl daemon-reload", "python -m venv", "pip", "ainode token"))]
    assert mutating == []
    assert "already enabled and running" in r.stdout and "already in place" in r.stdout


def test_an_existing_config_is_never_rewritten(env):
    (env.root / "config.yaml").write_text("name: mine\nbind: 127.0.0.1\nport: 8741\nmode: operational\ntoken_sha256: keep\n")
    r = install(env, "--name", "other")
    assert r.returncode == 0
    assert (env.root / "config.yaml").read_text().startswith("name: mine")
    assert "mode: operational" in (env.root / "config.yaml").read_text()
    assert not any(c.startswith("ainode token") for c in env.calls())


def test_the_summary_prints_the_mode_the_config_really_has(env):
    """Seen on NODE_A: install.sh printed 'read_only' while config and doctor said operational."""
    (env.root / "config.yaml").write_text("name: mine\nbind: 127.0.0.1\nport: 8741\nmode: operational\ntoken_sha256: keep\n")
    r = install(env)
    assert r.returncode == 0
    assert "mode:            operational" in r.stdout and "read_only" not in r.stdout.split("mode:", 1)[1].splitlines()[0]


def test_a_new_install_still_says_read_only(env):
    r = install(env)
    assert "mode:            read_only (look only)" in r.stdout


def test_changed_unit_is_rewritten_and_service_restarted(env):
    assert install(env).returncode == 0
    (env.systemd / "ainode.service").write_text("# Managed by AI-Launcher-Pro install.sh\nold\n")
    env.log.write_text("")
    assert install(env).returncode == 0
    assert "User=alice" in (env.systemd / "ainode.service").read_text()
    assert "systemctl restart ainode.service" in env.calls()


def test_health_check_succeeds_against_a_real_listener(env):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (env.root / "config.yaml").write_text(f"name: n\nbind: 127.0.0.1\nport: {port}\nmode: read_only\ntoken_sha256: x\n")
        r = install(env, port=port)
        assert r.returncode == 0, r.stderr
        assert f"the node answers on http://127.0.0.1:{port}/health" in r.stdout
    finally:
        srv.shutdown()


# ── refusals ──────────────────────────────────────────────────────────────────────────────────────
def test_refuses_to_run_the_node_as_root(env):
    env.user = "root"
    r = install(env, extra_env={"SUDO_USER": "root"})
    assert r.returncode != 0 and "never run as root" in r.stderr
    assert not env.systemd.exists() and not env.sudoers.exists()


def test_needs_root_for_a_real_install(env):
    r = install(env, uid="1000")
    assert r.returncode != 0 and "needs root" in r.stderr
    assert not (env.root / "config.yaml").exists()


@pytest.mark.parametrize("bind", ["8.8.8.8", "0.0.0.0", "::1", "not-an-ip", "fe80::1"])
def test_refuses_a_public_or_non_ipv4_bind(env, bind):
    r = env.run("--yes", "--bind", bind, "--port", "8741")
    assert r.returncode != 0 and "private IPv4" in r.stderr
    assert not (env.root / "config.yaml").exists()


@pytest.mark.parametrize("port", ["80", "70000", "abc", "-1"])
def test_refuses_a_bad_port(env, port):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", port)
    assert r.returncode != 0 and "--port" in r.stderr


def test_refuses_a_port_already_in_use(env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        r = install(env, port=s.getsockname()[1])
    assert r.returncode != 0 and "already in use" in r.stderr
    assert not (env.root / "config.yaml").exists()


def test_refuses_a_bad_name(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--name", "bad name; rm")
    assert r.returncode != 0 and "--name" in r.stderr


def test_refuses_python_older_than_3_11(env):
    stub(env.bin / "old", f'''if [ "$1" = "-c" ] && echo "$2" | grep -q "3, 11"; then exit 1; fi
if [ "$1" = "-c" ] && echo "$2" | grep -q "print"; then echo 3.9; exit 0; fi
exec {os.sys.executable} "$@"
''')
    r = install(env, python="old")
    assert r.returncode != 0 and "3.11 or newer" in r.stderr and "3.9" in r.stderr


def test_refuses_a_directory_that_is_not_a_checkout(env):
    (env.root / "pyproject.toml").unlink()
    r = install(env)
    assert r.returncode != 0 and "pyproject.toml" in r.stderr


def test_unknown_option_and_missing_value(env):
    assert env.run("--frobnicate").returncode != 0
    r = env.run("--port")
    assert r.returncode != 0 and "needs a value" in r.stderr


def test_doctor_failure_stops_before_starting_the_service(env):
    r = install(env, extra_env={"STUB_DOCTOR_RC": "1"})
    assert r.returncode != 0 and "doctor reported failures" in r.stderr
    assert not any(c.startswith(("systemctl start", "systemctl enable")) for c in env.calls())


def test_does_not_touch_a_foreign_sudoers_or_unit_file(env):
    env.sudoers.mkdir()
    (env.sudoers / "ainode").write_text("someone else's file\n")
    r = install(env)
    assert r.returncode != 0 and "not touching it" in r.stderr
    assert (env.sudoers / "ainode").read_text() == "someone else's file\n"


def test_no_systemd_means_no_unit_but_the_rest_is_done(env):
    env.runtime.rmdir()
    r = install(env)
    assert r.returncode == 0 and "systemd does not seem to be running" in r.stderr
    assert not env.systemd.exists()
    assert (env.root / "config.yaml").exists()


# ── uninstall ─────────────────────────────────────────────────────────────────────────────────────
def test_uninstall_removes_what_the_installer_added_and_keeps_the_data(env):
    env.user_groups = "alice"
    assert install(env).returncode == 0
    (env.root / "audit.jsonl").write_text("x\n")
    env.log.write_text("")
    r = env.run("--uninstall")
    assert r.returncode == 0, r.stderr
    assert not (env.systemd / "ainode.service").exists() and not (env.sudoers / "ainode").exists()
    assert not (env.root / ".venv").exists()
    assert "gpasswd -d alice docker" in env.calls()
    assert "systemctl disable --now ainode.service" in env.calls()
    for kept in ("config.yaml", "token.txt", "audit.jsonl"):
        assert (env.root / kept).exists(), kept
    assert env.run("--uninstall").returncode == 0                                   # and it can be run again


def test_uninstall_leaves_foreign_files_alone(env):
    env.sudoers.mkdir()
    env.systemd.mkdir()
    (env.sudoers / "ainode").write_text("not ours\n")
    (env.systemd / "ainode.service").write_text("not ours\n")
    (env.root / ".venv").mkdir()
    r = env.run("--uninstall")
    assert r.returncode == 0
    assert (env.sudoers / "ainode").exists() and (env.systemd / "ainode.service").exists() and (env.root / ".venv").exists()
    assert not any(c.startswith("gpasswd") for c in env.calls())


def test_uninstall_dry_run_changes_nothing(env):
    assert install(env).returncode == 0
    env.log.write_text("")
    r = env.run("--uninstall", "--dry-run", uid="1000")
    assert r.returncode == 0 and "remove" in r.stdout
    assert (env.systemd / "ainode.service").exists() and (env.sudoers / "ainode").exists() and (env.root / ".venv").exists()
    assert env.calls() == []


# ── the script itself ─────────────────────────────────────────────────────────────────────────────
def test_script_is_executable_and_help_works():
    assert os.access(SCRIPT, os.X_OK)
    r = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--dry-run" in r.stdout and "--uninstall" in r.stdout


@pytest.mark.skipif(SHELLCHECK is None, reason="shellcheck not installed")
def test_shellcheck_is_clean():
    r = subprocess.run([SHELLCHECK, str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_script_never_prints_or_cats_the_token_file():
    text = SCRIPT.read_text()
    assert "cat \"$TOKEN_FILE\"" not in text and "cat $TOKEN_FILE" not in text


# ── the root helper (--with-recipes) ───────────────────────────────────────────────────────────────
def helper_module():
    import importlib.machinery
    import importlib.util
    loader = importlib.machinery.SourceFileLoader("ainode_recipe_helper_for_install_test", str(REPO / "helper" / "ainode-recipe"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(mod)
    return mod


def rules(sudoers_text):
    return [ln for ln in sudoers_text.splitlines() if ln and not ln.startswith("#")]


def test_without_the_flag_no_helper_is_installed_and_sudoers_has_no_helper_line(env):
    assert install(env).returncode == 0
    assert not (env.helper_dir / "ainode-recipe").exists()
    assert len(rules((env.sudoers / "ainode").read_text())) == 1


def test_with_recipes_installs_the_helper_and_one_more_sudoers_line(env):
    r = install(env, "--with-recipes")
    assert r.returncode == 0, r.stdout + r.stderr
    f = env.helper_dir / "ainode-recipe"
    assert f.read_bytes() == (REPO / "helper" / "ainode-recipe").read_bytes() and oct(f.stat().st_mode & 0o777) == "0o755"
    assert "recipes stay OFF" in r.stdout
    lines = rules((env.sudoers / "ainode").read_text())
    assert len(lines) == 2 and lines[0].startswith("alice ALL=(root) NOPASSWD: /usr/sbin/shutdown")
    ids = helper_module().RECIPES
    allowed = [c.strip() for c in lines[1].split("NOPASSWD:", 1)[1].split(",")]
    assert allowed == [f"{f} {i}" for i in ids] + [f"{f} --wol-interfaces"]          # every recipe id spelled out, in the helper's order, and its one read-only question
    assert "*" not in lines[1] and lines[1].startswith("alice ALL=(root) NOPASSWD: ")


@pytest.mark.skipif(shutil.which("visudo") is None, reason="needs the real visudo")
def test_the_real_visudo_accepts_the_file_with_the_helper_line(env):
    assert install(env, "--with-recipes").returncode == 0
    r = subprocess.run(["visudo", "-c", "-f", str(env.sudoers / "ainode")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_installed_helper_passes_its_own_safety_check(env):
    assert install(env, "--with-recipes").returncode == 0
    helper_module().check_install_path(str(env.helper_dir / "ainode-recipe"), owner_uid=os.getuid(), stop_at=str(env.tmp))


def test_the_helper_install_is_idempotent_and_a_later_run_without_the_flag_keeps_it(env):
    assert install(env, "--with-recipes").returncode == 0
    f = env.helper_dir / "ainode-recipe"
    before, sudo = f.stat().st_mtime_ns, (env.sudoers / "ainode").read_text()
    r = install(env, "--with-recipes")
    assert r.returncode == 0 and "the root helper" in r.stdout and "already in place" in r.stdout and f.stat().st_mtime_ns == before
    r = install(env)                                                                 # no flag: the helper and its rule stay
    assert r.returncode == 0 and f.exists() and (env.sudoers / "ainode").read_text() == sudo


def test_a_changed_helper_source_is_installed_again(env):
    assert install(env, "--with-recipes").returncode == 0
    src = env.root / "helper" / "ainode-recipe"
    src.write_text(src.read_text() + "# newer\n")
    assert install(env, "--with-recipes").returncode == 0
    assert (env.helper_dir / "ainode-recipe").read_text().endswith("# newer\n")


def test_it_will_not_overwrite_a_file_it_did_not_write(env):
    (env.helper_dir / "ainode-recipe").write_text("someone else's program\n")
    r = install(env, "--with-recipes")
    assert r.returncode != 0 and "not touching it" in r.stderr
    assert (env.helper_dir / "ainode-recipe").read_text() == "someone else's program\n" and not env.sudoers.exists()


def test_it_will_not_install_the_helper_into_a_writable_directory(env):
    env.helper_dir.chmod(0o777)
    r = install(env, "--with-recipes")
    assert r.returncode != 0 and "writable by others" in r.stderr
    assert not (env.helper_dir / "ainode-recipe").exists() and not env.sudoers.exists()


def test_it_will_not_install_a_helper_source_without_the_marker(env):
    (env.root / "helper" / "ainode-recipe").write_text("#!/usr/bin/python3\nprint('hi')\n")
    r = install(env, "--with-recipes")
    assert r.returncode != 0 and "marker" in r.stderr and not (env.helper_dir / "ainode-recipe").exists()


def test_it_stops_when_the_helper_source_is_missing(env):
    (env.root / "helper" / "ainode-recipe").unlink()
    r = install(env, "--with-recipes")
    assert r.returncode != 0 and "missing from the checkout" in r.stderr


def test_with_recipes_and_no_token_warns_that_recipes_cannot_be_used(env):
    r = install(env, "--with-recipes", "--no-token")
    assert r.returncode == 0 and "refuses recipes_enabled: true without a token" in r.stderr


def test_dry_run_with_recipes_plans_the_helper_and_changes_nothing(env):
    r = env.run("--dry-run", "--with-recipes", "--bind", "127.0.0.1", "--port", "8741", uid="1000")
    assert r.returncode == 0 and "copy helper/ainode-recipe to" in r.stdout and "recipe ids docker_install" in r.stdout
    assert not (env.helper_dir / "ainode-recipe").exists() and not env.sudoers.exists() and env.calls() == []


def test_uninstall_removes_the_helper_and_only_ours(env):
    assert install(env, "--with-recipes").returncode == 0
    assert env.run("--uninstall").returncode == 0
    assert not (env.helper_dir / "ainode-recipe").exists() and not (env.sudoers / "ainode").exists()
    (env.helper_dir / "ainode-recipe").write_text("not ours\n")
    assert env.run("--uninstall").returncode == 0 and (env.helper_dir / "ainode-recipe").exists()


def test_the_script_never_pipes_or_evals_the_helper():
    text = SCRIPT.read_text()
    assert "eval " not in text and "| sh" not in text and "| bash" not in text


def test_no_a_and_b_or_c_chains():
    """The shellcheck on the CI runner (an older release than the one in a developer's venv) rejects `A && B || C` (SC2015); write an if instead."""
    import re
    bad = [ln for ln in SCRIPT.read_text().splitlines() if re.search(r"&&.*\|\|", ln) and not ln.lstrip().startswith("#")]
    assert bad == []


# ── the name proposal and the page address at the end ────────────────────────────────────────────
def first_install(env, *extra, **kw):
    """A first install the way a person runs it: no --yes and no --name, with a terminal (a pty) that answers the questions."""
    import pty
    answer = kw.pop("answer", "\n")
    shell_answer = kw.pop("shell_answer", "\n")                  # the second question: turn shell access on? Enter = no
    restart_answer = kw.pop("restart_answer", "\n")              # the third, asked only after a yes: restart rule? Enter = no
    master, slave = pty.openpty()
    try:
        os.write(master, (answer + shell_answer + restart_answer).encode())
        return env.run("--bind", "127.0.0.1", "--port", "8741", *extra, stdin=slave, **kw)
    finally:
        os.close(master)
        os.close(slave)


def test_a_new_node_is_named_ai_node_and_the_machine_name(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'name: "ai-node-testbox"' in (env.root / "config.yaml").read_text()
    assert "node name:       ai-node-testbox" in r.stdout


def test_a_machine_name_that_already_starts_with_ai_node_is_not_doubled(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", extra_env={"STUB_HOSTNAME": "ai-node-lab"})
    assert 'name: "ai-node-lab"' in (env.root / "config.yaml").read_text(), r.stdout


def test_the_final_message_gives_the_page_address_and_where_the_token_is(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert "open the page:   http://127.0.0.1:8741/ui" in r.stdout
    assert "the page asks for the token once: cat " + str(env.root / "token.txt") in r.stdout
    assert "SECRET-TOKEN-VALUE" not in r.stdout + r.stderr


def test_without_a_token_the_page_address_does_not_mention_one(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--no-token")
    assert "/ui" in r.stdout and "asks for the token" not in r.stdout


def test_the_page_address_is_https_when_the_config_has_a_certificate(env):
    (env.root / "config.yaml").write_text("name: mine\nbind: 127.0.0.1\nport: 8741\nmode: read_only\ntoken_sha256: x\ntls_cert: c.pem\ntls_key: k.pem\n")
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert "open the page:   https://127.0.0.1:8741/ui" in r.stdout


def test_in_a_terminal_the_person_can_keep_the_proposed_name(env):
    r = first_install(env, answer="\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Name for this node [ai-node-testbox]" in r.stdout
    assert 'name: "ai-node-testbox"' in (env.root / "config.yaml").read_text() and "node name:       ai-node-testbox" in r.stdout


def test_in_a_terminal_the_person_can_choose_another_name_and_the_service_restarts(env):
    r = first_install(env, answer="studio.pc-3\n")
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = (env.root / "config.yaml").read_text()
    assert 'name: "studio.pc-3"' in cfg and "ai-node-testbox" not in cfg
    assert "node name:       studio.pc-3" in r.stdout
    assert env.calls().count("systemctl restart ainode.service") >= 1


@pytest.mark.parametrize("bad", ["two words", 'quo"te', "x" * 65, "a;b", "$(id)"])
def test_a_bad_name_is_refused_and_the_proposal_is_kept(env, bad):
    r = first_install(env, answer=bad + "\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'name: "ai-node-testbox"' in (env.root / "config.yaml").read_text()
    assert "is not a valid name" in r.stderr


def test_the_name_is_not_asked_with_yes_or_with_name_or_on_a_second_run(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert "Name for this node" not in r.stdout
    again = first_install(env, answer="other\n")                # the config exists now: not a first install
    assert "Name for this node" not in again.stdout and 'name: "ai-node-testbox"' in (env.root / "config.yaml").read_text()


def test_dry_run_says_it_will_propose_the_name(env):
    r = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", uid="1000")
    assert "propose the node name ai-node-testbox" in r.stdout and "/ui" in r.stdout


# ── shell access for an AI ───────────────────────────────────────────────────────────────────────
def test_shell_access_is_off_unless_the_person_says_yes(env):
    r = first_install(env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Let an AI assistant run commands on this machine" in r.stdout
    assert not any(c.startswith("ainode shell") for c in env.calls())
    assert "shell_access:" not in (env.root / "config.yaml").read_text() and "shell access:    off" in r.stdout


def test_yes_runs_ainode_shell_enable_which_asks_for_the_word_itself(env):
    r = first_install(env, shell_answer="y\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(c.startswith("ainode shell --enable --config ") for c in env.calls())
    assert "shell access:    ON" in r.stdout and env.calls().count("systemctl restart ainode.service") >= 1


def test_shell_access_is_never_asked_with_yes_or_without_a_token(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert "Let an AI assistant" not in r.stdout and "shell access:    off" in r.stdout


# ── the restart rule ─────────────────────────────────────────────────────────────────────────────
def rule_lines(env):
    text = (env.sudoers / "ainode-restart").read_text()
    return [ln for ln in text.splitlines() if ln and not ln.startswith("#")]


def test_the_restart_rule_is_off_by_default(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert r.returncode == 0 and not (env.sudoers / "ainode-restart").exists()


def test_the_flag_installs_one_line_for_one_command_checked_with_visudo(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-restart-rule")
    assert r.returncode == 0, r.stdout + r.stderr
    f = env.sudoers / "ainode-restart"
    (line,) = rule_lines(env)
    user, rest = line.split(" ", 1)
    assert rest.startswith("ALL=(root) NOPASSWD: ") and rest.endswith(" restart ainode.service")
    assert "*" not in line and "," not in line                                     # no wildcard, one command
    assert oct(f.stat().st_mode & 0o777) == "0o440" and "visudo -c -f" in "\n".join(env.calls())


def test_the_restart_rule_is_not_rewritten_on_a_second_run_and_stays_without_the_flag(env):
    env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-restart-rule")
    before = (env.sudoers / "ainode-restart").read_text()
    again = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert again.returncode == 0 and (env.sudoers / "ainode-restart").read_text() == before and "already in place" in again.stdout


def test_a_restart_file_that_visudo_rejects_is_never_installed(env):
    env.visudo_fails = True
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-restart-rule")
    assert r.returncode != 0 and not (env.sudoers / "ainode-restart").exists()


def test_a_foreign_restart_file_is_not_touched(env):
    env.sudoers.mkdir(parents=True)
    (env.sudoers / "ainode-restart").write_text("mine\n")
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-restart-rule")
    assert r.returncode != 0 and (env.sudoers / "ainode-restart").read_text() == "mine\n"


def test_dry_run_plans_it_and_writes_nothing(env):
    r = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--name", "n1", "--with-restart-rule", uid="1000")
    assert "ainode-restart" in r.stdout and not env.sudoers.exists()


def test_uninstall_removes_the_restart_rule(env):
    env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-restart-rule")
    assert env.run("--uninstall").returncode == 0 and not (env.sudoers / "ainode-restart").exists()


def test_in_a_terminal_it_is_asked_only_after_shell_access_and_a_yes_writes_it(env):
    r = first_install(env, shell_answer="y\n", restart_answer="y\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "without a password (only: systemctl restart ainode.service" in r.stdout and len(rule_lines(env)) == 1


def test_in_a_terminal_a_no_leaves_the_rule_out(env):
    r = first_install(env, shell_answer="y\n", restart_answer="n\n")
    assert r.returncode == 0 and not (env.sudoers / "ainode-restart").exists()
    off = first_install(env)                                                          # no shell access: the question is not even asked
    assert "restart this node" not in off.stdout


# ── the SMART rule ───────────────────────────────────────────────────────────────────────────────
def smart_lines(env):
    return [ln for ln in (env.sudoers / "ainode-smart").read_text().splitlines() if ln and not ln.startswith("#")]


def test_the_smart_rule_is_off_by_default(env):
    assert env.run("--yes", "--bind", "127.0.0.1", "--port", "8741").returncode == 0 and not (env.sudoers / "ainode-smart").exists()


def test_the_flag_writes_one_exact_line_per_whole_disk_and_none_for_partitions(env):
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-smart-rule")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = smart_lines(env)
    assert [ln.rsplit(" ", 1)[1] for ln in lines] == ["/dev/sda", "/dev/nvme0n1"]
    assert all(ln.split(" ", 1)[1].startswith("ALL=(root) NOPASSWD: ") and " -H /dev/" in ln and "*" not in ln for ln in lines)
    assert oct((env.sudoers / "ainode-smart").stat().st_mode & 0o777) == "0o440" and "visudo -c -f" in "\n".join(env.calls())


def test_without_smartctl_the_flag_stops_and_writes_nothing(env):
    (env.bin / "smartctl").unlink()
    if shutil.which("smartctl", path=f"{env.bin}:/usr/bin:/bin"):
        pytest.skip("a real smartctl is installed in /usr/bin")
    r = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-smart-rule")
    assert r.returncode != 0 and "smartmontools" in r.stderr and not (env.sudoers / "ainode-smart").exists()


def test_a_foreign_smart_file_is_not_touched_and_a_rejected_one_is_not_installed(env):
    env.sudoers.mkdir(parents=True)
    (env.sudoers / "ainode-smart").write_text("mine\n")
    assert env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-smart-rule").returncode != 0 and (env.sudoers / "ainode-smart").read_text() == "mine\n"
    (env.sudoers / "ainode-smart").unlink()
    env.visudo_fails = True
    assert env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-smart-rule").returncode != 0 and not (env.sudoers / "ainode-smart").exists()


def test_smart_rule_second_run_dry_run_and_uninstall(env):
    env.run("--yes", "--bind", "127.0.0.1", "--port", "8741", "--with-smart-rule")
    again = env.run("--yes", "--bind", "127.0.0.1", "--port", "8741")
    assert "already in place" in again.stdout
    assert env.run("--uninstall").returncode == 0 and not (env.sudoers / "ainode-smart").exists()
    dry = env.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--name", "n1", "--with-smart-rule", uid="1000")
    assert "ainode-smart" in dry.stdout and not (env.sudoers / "ainode-smart").exists()

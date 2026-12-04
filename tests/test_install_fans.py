"""install.sh --with-fans: the daemon, its unit and an example configuration go where only root can write; nothing is enabled or started; yours is never rewritten."""
import shutil

import pytest

from test_install_sh import REPO, Env, install

SBIN = "ainode-fans"


@pytest.fixture
def fenv(tmp_path):
    e = Env(tmp_path)
    shutil.copytree(REPO / "fans", e.root / "fans")
    e.systemd.mkdir()
    e.systemd.chmod(0o755)                             # like /etc/systemd/system: the safety check refuses a directory others can write
    e.conf = tmp_path / "etc" / "ainode-fans.toml"
    e.conf.parent.mkdir()
    e.conf.parent.chmod(0o755)
    return e


def run(e, *args, **kw):
    return install(e, *args, extra_env={"AINODE_FANS_CONF": str(e.conf)}, **kw)


def test_off_by_default(fenv):
    assert run(fenv).returncode == 0
    assert not (fenv.helper_dir / SBIN).exists() and not (fenv.systemd / "ainode-fans.service").exists() and not fenv.conf.exists()


def test_the_flag_installs_the_daemon_the_unit_and_an_example_and_starts_nothing(fenv):
    r = run(fenv, "--with-fans")
    assert r.returncode == 0, r.stdout + r.stderr
    daemon = fenv.helper_dir / SBIN
    assert daemon.read_bytes() == (REPO / "fans" / "ainode-fans").read_bytes() and oct(daemon.stat().st_mode & 0o777) == "0o755"
    assert (fenv.systemd / "ainode-fans.service").read_bytes() == (REPO / "fans" / "ainode-fans.service").read_bytes()
    assert oct(fenv.conf.stat().st_mode & 0o777) == "0o644"
    assert "NOT started" in r.stdout and not any("ainode-fans" in c and ("enable" in c or "start" in c) for c in fenv.calls())


def test_a_configuration_you_edited_is_never_rewritten(fenv):
    run(fenv, "--with-fans")
    fenv.conf.write_text("# Managed by AI-Launcher-Pro install.sh\n# mine\n")
    again = run(fenv, "--with-fans")
    assert again.returncode == 0 and fenv.conf.read_text().endswith("# mine\n") and "yours" in again.stdout


def test_a_second_run_changes_nothing(fenv):
    run(fenv, "--with-fans")
    again = run(fenv)                                  # without the flag too: an earlier install of the daemon keeps it up to date
    assert "the fan daemon" in again.stdout and "already in place" in again.stdout


def test_a_foreign_file_in_the_way_is_not_touched(fenv):
    (fenv.helper_dir / SBIN).write_text("someone else's\n")
    r = run(fenv, "--with-fans")
    assert r.returncode != 0 and (fenv.helper_dir / SBIN).read_text() == "someone else's\n"


def test_a_daemon_that_does_not_carry_the_marker_is_not_installed(fenv):
    (fenv.root / "fans" / "ainode-fans").write_text("#!/usr/bin/python3 -I\nprint('no marker')\n")
    r = run(fenv, "--with-fans")
    assert r.returncode != 0 and "marker" in r.stderr and not (fenv.helper_dir / SBIN).exists()


def test_dry_run_writes_nothing(fenv):
    r = fenv.run("--dry-run", "--bind", "127.0.0.1", "--port", "8741", "--name", "n1", "--with-fans", uid="1000", extra_env={"AINODE_FANS_CONF": str(fenv.conf)})
    assert "ainode-fans" in r.stdout and not (fenv.helper_dir / SBIN).exists() and not fenv.conf.exists()


def test_uninstall_removes_the_daemon_and_the_unit_but_keeps_your_configuration(fenv):
    run(fenv, "--with-fans")
    r = fenv.run("--uninstall", extra_env={"AINODE_FANS_CONF": str(fenv.conf)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (fenv.helper_dir / SBIN).exists() and not (fenv.systemd / "ainode-fans.service").exists() and fenv.conf.exists()

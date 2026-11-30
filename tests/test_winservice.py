"""The Windows service's supervisor, tested on Linux with ordinary child processes. The Service Control Manager part (ctypes) needs Windows and is not run here."""
import os
import re
import sys
import threading
import time
from pathlib import Path

from ainode import winservice
from ainode.winservice import Supervisor

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def wait_for(predicate, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_a_child_that_keeps_dying_is_restarted_with_growing_pauses(tmp_path):
    pauses = []

    def fake_sleep(seconds):
        pauses.append(seconds)
        if len(pauses) == 4:
            sup.stop()
    sup = Supervisor([PY, "-c", "import sys; sys.exit(3)"], tmp_path / "service.log", sleep=fake_sleep)
    assert sup.run() == 0
    assert pauses == [2, 5, 10, 30] and sup.starts == 4
    log = (tmp_path / "service.log").read_text()
    assert "node exited with code 3" in log and "starting it again in 30s" in log


def test_a_child_that_lived_long_enough_resets_the_pauses(tmp_path):
    pauses = []
    sup = Supervisor([PY, "-c", "import sys; sys.exit(1)"], tmp_path / "s.log", healthy_after=0.0, sleep=lambda s: (pauses.append(s), len(pauses) == 3 and sup.stop()))
    sup.run()
    assert pauses == [2, 2, 2]                                         # every run counted as healthy: the pause never grows


def test_stop_ends_a_running_child_and_run_returns(tmp_path):
    sup = Supervisor([PY, "-c", "import time; print('up', flush=True); time.sleep(120)"], tmp_path / "s.log", grace=5.0)
    result = []
    t = threading.Thread(target=lambda: result.append(sup.run()))
    t.start()
    assert wait_for(lambda: sup.starts == 1 and "up" in (tmp_path / "s.log").read_text())
    child = sup._child
    sup.stop()
    t.join(15)
    assert not t.is_alive() and result == [0]
    assert child.poll() is not None                                    # the child is gone, not left running
    assert sup.starts == 1                                             # and it was not started again


def test_what_the_child_prints_goes_to_the_log_and_an_old_log_is_rotated(tmp_path, monkeypatch):
    log = tmp_path / "logs" / "service.log"
    log.parent.mkdir()
    log.write_bytes(b"x" * 50)
    monkeypatch.setattr(winservice, "LOG_LIMIT_BYTES", 10)
    sup = Supervisor([PY, "-c", "print('hello from the node')"], log, sleep=lambda s: sup.stop())
    sup.run()
    assert "hello from the node" in log.read_text()
    assert (tmp_path / "logs" / "service.log.1").read_bytes() == b"x" * 50


def test_the_child_runs_the_node_from_the_venv_site_packages_under_the_base_python(tmp_path):
    config = tmp_path / "config.yaml"
    sup = winservice.supervisor_for(config, target=tmp_path)
    assert sup.command[0] == sys.executable and sup.command[1] == "-c"
    assert sup.command[-2] == str(config.resolve()) and sup.command[-1] == str(winservice.site_packages_of(tmp_path))
    assert "main(['serve', '--config', sys.argv[1]])" in sup.command[2] and "site.addsitedir(sys.argv[2])" in sup.command[2]
    assert sup.log_path == config.resolve().parent / "service.log"


def test_the_child_code_really_starts_the_serve_command(tmp_path):
    """Run the child code against a missing config: `ainode serve` must answer itself (exit code 2, 'not starting'), proving the import and the call work."""
    import subprocess
    r = subprocess.run(winservice.child_command(tmp_path / "missing.yaml", REPO / "src"), capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if p)})
    assert r.returncode == 2 and "not starting" in r.stderr


def test_a_pth_file_in_the_site_packages_is_honoured_as_pywin32_needs(tmp_path):
    """Regression (NODE_B): with PYTHONPATH the child could not `import pywintypes`, because pywin32's .pth was never read. addsitedir reads it."""
    import subprocess
    site_dir, lib = tmp_path / "site-packages", tmp_path / "pywin32_lib"
    site_dir.mkdir()
    lib.mkdir()
    (lib / "pthmod.py").write_text("VALUE = 'found through the .pth'\n")
    (site_dir / "pywin32.pth").write_text(f"{lib}\n")
    code = "import sys, site; site.addsitedir(sys.argv[1]); import pthmod; print(pthmod.VALUE)"
    ok = subprocess.run([sys.executable, "-c", code, str(site_dir)], capture_output=True, text=True, timeout=30)
    assert ok.stdout.strip() == "found through the .pth"
    with_path = subprocess.run([sys.executable, "-c", "import pthmod"], capture_output=True, text=True, timeout=30, env={**os.environ, "PYTHONPATH": str(site_dir)})
    assert with_path.returncode != 0                                    # what the first version did: the .pth is ignored
    assert "site.addsitedir(sys.argv[2])" in winservice.CHILD_CODE


def test_the_entry_point_needs_exactly_one_config_argument(capsys):
    assert winservice.main([]) == 2 and "usage" in capsys.readouterr().err
    assert winservice.main(["a", "b"]) == 2


def test_the_service_script_puts_the_venv_first_and_hands_over():
    text = (REPO / "scripts" / "ainode_service.py").read_text()
    assert 'site.addsitedir(os.path.join(TARGET, "venv", "Lib", "site-packages"))' in text and "winservice.main(sys.argv[1:])" in text


def test_the_installer_has_the_service_option_and_keeps_the_task_until_the_service_answers():
    text = (REPO / "scripts" / "install.ps1").read_text()
    assert "[switch] $AsService" in text and "New-Service" in text and "delayed-auto" in text and "restart/60000" in text
    assert re.search(r"Test-Admin\)\) \{ throw \"-AsService needs PowerShell run as administrator", text)
    service_step = text[text.index("# 7a."):text.index("# 7. scheduled task")]
    assert service_step.index("/health") < service_step.index("Unregister-ScheduledTask")          # the task goes only after the service answered
    assert "Start-ScheduledTask" in service_step                                                    # and comes back if the service did not
    assert "Remove-NodeService" in text[text.index("if ($Uninstall)"):text.index("if (-not $Bind)")]


def test_the_zip_carries_the_service_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bwz", REPO / "scripts" / "build_windows_zip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "scripts/ainode_service.py" in mod.COPY_FILES and (REPO / "scripts" / "ainode_service.py").is_file()


def test_the_installer_installs_from_pypi_when_there_are_no_wheels_and_from_the_wheels_otherwise():
    text = (REPO / "scripts" / "install.ps1").read_text()
    assert '$Offline = Test-Path $Wheels' in text and '"--no-index", "--find-links"' in text
    assert text.count("@PipSource") == 2 and "--no-index" not in text.replace('"--no-index", "--find-links"', "")          # no hard-coded --no-index left
    assert "'.git'" in text and "'dist'" in text                                                          # a clone is copied without its history


def test_install_bat_elevates_asks_the_address_and_runs_the_service_install():
    raw = (REPO / "install.bat").read_bytes()
    text = raw.decode()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")                                       # cmd.exe wants CRLF
    assert "net session" in text and "-Verb RunAs" in text and "-AsService -Ask" in text and "pause" in text
    ps1 = (REPO / "scripts" / "install.ps1").read_text()
    assert "[switch] $Ask" in ps1 and "Read-Host" in ps1
    import importlib.util
    spec = importlib.util.spec_from_file_location("bwz2", REPO / "scripts" / "build_windows_zip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "install.bat" in mod.COPY_FILES


def test_install_ps1_accepts_every_private_range_and_nothing_else():
    """The -Bind check is a regex in the script: a 10.x address once failed it because 10/8 has three free octets, not two."""
    import re
    text = (REPO / "scripts" / "install.ps1").read_text()
    pattern = re.search(r"\$Bind -notmatch '([^']+)'", text).group(1)
    for ok in ("10.1.0.119", "10.0.0.1", "172.16.0.5", "172.31.255.1", "172.16.1.15", "100.64.0.1", "100.127.1.1"):
        assert re.match(pattern, ok), ok
    for bad in ("8.8.8.8", "172.32.0.1", "172.15.0.1", "100.128.0.1", "100.63.0.1", "11.0.0.1", "192.169.0.1", "10.1.0", "10.1.0.1.5"):
        assert not re.match(pattern, bad), bad

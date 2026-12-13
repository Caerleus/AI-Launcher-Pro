"""Windows: the token file is restricted with icacls, and shell_run builds a UTF-8 PowerShell line (checked on Linux, no Windows needed)."""
from __future__ import annotations

from ainode import tokens, winsys


def test_shell_argv_is_powershell_with_utf8_head_and_the_command_last():
    argv = winsys.shell_argv("Get-Date")
    assert argv[0] == "powershell.exe" and "-NonInteractive" in argv
    assert argv[-1].startswith("chcp 65001") and argv[-1].endswith("Get-Date")


def test_private_file_command_drops_inheritance_and_grants_user_and_system():
    cmd = winsys.private_file_command(r"C:\Users\g\AppData\Local\AI-Launcher-Pro\token.txt", r"PC\g")
    assert cmd[0] == "icacls.exe" and "/inheritance:r" in cmd
    assert r"PC\g:(F)" in cmd and "SYSTEM:(F)" in cmd


def test_token_file_is_restricted_when_written_on_windows(tmp_path, monkeypatch):
    calls = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(tokens, "_WINDOWS", True)
    monkeypatch.setenv("USERNAME", "giuseppe")
    monkeypatch.setenv("USERDOMAIN", "WINBOX")
    monkeypatch.setattr(tokens.subprocess, "run", lambda argv, **kw: calls.append(argv) or Done())
    target = tmp_path / "token.txt"
    tokens._write_private(target, "secret\n", exclusive=True)
    assert target.read_text() == "secret\n"
    assert calls and calls[0][0] == "icacls.exe" and calls[0][1] == str(target)
    assert r"WINBOX\giuseppe:(F)" in calls[0]


def test_a_failing_icacls_does_not_stop_the_token_from_being_written(tmp_path, monkeypatch):
    monkeypatch.setattr(tokens, "_WINDOWS", True)
    monkeypatch.setattr(tokens.subprocess, "run", lambda argv, **kw: (_ for _ in ()).throw(OSError("no icacls")))
    target = tmp_path / "token.txt"
    tokens._write_private(target, "secret\n", exclusive=True)
    assert target.read_text() == "secret\n"


def test_installer_warns_about_a_public_network_and_can_switch_it():
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "scripts" / "install.ps1").read_text()
    assert "[switch] $SetPrivate" in text
    assert "Get-NetConnectionProfile -InterfaceIndex" in text and "Set-NetConnectionProfile -InterfaceIndex" in text
    assert text.index("6b.") > text.index("# 6. firewall") and text.index("6b.") < text.index("# 7a.")


def test_installer_has_no_variable_followed_by_a_colon_in_a_string():
    """PowerShell reads "$Name:" as a scope-qualified variable and refuses to parse the script: use "${Name}:"."""
    import re
    from pathlib import Path

    scripts = Path(__file__).resolve().parent.parent / "scripts"
    bad = []
    for path in scripts.glob("*.ps1"):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for match in re.finditer(r'\$([A-Za-z_]\w*):(?![A-Za-z_])', line):
                bad.append(f"{path.name}:{number}: {match.group(0)}")
    assert not bad, "write ${Name}: instead of $Name: -> " + "; ".join(bad)

"""The package must import where the POSIX-only modules do not exist (Windows). Simulated on Linux by blocking them in a child process."""
import subprocess
import sys
import textwrap

BLOCK = textwrap.dedent("""
    import importlib.abc, sys
    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in {"fcntl", "pwd", "termios", "grp"}:
                raise ImportError(f"{name} is not available on this platform (simulated)")
            return None
    sys.meta_path.insert(0, _Block())
    import ainode.cli, ainode.service, ainode.server, ainode.identity, ainode.recipes, ainode.tokens, ainode.config
    print("IMPORT_OK")
""")


def test_package_imports_without_fcntl_and_pwd():
    r = subprocess.run([sys.executable, "-c", BLOCK], capture_output=True, text=True, timeout=120)
    assert "IMPORT_OK" in r.stdout, r.stderr


def test_identity_reads_no_addresses_without_fcntl(monkeypatch):
    from ainode import identity
    monkeypatch.setattr(identity, "fcntl", None)
    assert identity._ipv4_from_ioctl(["eth0"]) == {}


def test_token_write_works_without_fchmod(tmp_path, monkeypatch):
    import os
    from ainode import tokens
    monkeypatch.delattr(os, "fchmod", raising=False)
    target = tmp_path / "t.txt"
    tokens._write_private(target, "secret\n", exclusive=True)
    assert target.read_text() == "secret\n"

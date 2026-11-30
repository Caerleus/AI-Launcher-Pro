"""The offline Linux bundle: built without wheels here (no network in tests); its content and install.sh's offline path are checked."""
import importlib.util
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("blb", REPO / "scripts" / "build_linux_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_bundle_carries_the_source_and_an_executable_install_sh(tmp_path):
    mod = load()
    out = mod.build(tmp_path / "b.tar.gz", "3.12", with_wheels=False)
    with tarfile.open(out) as tar:
        members = {m.name: m for m in tar.getmembers()}
    top = next(iter(members)).split("/")[0]
    assert f"{top}/install.sh" in members and members[f"{top}/install.sh"].mode == 0o755
    assert f"{top}/src/ainode/cli.py" in members and f"{top}/helper/ainode-recipe" in members and f"{top}/pyproject.toml" in members
    assert not any("windows" in n.lower() or n.endswith(".bat") or "/tests/" in n or "/.git/" in n for n in members)
    assert all(m.mtime == mod.FIXED_TIME and m.uid == 0 for m in members.values())


def test_the_same_input_gives_the_same_bytes(tmp_path):
    mod = load()
    a = mod.build(tmp_path / "a.tar.gz", "3.12", with_wheels=False).read_bytes()
    b = mod.build(tmp_path / "b.tar.gz", "3.12", with_wheels=False).read_bytes()
    assert a == b


def test_no_windows_only_dependency_in_the_linux_wheels():
    mod = load()
    assert not any("pywin32" in d for d in mod.RUNTIME) and any(d.startswith("mcp") for d in mod.RUNTIME)
    assert "linux_x86_64" in mod.PLATFORMS and "manylinux2014_x86_64" in mod.PLATFORMS


def test_a_wrong_python_version_is_refused(capsys):
    assert load().main(["--python", "2.7"]) == 2

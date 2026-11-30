"""The Windows zip holds the source, the installer and the docs; nothing from git metadata or caches; fixed timestamps."""
import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("build_windows_zip", ROOT / "scripts" / "build_windows_zip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zip_without_wheels_has_source_installer_and_docs(tmp_path):
    mod = _load()
    out = mod.build(tmp_path / "w.zip", with_wheels=False)
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert "src/ainode/cli.py" in names
        assert "scripts/install.ps1" in names
        assert "README-WINDOWS.md" in names
        assert "config.example.yaml" in names
        assert not any(n.startswith("wheels/") for n in names)
        assert not any("__pycache__" in n or n.startswith(".git") or n.endswith(".egg-info") for n in names)
        assert {i.date_time for i in z.infolist()} == {mod.FIXED_DATE}


def test_version_is_read_from_pyproject():
    assert _load().version() == "0.2.0"

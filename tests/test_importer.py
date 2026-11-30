from pathlib import Path

import pytest
import yaml

from ainode import importer
from ainode.cli import main
from ainode.presets import load_presets

SCRIPT = Path(__file__).parent / "fixtures" / "example_launch.sh"


def test_import_writes_valid_presets(tmp_path, capsys):
    out = tmp_path / "presets"
    assert main(["import-presets", str(SCRIPT), "--out", str(out)]) == 0
    presets = load_presets(out)
    assert set(presets) == {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"}
    assert "renderD128" in capsys.readouterr().out                   # the GPU map to copy into config.yaml


def test_import_does_not_overwrite_without_asking(tmp_path, capsys):
    out = tmp_path / "presets"
    assert main(["import-presets", str(SCRIPT), "--out", str(out)]) == 0
    assert main(["import-presets", str(SCRIPT), "--out", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["import-presets", str(SCRIPT), "--out", str(out), "--overwrite"]) == 0


def test_garbage_script_is_refused(tmp_path, capsys):
    bad = tmp_path / "x.sh"
    bad.write_text("echo hello\n")
    assert main(["import-presets", str(bad), "--out", str(tmp_path / "p")]) == 1
    assert "import failed" in capsys.readouterr().err


def test_the_script_is_never_executed(tmp_path):
    marker = tmp_path / "ran"
    text = SCRIPT.read_text().replace("set -e", f"set -e\ntouch {marker}")
    importer.parse_script(text)
    assert not marker.exists()

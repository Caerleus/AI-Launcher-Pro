import copy

import pytest
import yaml

from ainode.presets import PresetError, load_presets

from conftest import EXAMPLES

GOOD = yaml.safe_load((EXAMPLES / "presets" / "example-model.yaml").read_text())


def write(tmp_path, data, name="example-model"):
    (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def test_the_example_preset_is_valid():
    presets = load_presets(EXAMPLES / "presets")
    p = presets["example-model"]
    assert p.port == 8084 and p.gpus["both"].context == 65536 and p.cache.k == "q8_0"


@pytest.mark.parametrize("change", [
    {"file": "../../etc/passwd"}, {"file": "sub/model.gguf"}, {"folders": ["relative/path"]}, {"folders": ["/srv/../etc"]},
    {"port": 80}, {"context": 10}, {"id": "Bad Id"}, {"image": "bad image; rm"}, {"gpus": {"left": {}}},
    {"surprise": 1}, {"args": ["ok", "a\x00b"]},
])
def test_invalid_presets_are_rejected(tmp_path, change):
    data = {**copy.deepcopy(GOOD), **change}
    write(tmp_path, data, name=data["id"] if data["id"].islower() and " " not in data["id"] else "example-model")
    with pytest.raises(PresetError):
        load_presets(tmp_path)


def test_id_must_match_file_name(tmp_path):
    write(tmp_path, GOOD, name="other-name")
    with pytest.raises(PresetError, match="must match the file name"):
        load_presets(tmp_path)


def test_empty_directory_is_fine(tmp_path):
    assert load_presets(tmp_path) == {}

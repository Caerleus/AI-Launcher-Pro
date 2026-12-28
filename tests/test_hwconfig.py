"""`ainode hardware`: the GPUs of this machine written into config.yaml, without moving the cards the presets use."""
import pytest
import yaml

from ainode import hwconfig
from ainode.config import ConfigError, load_config
from ainode.launcher import BadRequest
from conftest import write_config


def amd(render, card=None, pci="0000:03:00.0", usable=True):
    return {"render_node": render, "card_node": card, "pci_address": pci, "vendor": "AMD", "vendor_id": "1002", "device_id": "67df",
            "driver": "amdgpu", "integrated": None, "backends": ["rocm"], "suggested_backend": "rocm" if usable else None,
            "usable": usable, "reason": "ok" if usable else "no driver"}


def nvidia(render, pci):
    return {"render_node": render, "card_node": None, "pci_address": pci, "vendor": "NVIDIA", "vendor_id": "10de", "device_id": "2204",
            "driver": "nvidia", "integrated": None, "backends": ["nvidia"], "suggested_backend": "nvidia", "usable": True, "reason": "ok"}


def test_a_card_a_preset_uses_keeps_its_number_and_a_new_card_gets_the_next():
    gpus, result = hwconfig.plan({"0": ["/dev/dri/renderD128"]}, [amd("/dev/dri/renderD128"), amd("/dev/dri/renderD129", pci="0000:04:00.0")])
    assert gpus["0"] == ["/dev/dri/renderD128"]                       # the preset's card did not move
    assert gpus["1"] == {"backend": "rocm", "devices": ["/dev/dri/renderD129"]}
    assert result.changed and result.kept and not result.missing


def test_a_card_node_the_kernel_renumbered_is_followed_and_the_card_keeps_its_number():
    raw = {"0": {"backend": "rocm", "devices": ["/dev/dri/card1", "/dev/dri/renderD128"]},
           "1": {"backend": "rocm", "devices": ["/dev/dri/card0", "/dev/dri/renderD129"]}}      # card0 went away when a card was moved: the render nodes did not change
    gpus, result = hwconfig.plan(raw, [amd("/dev/dri/renderD128", "/dev/dri/card1", pci="0000:0b:00.0"), amd("/dev/dri/renderD129", "/dev/dri/card2", pci="0000:43:00.0")])
    assert gpus["0"] == raw["0"]                                                                # a card whose card node is right is not touched
    assert gpus["1"] == {"backend": "rocm", "devices": ["/dev/dri/card2", "/dev/dri/renderD129"]}
    assert result.changed and len(result.updated) == 1 and "card0 -> /dev/dri/card2" in result.updated[0] and len(result.kept) == 1
    assert not result.missing and not result.added


def test_a_card_node_is_followed_in_the_list_form_and_other_devices_are_kept():
    gpus, result = hwconfig.plan({"0": ["/dev/dri/card0", "/dev/dri/renderD128", "/dev/kfd"]}, [amd("/dev/dri/renderD128", "/dev/dri/card3")])
    assert gpus["0"] == ["/dev/dri/card3", "/dev/dri/renderD128", "/dev/kfd"]
    assert result.changed


def test_a_card_written_without_a_card_node_or_found_without_one_is_left_alone():
    gpus, result = hwconfig.plan({"0": ["/dev/dri/renderD128"]}, [amd("/dev/dri/renderD128", "/dev/dri/card1")])
    assert gpus["0"] == ["/dev/dri/renderD128"] and not result.changed                          # written without a card node: stays so
    gpus2, result2 = hwconfig.plan({"0": ["/dev/dri/renderD128"]}, [amd("/dev/dri/renderD128")])
    assert gpus2["0"] == ["/dev/dri/renderD128"] and not result2.changed


def test_write_follows_a_moved_card_node_once_and_a_second_run_changes_nothing(tmp_path):
    path = write_config(tmp_path, gpus={"0": {"backend": "rocm", "devices": ["/dev/dri/card0", "/dev/dri/renderD128"]}})
    found = [amd("/dev/dri/renderD128", "/dev/dri/card2")]
    first = hwconfig.write(path, found)
    assert first.changed and first.updated and first.backup and first.backup.exists()
    assert load_config(path).gpus["0"] == ("/dev/dri/card2", "/dev/dri/renderD128")
    before = path.read_text(encoding="utf-8")
    again = hwconfig.write(path, found)
    assert not again.changed and again.backup is None and path.read_text(encoding="utf-8") == before


def test_a_card_that_is_gone_keeps_its_number_is_marked_and_comes_back():
    here, both = [amd("/dev/dri/renderD128")], [amd("/dev/dri/renderD128"), amd("/dev/dri/renderD130", pci="0000:46:00.0")]
    gpus, result = hwconfig.plan({"0": ["/dev/dri/renderD128"], "1": ["/dev/dri/renderD130"]}, here)
    assert gpus == {"0": ["/dev/dri/renderD128"], "1": {"backend": "rocm", "devices": ["/dev/dri/renderD130"], "installed": False}}
    assert result.changed and result.missing == ["1: /dev/dri/renderD130"] and result.marked == ["1: not installed"]
    again, result = hwconfig.plan(gpus, here)
    assert again == gpus and not result.changed and result.missing == ["1: /dev/dri/renderD130"]
    back, result = hwconfig.plan(gpus, both)
    assert back["1"] == {"backend": "rocm", "devices": ["/dev/dri/renderD130"]} and result.changed and result.marked == ["1: back"] and not result.missing


def test_the_mark_is_written_and_nothing_runs_on_a_card_that_is_not_there(make_service, tmp_path):
    svc = make_service(gpus={"0": ["/dev/dri/renderD128"], "1": {"backend": "rocm", "devices": ["/dev/dri/renderD130"], "installed": False}, "2": ["/dev/dri/renderD129"]})
    assert svc.config.absent_cards() == {"1"}
    assert svc.launcher._cards("both") == ("0", "2") and svc.launcher._cards("2") == ("2",)
    for choice in ("1", "0,1"):
        with pytest.raises(BadRequest, match="GPU 1 is not installed"):
            svc.launcher._cards(choice)
    row = next(g for g in svc.node_status()["gpus"] if g["card"] == "1")
    assert row["available"] is False and row["installed"] is False
    assert not [w for w in svc.node_status()["warnings"] if "GPU 1" in w]
    f = tmp_path / "hw.yaml"
    f.write_text(hwconfig.render_block({"1": {"backend": "rocm", "devices": ["/dev/dri/renderD130"], "installed": False}}, []))
    assert yaml.safe_load(f.read_text())["gpus"]["1"]["installed"] is False


def test_nvidia_cards_are_numbered_by_pci_address_and_a_known_index_is_kept():
    gpus, result = hwconfig.plan({"0": {"backend": "nvidia", "index": 0}},
                                 [nvidia("/dev/dri/renderD131", "0000:02:00.0"), nvidia("/dev/dri/renderD130", "0000:01:00.0")])
    assert gpus["0"] == {"backend": "nvidia", "index": 0}
    assert gpus["1"] == {"backend": "nvidia", "index": 1}             # the card at 0000:02 is index 1, as nvidia-smi numbers it
    assert result.changed


def test_a_card_that_is_not_usable_is_only_a_note():
    gpus, result = hwconfig.plan({}, [amd("/dev/dri/renderD128", usable=False)])
    assert gpus == {}
    assert result.notes and "NOT USABLE" in result.notes[0]


def test_write_replaces_the_hand_written_gpus_and_keeps_the_rest_of_the_file(tmp_path):
    path = write_config(tmp_path, gpus={"0": ["/dev/dri/renderD128"]})
    result = hwconfig.write(path, [amd("/dev/dri/renderD128"), amd("/dev/dri/renderD129", pci="0000:04:00.0")])
    text = path.read_text(encoding="utf-8")
    assert text.count("\ngpus:") + text.startswith("gpus:") == 1            # one gpus key, never two (a duplicate would not load)
    assert hwconfig.BEGIN in text and hwconfig.END in text
    assert "name: test-node" in text                                        # the rest of the file is kept
    assert result.changed and result.backup and result.backup.exists()
    loaded = load_config(path)
    assert set(loaded.gpus) == {"0", "1"}


def test_a_second_run_changes_nothing_and_makes_no_second_backup(tmp_path):
    path = write_config(tmp_path, gpus={"0": ["/dev/dri/renderD128"]})
    found = [amd("/dev/dri/renderD128"), amd("/dev/dri/renderD129", pci="0000:04:00.0")]
    hwconfig.write(path, found)
    before = path.read_text(encoding="utf-8")
    again = hwconfig.write(path, found)
    assert not again.changed and again.backup is None
    assert path.read_text(encoding="utf-8") == before
    assert len(list(tmp_path.glob("config.yaml.bak-*"))) == 1


def test_a_dry_run_writes_nothing(tmp_path):
    path = write_config(tmp_path, gpus={"0": ["/dev/dri/renderD128"]})
    before = path.read_text(encoding="utf-8")
    result = hwconfig.write(path, [amd("/dev/dri/renderD128"), amd("/dev/dri/renderD129", pci="0000:04:00.0")], dry_run=True)
    assert result.changed and result.backup is None
    assert path.read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob("config.yaml.bak-*"))


def test_a_block_that_would_not_load_is_refused_and_the_file_is_unchanged(tmp_path):
    path = write_config(tmp_path, gpus={"0": ["/dev/dri/renderD128"]})
    path.write_text(path.read_text(encoding="utf-8") + "\nui_control: maybe\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="config.yaml is unchanged"):
        hwconfig.write(path, [amd("/dev/dri/renderD129", pci="0000:04:00.0")])
    assert path.read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob(".*hardware-tmp"))


def test_no_gpu_and_nothing_configured_writes_an_empty_block():
    assert hwconfig.render_block({}, []) == f"{hwconfig.BEGIN}\ngpus: {{}}\n{hwconfig.END}\n"


def test_the_written_block_reads_back_as_the_same_mapping(tmp_path):
    path = write_config(tmp_path, gpus={})
    hwconfig.write(path, [amd("/dev/dri/renderD128", card="/dev/dri/card1")])
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["gpus"] == {"0": {"backend": "rocm", "devices": ["/dev/dri/card1", "/dev/dri/renderD128"]}}


def test_the_service_action_moves_a_hand_written_gpus_once_then_changes_nothing(make_service):
    svc = make_service(gpus={"0": ["/dev/dri/renderD128"]})         # an empty machine: the configured card is not here
    first = svc.hardware_update()
    assert first["changed"] is True and first["backup"]               # the hand-written gpus became the managed block
    assert first["missing"] == ["0: /dev/dri/renderD128"]             # kept in the file, reported, never removed
    second = svc.hardware_update()
    assert second["changed"] is False
    assert second["note"] == "Hardware is already up to date: nothing changed."


def test_the_command_dry_run_then_write(tmp_path, hermetic_machine, capsys):
    from ainode import cli
    path = write_config(tmp_path, gpus={})
    before = path.read_text(encoding="utf-8")
    assert cli.main(["hardware", "--config", str(path)]) == 0          # dry run: nothing written
    assert path.read_text(encoding="utf-8") == before
    assert "Nothing written" in capsys.readouterr().out or "already up to date" in capsys.readouterr().out
    assert cli.main(["hardware", "--config", str(path), "--write"]) == 0
    assert hwconfig.BEGIN in path.read_text(encoding="utf-8")
    assert cli.main(["hardware", "--config", str(tmp_path / "nope.yaml")]) == 1  # a missing file: a message, not a crash

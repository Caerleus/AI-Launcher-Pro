"""Which card is which: everything the node says about a configured card must be about that card, whatever the kernel or rocm-smi numbered it today."""
import pytest

from ainode import gpuarch, gpuid
from ainode.gpubackends import ROCM_QUERY, RocmBackend, read_sysfs_gpu
from ainode.hardware import parse_rocm_smi

from conftest import FakeExecutor, ok
from test_pciemon import put

GPUS = {"0": ("/dev/dri/card1", "/dev/dri/renderD128"), "1": ("/dev/dri/card0", "/dev/dri/renderD129"), "2": ("/dev/dri/card2", "/dev/dri/renderD130")}
SLOTS = {"0": "0000:0b:00.0", "1": "0000:43:00.0", "2": "0000:46:00.0"}


def machine(sys, nodes):
    """/sys with one device per address and the DRM nodes given as {node name: address}."""
    for i, address in enumerate(SLOTS.values(), 1):
        put(sys / "bus/pci/devices" / address / "mem_info_vram_total", i * 1024**3)
    for name, address in nodes.items():
        (sys / "class/drm" / name).mkdir(parents=True)
        (sys / "class/drm" / name / "device").symlink_to(sys / "bus/pci/devices" / address)
    return sys


@pytest.fixture
def renumbered(tmp_path):
    """The render nodes are the ones of config.yaml; the kernel gave card0 and card1 the other way round this time."""
    return machine(tmp_path, {"card0": SLOTS["0"], "card1": SLOTS["1"], "card2": SLOTS["2"], "renderD128": SLOTS["0"], "renderD129": SLOTS["1"], "renderD130": SLOTS["2"]})


def test_every_reader_finds_a_card_by_its_render_node(renumbered):
    assert {k: gpuid.address_of(renumbered, d) for k, d in GPUS.items()} == SLOTS
    assert {k: c["pci"] for k, c in gpuarch.cards(GPUS, renumbered).items()} == SLOTS
    assert [read_sysfs_gpu(renumbered, GPUS[k])["total_mb"] for k in "012"] == [1024, 2048, 3072]


def test_a_container_holds_the_card_of_its_render_node_only(make_service):
    gpus = {k: list(v) for k, v in GPUS.items()}
    # started before the renumbering: its card node is now written for card 1 in config.yaml
    ex = FakeExecutor(handler=lambda a: ok(a, "ainode-m\n") if a[:2] == ("docker", "ps") else ok(a, "/ainode-m|running|/dev/dri/card0 /dev/dri/renderD128 \n") if a[:2] == ("docker", "inspect") else None)
    assert make_service(ex, gpus=gpus).launcher.containers()[0].gpus == ("0",)


def rocm(make_service, sys, rows):
    text = "".join(f"GPU[{i}]\t\t: Temperature (Sensor edge) (C): {t}\nGPU[{i}]\t\t: PCI Bus: {bus}\n" for i, (bus, t) in enumerate(rows))
    config = make_service(gpus={k: list(v) for k, v in GPUS.items()}).config
    return RocmBackend(config, FakeExecutor({tuple(ROCM_QUERY): ok(ROCM_QUERY, text)}), sys).read(["0", "1", "2"])


def test_with_a_card_taken_out_the_readings_stay_with_their_card(make_service, tmp_path):
    sys = machine(tmp_path / "s", {"renderD128": SLOTS["0"], "renderD130": SLOTS["2"]})
    out = rocm(make_service, sys, [("0000:0B:00.0", 40.0), ("0000:46:00.0", 77.0)])         # rocm-smi numbers what is there: card 2 is its GPU[1]
    assert out["0"]["temperature_c"] == 40.0 and out["2"]["temperature_c"] == 77.0
    assert out["1"]["available"] is False and "matches no GPU" in out["1"]["reason"] and out["1"]["temperature_c"] is None


def test_a_card_rocm_smi_does_not_show_is_named_by_its_address(make_service, renumbered):
    out = rocm(make_service, renumbered, [("0000:0B:00.0", 40.0)])
    assert out["2"]["available"] is False and "0000:46:00.0" in out["2"]["reason"]


def test_the_power_line_of_newer_cards_is_read():
    assert parse_rocm_smi("GPU[0]\t\t: Current Socket Graphics Package Power (W): 19.0\n")["0"]["power_w"] == 19.0


def test_a_serial_of_zeros_or_none_is_no_serial(tmp_path):
    base = tmp_path / "bus/pci/devices" / SLOTS["0"]
    assert gpuid.unique_id(tmp_path, SLOTS["0"]) is None
    put(base / "unique_id", "0000000000000000")
    assert gpuid.unique_id(tmp_path, SLOTS["0"]) is None
    put(base / "unique_id", "1fc8510172df888f")
    assert gpuid.unique_id(tmp_path, SLOTS["0"]) == "1fc8510172df888f"


def test_hardware_update_says_which_card_nodes_moved(make_service, monkeypatch):
    from ainode import gpudetect
    svc = make_service()
    found = [{"render_node": f"/dev/dri/renderD{n}", "card_node": f"/dev/dri/card{c}", "pci_address": a, "vendor": "AMD", "vendor_id": "1002", "device_id": "66a1", "usable": None,
              "reason": "", "suggested_backend": "rocm"} for n, c, a in ((128, 1, "0000:0b:00.0"), (129, 0, "0000:43:00.0"))]
    monkeypatch.setattr(gpudetect, "detect", lambda *a: found)
    out = svc.dispatch("hardware_update", {}, "t")
    assert out["changed"] is True and out["updated"] == ["1: /dev/dri/card2 -> /dev/dri/card0 (render node /dev/dri/renderD129)"]

"""node_pcie as the node serves it: from the service's /sys folder, in node_status warnings, and the config keys that tune it."""
import pytest

from ainode.config import ConfigError, load_config

from conftest import write_config
from test_pciemon import counters, make_dev, put


def test_node_pcie_reads_the_services_sys_folder(make_service, hermetic_machine):
    make_dev(hermetic_machine / "sys", "0000:40:01.1", cor={"BadTLP": 4}, nonfatal=0, fatal=0)
    svc = make_service()
    out = svc.dispatch("node_pcie", {}, "test")
    assert out["available"] is True and out["devices"][0]["address"] == "0000:40:01.1" and out["devices"][0]["since_boot"]["correctable"] == 4


def test_a_machine_without_aer_says_so_instead_of_failing(make_service):
    out = make_service().dispatch("node_pcie", {}, "test")
    assert out["available"] is False and out["devices"] == []


def test_a_non_fatal_error_shows_in_node_status_warnings(make_service, hermetic_machine):
    make_dev(hermetic_machine / "sys", "0000:41:00.0", cor={"BadTLP": 0}, nonfatal=2, fatal=0)
    warnings = make_service().dispatch("node_status", {}, "test")["warnings"]
    assert any("0000:41:00.0" in w and "non-fatal" in w for w in warnings)


def test_the_samples_are_kept_in_a_file_next_to_the_config(tmp_path, make_service, hermetic_machine):
    make_dev(hermetic_machine / "sys", "0000:40:01.1", cor={"BadTLP": 1})
    assert load_config(write_config(tmp_path)).pcie_file == (tmp_path / "pcie_errors.jsonl").resolve()
    svc = make_service()
    svc.dispatch("node_pcie", {}, "test")
    assert (tmp_path / "pcie_errors.jsonl").exists()
    assert load_config(write_config(tmp_path, pcie_file="")).pcie_file is None


def test_the_threshold_is_read_from_the_config(tmp_path):
    assert load_config(write_config(tmp_path)).pcie_warn_per_hour == 20
    assert load_config(write_config(tmp_path, pcie_warn_per_hour=5)).pcie_warn_per_hour == 5


@pytest.mark.parametrize("bad", [{"pcie_warn_per_hour": 0}, {"pcie_warn_per_hour": True}, {"pcie_warn_per_hour": "20"}, {"pcie_file": 5}])
def test_bad_pcie_settings_are_refused(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, **bad))

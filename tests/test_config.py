import pytest

from ainode.cli import main
from ainode.config import ConfigError, Mode, hash_token, load_config, validate_bind_address

from conftest import write_config


@pytest.mark.parametrize("addr", ["172.16.2.20", "10.0.0.5", "172.16.4.9", "172.31.255.1", "127.0.0.1"])
def test_private_ipv4_is_accepted(addr):
    assert str(validate_bind_address(addr)) == addr


@pytest.mark.parametrize("addr", ["::1", "::", "fe80::1", "2001:db8::1",          # IPv6, in any form
                                  "0.0.0.0",                                       # every interface
                                  "8.8.8.8", "93.184.216.34", "172.32.0.1",        # public, or just outside 172.16/12
                                  "100.64.0.1",                                    # CGNAT/VPN range: decide explicitly before allowing
                                  "node.local", "", 12345])                        # not an address
def test_unsafe_or_invalid_addresses_are_rejected(addr):
    with pytest.raises(ConfigError):
        validate_bind_address(addr)


def test_daemon_refuses_to_start_on_a_bad_address(tmp_path, capsys):
    path = write_config(tmp_path, bind="0.0.0.0")
    assert main(["serve", "--config", str(path)]) == 2
    assert "not starting" in capsys.readouterr().err


def test_load_config_defaults_and_relative_paths(tmp_path):
    path = write_config(tmp_path, presets_dir=None, audit_log=None)
    cfg = load_config(path)
    assert cfg.mode is Mode.OPERATIONAL and cfg.presets_dir == tmp_path / "presets" and cfg.audit_log == tmp_path / "audit.jsonl"


@pytest.mark.parametrize("bad", [{"port": 80}, {"port": "8700"}, {"mode": "root"}, {"colour": "red"}, {"token_sha256": "abc"}])
def test_bad_settings_are_rejected(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, **bad))


def test_missing_required_setting(tmp_path):
    path = write_config(tmp_path)
    path.write_text("name: x\nport: 8700\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="bind"):
        load_config(path)


def test_token_matching(tmp_path):
    open_cfg = load_config(write_config(tmp_path))
    assert open_cfg.token_matches(None)                     # no token configured: open node
    cfg = load_config(write_config(tmp_path, token_sha256=hash_token("s3cret")))
    assert cfg.token_matches("s3cret") and not cfg.token_matches("nope") and not cfg.token_matches(None)

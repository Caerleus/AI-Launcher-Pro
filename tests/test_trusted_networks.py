"""`trusted_networks`: networks the owner declares private (typically 100.64.0.0/10 for Tailscale)."""
import ipaddress

import pytest

from ainode.cli import main, run_doctor
from ainode.config import ConfigError, hash_token, is_private_address, load_config, parse_trusted_networks, validate_bind_address

from conftest import FakeExecutor, ok, write_config

H = hash_token("t")
TAILSCALE = "100.64.0.0/10"


def cfg_of(tmp_path, **overrides):
    return load_config(write_config(tmp_path, **overrides))


def doctor(tmp_path, **overrides):
    return {c.name: c for c in run_doctor(str(write_config(tmp_path, **overrides)), FakeExecutor(), check_port=False)}


# ── an empty list (the default) behaves exactly as before ─────────────────────────────────────────
OLD_RULE = {  # address -> was it private before trusted_networks existed?
    "10.0.0.1": True, "10.255.255.255": True, "172.16.0.1": True, "172.31.255.255": True, "172.15.255.255": False, "172.32.0.1": False,
    "10.0.1.1": True, "192.169.0.1": False, "127.0.0.1": True, "127.255.255.254": True, "100.64.0.1": False, "100.127.255.254": False,
    "169.254.1.1": False, "8.8.8.8": False, "0.0.0.0": False, "255.255.255.255": False, "224.0.0.1": False,
    "::1": True, "fc00::1": True, "fd12:3456::1": True, "fe80::1": False, "2001:db8::1": False, "2606:4700::1": False, "::": False,
}


@pytest.mark.parametrize("address,expected", OLD_RULE.items())
def test_default_empty_list_classifies_every_address_as_before(address, expected):
    addr = ipaddress.ip_address(address)
    assert is_private_address(addr) is expected and is_private_address(addr, ()) is expected


def test_default_config_has_no_trusted_networks_and_rejects_tailscale(tmp_path):
    cfg = cfg_of(tmp_path)
    assert cfg.trusted_networks == () and cfg.is_private(ipaddress.ip_address("100.64.0.1")) is False
    with pytest.raises(ConfigError, match="not a private LAN address"):
        cfg_of(tmp_path, bind="100.64.1.2")
    assert doctor(tmp_path, bind="127.0.0.1", model_bind="100.64.1.2")["model ports"].status == "fail"
    assert "trusted networks" not in doctor(tmp_path)                                         # nothing to say when the list is empty


def test_explicit_empty_list_is_the_same_as_none(tmp_path):
    assert cfg_of(tmp_path, trusted_networks=[]).trusted_networks == () == cfg_of(tmp_path).trusted_networks


# ── a list changes what counts as private ─────────────────────────────────────────────────────────
def test_bind_inside_a_trusted_network_is_accepted_under_private(tmp_path):
    cfg = cfg_of(tmp_path, bind="100.64.1.2", trusted_networks=[TAILSCALE])
    assert str(cfg.bind) == "100.64.1.2" and cfg.model_address == cfg.bind                     # the default model address follows the node
    with pytest.raises(ConfigError, match="not a private LAN address"):
        cfg_of(tmp_path, bind="100.128.0.1", trusted_networks=[TAILSCALE])                     # just outside 100.64.0.0/10


def test_the_error_names_the_way_out(tmp_path):
    with pytest.raises(ConfigError, match="trusted_networks"):
        cfg_of(tmp_path, bind="100.64.1.2")


def test_model_bind_and_doctor_use_the_list(tmp_path):
    ok_ = doctor(tmp_path, bind="172.16.2.20", model_bind="100.64.7.7", trusted_networks=[TAILSCALE])
    assert ok_["model ports"].status == "ok" and "inside trusted_networks" in ok_["model ports"].detail
    assert ok_["trusted networks"].status == "ok" and TAILSCALE in ok_["trusted networks"].detail
    assert doctor(tmp_path, bind="172.16.2.20", model_bind="100.128.0.1", trusted_networks=[TAILSCALE])["model ports"].status == "fail"


def test_the_list_also_applies_under_network_any(tmp_path):
    fine = doctor(tmp_path, network="any", bind="0.0.0.0", token_sha256=H, model_bind="100.64.7.7", trusted_networks=[TAILSCALE])
    assert fine["model ports"].status == "ok"
    assert doctor(tmp_path, network="any", bind="0.0.0.0", token_sha256=H, model_bind="100.64.7.7")["model ports"].status == "fail"


def test_single_addresses_are_allowed(tmp_path):
    cfg = cfg_of(tmp_path, bind="203.0.113.7", trusted_networks=["203.0.113.7/32"])
    assert str(cfg.bind) == "203.0.113.7"
    with pytest.raises(ConfigError):
        cfg_of(tmp_path, bind="203.0.113.8", trusted_networks=["203.0.113.7/32"])
    v6 = cfg_of(tmp_path, bind="2001:db8::5", trusted_networks=["2001:db8::5/128"])              # an IPv6 address, allowed because it is listed
    assert str(v6.bind) == "2001:db8::5"
    with pytest.raises(ConfigError, match="IPv6"):
        cfg_of(tmp_path, bind="2001:db8::6", trusted_networks=["2001:db8::5/128"])


def test_ipv6_stays_refused_under_private_unless_listed(tmp_path):
    with pytest.raises(ConfigError, match="IPv6"):
        cfg_of(tmp_path, bind="fd7a:115c:a1e0::1")
    assert str(cfg_of(tmp_path, bind="fd7a:115c:a1e0::1", trusted_networks=["fd7a:115c:a1e0::/48"]).bind) == "fd7a:115c:a1e0::1"


def test_a_wildcard_is_never_private_whatever_the_list_says(tmp_path):
    wide = ["0.0.0.0/8"]                                                                         # a /8, allowed by length, contains 0.0.0.0
    assert not is_private_address(ipaddress.ip_address("0.0.0.0"), tuple(ipaddress.ip_network(n) for n in wide))
    with pytest.raises(ConfigError, match="every interface"):
        cfg_of(tmp_path, bind="0.0.0.0", trusted_networks=wide)
    assert doctor(tmp_path, model_bind="0.0.0.0", trusted_networks=wide)["model ports"].status == "fail"
    assert not is_private_address(ipaddress.ip_address("224.0.0.1"), (ipaddress.ip_network("224.0.0.0/8"),))      # nor multicast


def test_the_list_does_not_change_the_other_addresses(tmp_path):
    trusted = parse_trusted_networks([TAILSCALE])
    for address, expected in OLD_RULE.items():
        if not address.startswith("100."):
            assert is_private_address(ipaddress.ip_address(address), trusted) is expected, address


# ── validation ────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("bad,why", [
    ("100.64.0.0/10", "must be a list"), ("not a list", "must be a list"), ({"a": 1}, "must be a list"),
    ([5], "must be text"), ([None], "must be text"), ([["100.64.0.0/10"]], "must be text"),
    (["100.64.0.0/33"], "not a valid network"), (["banana"], "not a valid network"), ([""], "not a valid network"),
    (["100.64.1.5/10"], "not a valid network"),                                                  # host bits set: say so instead of guessing
    (["2001:db8::/129"], "not a valid network"),
    (["0.0.0.0/0"], "too wide"), (["::/0"], "too wide"), (["10.0.0.0/7"], "too wide"), (["2000::/3"], "too wide"), (["fc00::/15"], "too wide"),
])
def test_bad_entries_are_refused(bad, why):
    with pytest.raises(ConfigError, match=why):                                                  # (a bare string is "not a list" too)
        parse_trusted_networks(bad)


def test_the_good_edges_are_accepted():
    nets = parse_trusted_networks(["10.0.0.0/8", "100.64.0.0/10", "203.0.113.7/32", "2001:db8::5/128", "fd7a:115c:a1e0::/48", "fc00::/16", TAILSCALE])
    assert len(nets) == 7 and parse_trusted_networks(None) == () and parse_trusted_networks([]) == ()


def test_the_key_reaches_the_config_loader(tmp_path):
    with pytest.raises(ConfigError, match="trusted_networks"):
        cfg_of(tmp_path, trusted_networks=["0.0.0.0/0"])
    assert [str(n) for n in cfg_of(tmp_path, trusted_networks=[TAILSCALE, "203.0.113.7/32"]).trusted_networks] == [TAILSCALE, "203.0.113.7/32"]


def test_validate_bind_address_still_works_without_the_new_argument():
    assert str(validate_bind_address("172.16.2.20")) == "172.16.2.20"
    with pytest.raises(ConfigError):
        validate_bind_address("100.64.0.1")
    assert str(validate_bind_address("100.64.0.1", "private", parse_trusted_networks([TAILSCALE]))) == "100.64.0.1"

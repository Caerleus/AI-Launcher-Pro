"""Node configuration and the minimal network safety rules.

Safety floor: by default (`network: private`) the daemon listens on ONE private IPv4 address, never on IPv6, never on
0.0.0.0, never on a public address. `network: any` is a deliberate choice of the owner that allows a public or IPv6 address, or
0.0.0.0, and it is refused unless a token is configured. If the configuration breaks a rule the daemon refuses to start and says why.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import sys
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import yaml

from . import gpuid
from .gpuhealth import GpuHealthSettings, parse_settings as parse_gpu_health
from .heat import HeatSettings, parse_settings as parse_gpu_heat


class ConfigError(Exception):
    """The configuration is unusable. The message says what to fix."""


@dataclass(frozen=True)
class Peer:
    """A neighbour this node may wake with Wake-on-LAN: a name, the target's MAC and the broadcast address of ITS network."""
    name: str
    mac: str
    broadcast: ipaddress.IPv4Address


@dataclass(frozen=True)
class SshSource:
    """A machine the owner lets this node fetch model files from with rsync over ssh (the recipe `model_copy_ssh`). Everything is the owner's: the key, the pinned host key, the folder."""
    name: str
    user: str
    address: str
    port: int
    key_file: Path
    known_hosts_file: Path
    remote_dir: str


_SSH_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,30}")
_SSH_USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
_SSH_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}|[0-9A-Fa-f:]{2,45}")
_SSH_PATH = re.compile(r"[A-Za-z0-9_./~-]{1,300}")          # no spaces or quotes: the path goes into the one text rsync -e takes
_SSH_REMOTE = re.compile(r"/[A-Za-z0-9_./-]{0,300}")


def parse_ssh_sources(value: object, base: Path) -> tuple[SshSource, ...]:
    """`ssh_sources: {name: {user, address, port?, key_file, known_hosts_file, remote_dir}}`: the only machines `model_copy_ssh` may fetch from."""
    if value in (None, {}):
        return ()
    if not isinstance(value, dict):
        raise ConfigError("ssh_sources must be a map: name -> {user, address, port, key_file, known_hosts_file, remote_dir}")
    out = []
    for name, spec in value.items():
        if not isinstance(name, str) or not _SSH_NAME.fullmatch(name):
            raise ConfigError(f"ssh_sources: the name {name!r} must be lowercase letters, digits, - and _ (at most 31 characters)")
        if not isinstance(spec, dict) or set(spec) - {"user", "address", "port", "key_file", "known_hosts_file", "remote_dir"}:
            raise ConfigError(f"ssh_sources.{name} takes only user, address, port, key_file, known_hosts_file, remote_dir")
        user, address, port = spec.get("user"), spec.get("address"), spec.get("port", 22)
        if not isinstance(user, str) or not _SSH_USER.fullmatch(user) or user == "root":
            raise ConfigError(f"ssh_sources.{name}.user must be a normal user name, not root")
        if not isinstance(address, str) or not _SSH_HOST.fullmatch(address) or address.startswith("-"):
            raise ConfigError(f"ssh_sources.{name}.address must be a host name or an IP address")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ConfigError(f"ssh_sources.{name}.port must be a number from 1 to 65535 (default 22)")
        paths = []
        for key in ("key_file", "known_hosts_file"):
            p = spec.get(key)
            if not isinstance(p, str) or not _SSH_PATH.fullmatch(p):
                raise ConfigError(f"ssh_sources.{name}.{key} must be a file path without spaces (relative to config.yaml, or absolute)")
            paths.append((base / Path(p).expanduser()).resolve())
        remote = spec.get("remote_dir")
        if not isinstance(remote, str) or not _SSH_REMOTE.fullmatch(remote) or ".." in remote.split("/"):
            raise ConfigError(f"ssh_sources.{name}.remote_dir must be an absolute folder on the other machine (as rsync sees it: / when its key is limited with rrsync), no ..")
        out.append(SshSource(name, user, address, port, paths[0], paths[1], remote))
    return tuple(out)


@dataclass(frozen=True)
class SharePeer:
    """Another node whose own door (`model_share: true` there) this node may fetch model files from (the recipe `model_copy`). The token is in a curl config file, never in this file."""
    name: str
    address: str
    port: int
    token_file: Path
    tls: bool


def parse_share_peers(value: object, base: Path) -> tuple[SharePeer, ...]:
    """`share_peers: {name: {address, port, token_file, tls?}}`: the only nodes `model_copy` may fetch from. `token_file` is a curl config file (mode 600) with the line
    `header = "Authorization: Bearer <the other node's share token>"`."""
    if value in (None, {}):
        return ()
    if not isinstance(value, dict):
        raise ConfigError("share_peers must be a map: name -> {address, port, token_file, tls}")
    out = []
    for name, spec in value.items():
        if not isinstance(name, str) or not _SSH_NAME.fullmatch(name):
            raise ConfigError(f"share_peers: the name {name!r} must be lowercase letters, digits, - and _ (at most 31 characters)")
        if not isinstance(spec, dict) or set(spec) - {"address", "port", "token_file", "tls"}:
            raise ConfigError(f"share_peers.{name} takes only address, port, token_file, tls")
        address, port, tls = spec.get("address"), spec.get("port"), spec.get("tls", False)
        if not isinstance(address, str) or not _SSH_HOST.fullmatch(address) or address.startswith("-"):
            raise ConfigError(f"share_peers.{name}.address must be a host name or an IP address")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ConfigError(f"share_peers.{name}.port must be a number from 1 to 65535 (the port of the other node)")
        if not isinstance(tls, bool):
            raise ConfigError(f"share_peers.{name}.tls must be true or false")
        tf = spec.get("token_file")
        if not isinstance(tf, str) or not _SSH_PATH.fullmatch(tf):
            raise ConfigError(f"share_peers.{name}.token_file must be a file path without spaces (relative to config.yaml, or absolute)")
        out.append(SharePeer(name, address, port, (base / Path(tf).expanduser()).resolve(), tls))
    return tuple(out)


class Mode(str, Enum):
    READ_ONLY = "read_only"
    OPERATIONAL = "operational"


# Home/office LAN ranges plus loopback (handy for development and tests).
_ALLOWED_NETWORKS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")]

_KEYS = {"name", "bind", "port", "mode", "presets_dir", "audit_log", "audit_max_mb", "trend_file", "clock_doubt_hours", "archive_dir", "benchmarks_max_rows", "token_sha256",
         "container_prefix", "gpus", "gpu_no_read", "publish", "load_timeout_seconds", "health_interval_seconds", "profiles_dir",
         "network", "tls_cert", "tls_key", "allowed_hosts", "model_bind", "trusted_networks", "lan_trust", "peers", "nvidia_mode", "rocm_render_group", "recipes_enabled", "ui_control", "shell_access", "shell_risk_accepted", "shell_access_until", "recipe_images", "hf_repos", "hf_token_file", "model_share", "share_token_sha256", "share_peers", "hashes_file", "cpu_threads", "engine_paths", "suspend_enabled", "power", "devices_file", "engines_file", "disk_warn_pct", "disk_crit_pct", "model_metrics", "sensors_ignore", "fan_stop_ok_below_c", "history_interval_seconds", "network_check_interval_seconds", "network_check_lan", "network_check_internet", "internet_check_host", "lan_check_host", "prefs_file", "benchmarks_file", "history_file", "history_hours", "pcie_warn_per_hour", "pcie_file", "gpu_health", "gpu_heat", "alert_memory_hours", "fans_state_file", "fans_state_max_age_s", "engine_caps_file", "engine_scan_unlisted", "model_folders", "model_search_depth", "model_headers_file", "adhoc_port_start", "adhoc_context", "adhoc_cache_type", "adhoc_fit_min_context", "adhoc_fit_margin_mb", "engine_rescan_retry_seconds", "adhoc_cache_ram_mb", "adhoc_cache_ram_choices_mb", "ssh_sources", "update_repo", "update_branch", "update_check_seconds", "log_file", "watchdog_seconds", "watchdog_failures", "watchdog_exit"}
HF_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")      # owner/name on the Hugging Face Hub
_IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}")      # the same rule as a preset's image
_ENGINE_PATH = re.compile(r"/[A-Za-z0-9_][A-Za-z0-9_./-]{0,200}")       # an absolute path inside a container; never a directory or the root


def engine_path_ok(value: object) -> bool:
    """A usable path of an engine binary inside an image: absolute, plain characters, no '..', not a directory."""
    return isinstance(value, str) and bool(_ENGINE_PATH.fullmatch(value)) and ".." not in value.split("/") and not value.endswith("/")
_SENSOR_PATTERN = re.compile(r"[A-Za-z0-9._:*?+-]{1,80}")               # fan4, nct6779-isa-0290:fan4, *:fan?  (a shell-style pattern; no spaces, no brackets)
_PEER_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
# A trusted network may not be so wide that it makes the "private" rule meaningless (0.0.0.0/0, ::/0, a /7 ...).
_MIN_PREFIX = {4: 8, 6: 16}
_HOSTNAME = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_PREFIX = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,30}-$")


_INTERFACE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,14}")        # eth0, enp3s0, eno1, eth0.100 (at most 15 characters, like the kernel's limit)


def interface_ipv4(name: str) -> str | None:
    """The primary IPv4 address of a network interface now (Linux ioctl SIOCGIFADDR), or None when it has none (yet) or does not exist."""
    import socket
    import struct
    try:
        import fcntl                                           # Linux only: on Windows there is no such ioctl, and the answer is None
    except ImportError:
        return None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            data = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
    except OSError:
        return None
    return socket.inet_ntoa(data[20:24])


_bind_resolver = [None]          # tests put a fake resolver here; None means the real one


def resolve_bind(value: object, resolver=None) -> tuple[object, str | None]:
    """`bind` may be an IPv4 address or the NAME OF A NETWORK INTERFACE (eth0, enp3s0): the node then takes that interface's address when it starts, so a new
    DHCP address does not leave the service waiting for an address that is gone. Returns (address text, interface name or None). Every rule that applies
    to a written address applies to the one found (private LAN only, and so on)."""
    if not isinstance(value, str) or not _INTERFACE_NAME.fullmatch(value):
        return value, None
    try:
        ipaddress.ip_address(value)
        return value, None
    except ValueError:
        pass
    address = (resolver or interface_ipv4)(value)
    if not address:
        raise ConfigError(f"bind {value!r} is not an IP address and the machine has no network interface of that name with an IPv4 address (yet). "
                          "Write an address like \"172.16.2.20\", or the name of an interface that is up (see `ip -4 addr`); the service retries until it has one")
    return address, value


def validate_bind_address(value: object, network: str = "private", trusted: tuple = ()) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """`private`: one private IPv4 address (or loopback), or an address inside `trusted_networks`. `any`: any IP address, IPv6 and 0.0.0.0
    included. Host names never."""
    if not isinstance(value, str):
        raise ConfigError(f"bind must be written as text like \"172.16.2.20\" (got {value!r})")
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        raise ConfigError(f"bind {value!r} is not an IP address (host names are not accepted)") from None
    if network == "any":
        return addr
    optin = " (to listen elsewhere on purpose set `network: any`, which requires a token)"
    if addr.version != 4 and not any(addr in net for net in trusted):
        raise ConfigError(f"bind {value!r} is IPv6: with `network: private` the node is IPv4 only (an IPv6 address could be reachable from the Internet); "
                          f"list its network in trusted_networks if you know it is private{optin}")
    if addr.is_unspecified:
        raise ConfigError(f"bind {value} listens on every interface: give the node ONE private LAN address{optin}")
    if not is_private_address(addr, trusted):
        raise ConfigError(f"bind {value!r} is not a private LAN address (10.x, 172.16-31.x, 192.168.x), loopback or inside trusted_networks{optin}")
    return addr


def is_private_address(addr: ipaddress.IPv4Address | ipaddress.IPv6Address, trusted: tuple = ()) -> bool:
    """A private LAN address or loopback: 10/8, 172.16/12, 192.168/16, 127/8; for IPv6 only ::1 and the unique-local range fc00::/7.
    Addresses inside the owner's `trusted_networks` (for example 100.64.0.0/10 for Tailscale) count as private too.
    A wildcard or multicast address is never private, whatever the list says."""
    if addr.is_unspecified or addr.is_multicast:
        return False
    if any(addr in net for net in trusted):
        return True
    if addr.version == 4:
        return any(addr in net for net in _ALLOWED_NETWORKS)
    return addr == ipaddress.ip_address("::1") or addr in ipaddress.ip_network("fc00::/7")


def parse_trusted_networks(value: object) -> tuple:
    """`trusted_networks: [CIDR, ...]` -> tuple of networks. Every entry is validated; /32 and /128 (a single address) are allowed."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ConfigError("trusted_networks must be a list of networks like 100.64.0.0/10")
    nets = []
    for entry in value:
        if not isinstance(entry, str):
            raise ConfigError(f"trusted_networks entry {entry!r} must be text like \"100.64.0.0/10\"")
        try:
            net = ipaddress.ip_network(entry.strip(), strict=True)
        except ValueError as e:
            raise ConfigError(f"trusted_networks entry {entry!r} is not a valid network ({e})") from None
        if net.prefixlen < _MIN_PREFIX[net.version]:
            raise ConfigError(f"trusted_networks entry {entry!r} is too wide (at least /{_MIN_PREFIX[net.version]} for IPv{net.version}): "
                              "it would make addresses count as private that are not")
        nets.append(net)
    return tuple(nets)


def parse_lan_trust(value: object, trusted: tuple = ()) -> tuple:
    """`lan_trust: [CIDR, ...]` (low protection) -> tuple of networks. Same rules as trusted_networks, and every network must itself be private
    (10.x, 172.16-31.x, 192.168.x, loopback) or inside `trusted_networks`: a public range can never be declared safe."""
    nets = parse_trusted_networks(value)
    for net in nets:
        if not is_private_address(net.network_address, trusted) or not is_private_address(net.broadcast_address, trusted):
            raise ConfigError(f"lan_trust entry {str(net)!r} is not a private network: low protection is only for a LAN you control")
    return nets


def parse_peers(value: object, trusted: tuple = ()) -> tuple[Peer, ...]:
    """`peers: [{name, mac, broadcast}, ...]`. The broadcast address must be a private IPv4 address (the subnet broadcast of the peer's LAN,
    for example 172.16.2.255; 255.255.255.255 is not accepted), so a magic packet can never be aimed at a public address."""
    from .wol import MacError, normalize_mac
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ConfigError("peers must be a list of {name, mac, broadcast}")
    peers, names, macs = [], set(), set()
    for i, entry in enumerate(value, 1):
        if not isinstance(entry, dict) or set(entry) != {"name", "mac", "broadcast"}:
            raise ConfigError(f"peers entry {i} must have exactly name, mac and broadcast")
        name = entry["name"]
        if not isinstance(name, str) or not _PEER_NAME.match(name):
            raise ConfigError(f"peers entry {i}: name must be lowercase letters, digits, - or _ (at most 32 characters)")
        try:
            mac = normalize_mac(entry["mac"])
        except MacError as e:
            raise ConfigError(f"peers '{name}': {e}") from None
        try:
            broadcast = ipaddress.ip_address(entry["broadcast"]) if isinstance(entry["broadcast"], str) else None
        except ValueError:
            broadcast = None
        if broadcast is None or broadcast.version != 4:
            raise ConfigError(f"peers '{name}': broadcast must be an IPv4 address like 172.16.2.255")
        if not is_private_address(broadcast, trusted):
            raise ConfigError(f"peers '{name}': broadcast {broadcast} must be a private address (the broadcast of the peer's LAN, for example "
                              "172.16.2.255; 255.255.255.255 and public addresses are not accepted)")
        if name in names:
            raise ConfigError(f"peers: the name '{name}' is used twice")
        if mac in macs:
            raise ConfigError(f"peers '{name}': the MAC address {mac} is used twice")
        names.add(name), macs.add(mac)
        peers.append(Peer(name, mac, broadcast))
    return tuple(peers)


def _split_host_header(header: str) -> tuple[str, str] | None:
    """`name:port`, `1.2.3.4:port` or `[v6]:port` -> (name, port); None when it does not have that shape."""
    if header.startswith("["):
        end = header.find("]")
        if end == -1 or header[end + 1:end + 2] != ":":
            return None
        return header[1:end], header[end + 2:]
    name, sep, port = header.rpartition(":")
    return (name, port) if sep and name and ":" not in name else None       # an IPv6 address without brackets is not a valid Host


def url_host(addr: ipaddress.IPv4Address | ipaddress.IPv6Address | str) -> str:
    """The address as it is written in a URL or a Host header (IPv6 in brackets)."""
    text = str(addr)
    return f"[{text}]" if ":" in text and not text.startswith("[") else text


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


BACKENDS = ("rocm", "nvidia", "vulkan", "intel")
NVIDIA_MODES = ("gpus", "cdi")


@dataclass(frozen=True)
class GpuSpec:
    """How one GPU card is handed to a container: its backend and the device files (rocm, vulkan, intel) or the index (nvidia)."""
    backend: str = "rocm"
    devices: tuple[str, ...] = ()
    index: int | None = None
    unique_id: str | None = None                 # the card's own serial, written by Update hardware: the number of a card follows the card, not the slot
    installed: bool = True                       # false: the card was taken out. Its number stays reserved for the presets that name it, and nothing runs on it


@dataclass(frozen=True)
class NodeConfig:
    name: str
    bind: ipaddress.IPv4Address | ipaddress.IPv6Address
    port: int
    mode: Mode
    presets_dir: Path
    audit_log: Path
    archive_dir: Path = Path("_archive")         # where the audit log and the speed tests go when their file is full; the node never deletes anything there
    clock_doubt_hours: int = 6                   # readings dated later than now are believed this long (the clock may be behind), then left out
    audit_max_mb: int = 20                       # the audit log is moved to the archive when it passes this size; 0 = never
    benchmarks_max_rows: int = 500               # the speed tests are moved to the archive (and still read from there) when their file has this many; 0 = never
    token_sha256: str | None = None
    container_prefix: str = "ainode-"           # containers are named <prefix><preset id>
    gpus: dict[str, tuple[str, ...]] = field(default_factory=dict)   # card key -> device files to give a container (empty for nvidia)
    gpu_no_read: tuple[str, ...] = ()            # cards (unique_id or PCI address) whose sensors, clocks and PCI registers the node never reads
    gpu_specs: dict[str, GpuSpec] = field(default_factory=dict)       # card key -> backend and how to hand it over (a card missing here is rocm)
    bind_interface: str | None = None            # set when `bind` was the name of an interface: the address above is what it had when the node started
    engine_paths: dict[str, str] = field(default_factory=dict)    # image name -> where the engine binary is INSIDE that image (default: the node's own images)
    cpu_threads: int | None = None               # --threads for models on the cpu (None: physical cores - 1, never more than the cores)
    ui_control: bool = False                     # a trusted browser may load and stop models from the page (the four actions in server.UI_ACTIONS); needs a token and mode operational
    shell_access: bool = False                   # level 3: shell_run, a free shell as the node's user; needs a token and the owner's typed ACCETTO (shell_risk_accepted)
    shell_risk_accepted: str = ""                # who accepted the risks and when, written by `ainode shell --enable`
    shell_until: datetime | None = None          # shell_access_until: after this moment shell_run is refused again (None: no end)
    recipes_enabled: bool = False                # level 2: recipe_plan / recipe_apply; needs a token (refused at load without one)
    suspend_enabled: bool = False                # node_suspend works only when true: some boards never resume from sleep (see config.example.yaml)
    power: str = "sudo"                          # how node_shutdown / node_suspend are run: "sudo" (sudoers rule) or "systemd" (systemctl as this user, polkit rule)
    recipe_images: tuple[str, ...] = ()          # the only images the image_pull recipe may pull (exact names)
    model_share: bool = False                    # this node's own door: serve the model files of its presets, read-only, to a neighbour that presents the share token
    share_token_sha256: str | None = None        # SHA-256 of the share token (a token of its own, never the node's main token)
    share_peers: tuple[SharePeer, ...] = ()      # the only nodes model_copy may fetch model files from
    hashes_file: Path | None = None              # where model_checksum keeps the SHA-256 it computed (file, size and time), so a neighbour can read it without hashing 25 GB again
    hf_repos: tuple[str, ...] = ()               # the only Hugging Face repos model_pull may download from (exact owner/name)
    hf_token_file: Path | None = None            # optional: a curl config file (mode 600) with the Hub token for restricted repos; the node never reads it, curl does
    ssh_sources: tuple[SshSource, ...] = ()      # the only machines model_copy_ssh may fetch model files from (rsync over ssh, the owner's key and pinned host key)
    rocm_render_group: bool = False              # add `--group-add render` for rocm cards too (off: the line proven on a real machine)
    nvidia_mode: str = "gpus"                    # nvidia cards: "gpus" (--gpus device=N) or "cdi" (--device nvidia.com/gpu=N)
    config_file: Path | None = None              # the file this was read from (the hardware update writes into it); None for a config built in code
    publish: str = "bind"                        # "bind": model ports only on the node's address; "all": every interface
    load_timeout_seconds: int = 180
    health_interval_seconds: float = 2.0
    profiles_dir: Path = Path("profiles")        # a missing folder simply means no profiles
    network: str = "private"                     # "private": one private IPv4 address; "any": any address (needs a token)
    tls_cert: Path | None = None                 # optional TLS (uvicorn serves HTTPS when both files are given)
    tls_key: Path | None = None
    allowed_hosts: tuple[str, ...] = ()          # extra names or IPs a client may use in the Host header (always with the node's port)
    model_bind: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None   # where the models' own ports are published (see model_address)
    trusted_networks: tuple = ()                 # networks the owner declares private (for example 100.64.0.0/10 for Tailscale); empty = none
    lan_trust: tuple = ()                        # LOW PROTECTION: callers from these networks need no token, and levels 2/3 + ui_control may be on without one; empty = off
    peers: tuple[Peer, ...] = ()                 # neighbours this node may wake (Wake-on-LAN); empty = none
    engines_file: Path = Path("engines.json")    # where llama-server is inside an image, as registered by the node after checking (engine_paths in this file wins)
    devices_file: Path = Path("devices.json")    # browsers the owner registered as trusted (hash of a secret each, never the token)
    disk_warn_pct: int = 80                      # a volume this full is yellow in the page and in node_status warnings
    disk_crit_pct: int = 90                      # ... and red from here
    fan_stop_ok_below_c: int = 60                # a 0 RPM fan is normal while its card (edge temperature) is below this; 0 = always an alarm
    sensors_ignore: tuple[str, ...] = ()         # fans (or chip:label patterns) that raise no alarm: a header with no fan on it reads 0 RPM for ever
    model_metrics: bool = False                  # start model servers with --metrics (tokens per second, queue, KV cache on the page); off: the launch line stays as it was
    network_check_interval_seconds: int = 900   # seconds between network checks (0 = none)
    network_check_lan: bool = True               # defaults only: the page's settings (prefs_file) override them
    network_check_internet: bool = True
    internet_check_host: str = "one.one.one.one"   # name resolved (DNS) and reached on port 443
    lan_check_host: str | None = None            # pinged; None = the default gateway
    prefs_file: Path = Path("ui_prefs.json")
    benchmarks_file: Path = Path("benchmarks.jsonl")   # the results of node_benchmark_start, one JSON line each
    history_interval_seconds: int = 15           # seconds between samples for the page's curves; 0 = no history
    history_hours: int = 24                      # how far back the readings are kept (1 to 168)
    trend_file: Path | None = None               # one line per hour (lowest, average, highest of each reading), never trimmed; None = none
    history_file: Path | None = None             # where they are kept on disk so a restart finds them again (history.jsonl); None = memory only
    pcie_warn_per_hour: int = 20                 # correctable PCIe errors in the last hour from which a device is "warn" (any non-fatal or fatal error is "crit")
    adhoc_port_start: int = 8200                 # model_load_start gives a model of its own choosing the first free port from here up (presets keep their own ports)
    adhoc_context: int = 0                       # the context model_load_start uses when none is asked for: 0 = the engine fits it to the memory of the cards (up to what the model was trained for)
    adhoc_cache_type: str = "q8_0"               # the KV cache type (--cache-type-k and -v) model_load_start uses
    adhoc_fit_min_context: int = 32768           # when the context is 0 the engine fits it to memory but never below this many tokens (--fit-ctx): it gives up context before it moves layers to the CPU
    adhoc_fit_margin_mb: int = 1024              # video memory the fit leaves free on every card, in MiB (--fit-target)
    adhoc_cache_ram_mb: int = 0                  # the prompt cache in RAM (--cache-ram, MiB) a model loaded from the node gets when none is asked for: 0 = off. A ceiling: it holds what was filled, up to this
    update_repo: str = "Caerleus/AI-Launcher-Pro"   # the GitHub repo `ainode update` and the page's Update button read (owner/name)
    update_branch: str = "main"                  # the branch whose newest commit counts as the update
    update_check_seconds: int = 600              # how long the answer of the GitHub check is kept (the page asks again after this)
    log_file: Path | None = None                 # a rotating log next to config.yaml (node.log on Windows, where the scheduled task has no console); None = the console / journal only
    watchdog_seconds: int = 60                   # the node asks its own /health this often from another thread; 0 = off
    watchdog_failures: int = 3                   # misses in a row that count as "stuck": the stack of every thread goes to the log
    watchdog_exit: bool = False                  # true: a stuck node also ends its process, so the scheduled task / service starts a new one
    adhoc_cache_ram_choices_mb: tuple[int, ...] = (0, 2048, 8192, 16384)   # the sizes the page offers for it (0 = off)
    engine_rescan_retry_seconds: int = 600       # after a failed look inside an engine image, how long before the node runs that image again to look
    model_folders: tuple[str, ...] = ()          # more folders for model_search to look in, besides the ones the presets list (absolute paths)
    model_search_depth: int = 3                  # how many levels of sub-folders model_search goes down in each folder
    model_headers_file: Path | None = None       # where what each .gguf header says is kept (model_headers.json); None = memory only
    engine_caps_file: Path = Path("engine_caps.json")   # what the node found inside each image (version, backend, GPU families); rebuilt by scanning
    engine_scan_unlisted: bool = False           # true lets the node look inside any image on this machine, not only the ones a preset or recipe_images lists
    pcie_file: Path | None = None                # where the hourly PCIe error samples are kept so a restart finds them again (pcie_errors.jsonl); None = memory only
    gpu_health: GpuHealthSettings = field(default_factory=GpuHealthSettings)   # thresholds and declared values of the GPU health check (node_gpu_health); see gpuhealth.py
    gpu_heat: HeatSettings = field(default_factory=HeatSettings)   # when a card is too hot, or hot with its own fan almost still; see heat.py
    alert_memory_hours: int = 24                 # a critical alarm stays in node_status this long after it is over; 0 = only while it is there
    fans_state_file: Path | None = Path("/run/ainode-fans/state.json")   # the file the fan daemon (fans/ainode-fans) writes and the node reads; empty = do not read it
    fans_state_max_age_s: int = 60               # a daemon state older than this means the daemon has stopped (node_status warns)
    base_dir: Path = Path(".")                   # the folder of config.yaml (where service.log lives on Windows)

    def unread(self, sys_root) -> frozenset[str]:
        """The PCI addresses of the cards the node must never read (`gpu_no_read`)."""
        return gpuid.unread_addresses(sys_root, self.gpu_no_read)

    def absent_cards(self) -> frozenset[str]:
        """The configured cards that are not in the machine now (`installed: false`)."""
        return frozenset(k for k in self.gpus if not self.spec_for(k).installed)

    def spec_for(self, card: str) -> GpuSpec:
        """The backend and hand-over of one card; a card without an entry in gpu_specs (a hand-built config) is a rocm card."""
        if card == "cpu":
            return GpuSpec("cpu")
        return self.gpu_specs.get(card) or GpuSpec("rocm", self.gpus.get(card, ()))

    def backend_of(self, cards: tuple[str, ...] | list[str]) -> str:
        """The single backend of a combination of cards; mixing backends is refused."""
        backends = {self.spec_for(c).backend for c in cards}
        if len(backends) > 1:
            raise ConfigError(f"gpus {', '.join(cards)} use different backends ({', '.join(sorted(backends))}); a model runs on one backend")
        return backends.pop() if backends else "rocm"

    @property
    def model_address(self) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
        """The address the models' ports are published on (`docker run -p <address>:<port>:8080`); None = every interface.
        The model servers have no authentication of their own, so the node token does not protect them: the default is the node's own
        address on a private network and loopback (this machine only) otherwise."""
        if self.publish == "all":
            return None
        if self.model_bind is not None:
            return self.model_bind
        return self.bind if self.network == "private" else ipaddress.ip_address("127.0.0.1")

    def is_private(self, addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        return is_private_address(addr, self.trusted_networks)

    def lan_trusted(self, client: str | None) -> bool:
        """LOW PROTECTION: is this caller's address inside `lan_trust`? (always False when `lan_trust` is empty)"""
        if not self.lan_trust or not client:
            return False
        try:
            addr = ipaddress.ip_address(client.split("%")[0])
        except ValueError:
            return False
        if addr.version == 6 and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        return any(addr in net for net in self.lan_trust)

    @property
    def lan_guard(self) -> bool:
        """True when levels 2/3 or ui_control are on WITHOUT a token: then only `lan_trust` callers may reach the node at all."""
        return self.token_sha256 is None and bool(self.lan_trust) and (self.recipes_enabled or self.shell_access or self.ui_control)

    def model_exposure(self) -> tuple[str, str] | None:
        """How the models' ports (no authentication) could be reached from outside a private network: None = they cannot,
        otherwise (severity, description) with severity "warn" or "fail".
        - `publish: all` on a private network: "warn" (it is what the old flux_model.sh did, and the node itself is bound to a private address).
        - a `model_bind` that is public or a wildcard (even on a private network), anything else under `network: any`: "fail"."""
        addr = self.model_address
        if addr is None:
            return ("warn" if self.network == "private" else "fail", "the models' ports would be published on every interface (publish: all)")
        if addr.is_unspecified:
            return "fail", f"the models' ports would be published on every interface (model_bind {addr})"
        if not self.is_private(addr):
            return "fail", f"the models' ports would be published on {addr}, which is not a private address"
        return None

    def model_exposure_problem(self) -> str | None:
        found = self.model_exposure()
        return found[1] if found else None

    def shell_state(self, now: datetime | None = None) -> str:
        """'off' (not enabled), 'expired' (shell_access_until has passed) or 'on'. Looked at at every call, so an end time needs no restart."""
        if not self.shell_access:
            return "off"
        now = now or datetime.now().astimezone()
        if self.shell_until is not None and (now >= self.shell_until or self.clock_is_behind(now)):
            return "expired"
        return "on"

    def clock_is_behind(self, now: datetime | None = None) -> bool:
        """True when this machine says it is a day or more before the owner accepted the risks of the shell: a board without a battery restarts years back, and an end time that has passed
        would look far away until the clock is set."""
        try:
            accepted = datetime.strptime(self.shell_risk_accepted[:16], "%Y-%m-%d %H:%M").astimezone()
        except ValueError:
            return False                                             # not in the form `ainode shell --enable` writes: nothing to compare with
        return (now or datetime.now().astimezone()) < accepted - timedelta(days=1)

    @property
    def tls(self) -> bool:
        return self.tls_cert is not None and self.tls_key is not None

    @property
    def scheme(self) -> str:
        return "https" if self.tls else "http"

    def allows_host(self, header: str | None) -> bool:
        """The Host-header rule (stops a web page on another machine from steering a browser at the node by a DNS trick).
        The port must be the node's. A name must be listed in `allowed_hosts`; an IP address must be the node's own
        `bind` address, or any IP address when the node listens on every interface (an IP literal cannot be forged by DNS)."""
        parts = _split_host_header(header or "")
        if parts is None or parts[1] != str(self.port):
            return False
        name = parts[0].lower()
        if name in self.allowed_hosts:
            return True
        try:
            ip = ipaddress.ip_address(name)
        except ValueError:
            return False
        return self.bind.is_unspecified or ip == self.bind

    def peer(self, name: str) -> Peer | None:
        return next((p for p in self.peers if p.name == name), None)

    def token_matches(self, presented: str | None) -> bool:
        """True when no token is configured (open node) or the presented token matches."""
        if self.token_sha256 is None:
            return True
        if not presented:
            return False
        return hmac.compare_digest(hash_token(presented), self.token_sha256)

    def share_token_matches(self, presented: str | None) -> bool:
        """True only when this node shares models and the presented token is its share token."""
        if not self.model_share or self.share_token_sha256 is None or not presented:
            return False
        return hmac.compare_digest(hash_token(presented), self.share_token_sha256)


_DEVICE = re.compile(r"/dev/[A-Za-z0-9_/.-]+")


def _device_files(key: str, devices: object, prefix: str = "/dev/") -> tuple[str, ...]:
    if (not isinstance(devices, list) or not devices
            or any(not isinstance(d, str) or not _DEVICE.fullmatch(d) or ".." in d or not d.startswith(prefix) for d in devices)):
        raise ConfigError(f"gpus.{key} must be a list of device files under {prefix} (for example /dev/dri/renderD128)")
    return tuple(devices)


def _parse_gpu(key: str, entry: object) -> GpuSpec:
    """One `gpus` entry: the old list of device files (= rocm) or {backend, devices | index}."""
    if isinstance(entry, list):
        return GpuSpec("rocm", _device_files(key, entry))
    if not isinstance(entry, dict):
        raise ConfigError(f"gpus.{key} must be a list of device files, or a mapping with 'backend' and 'devices' (or 'index' for nvidia)")
    unknown = sorted(set(entry) - {"backend", "devices", "index", "unique_id", "installed"})
    if unknown:
        raise ConfigError(f"gpus.{key}: unknown key(s) {', '.join(map(str, unknown))} (allowed: backend, devices, index, unique_id, installed)")
    installed = entry.get("installed", True)
    if not isinstance(installed, bool):
        raise ConfigError(f"gpus.{key}.installed must be true or false (false: the card was taken out, its number stays reserved)")
    serial = entry.get("unique_id")
    if serial is not None and (not isinstance(serial, str) or not re.fullmatch(r"[0-9a-fA-F]{8,32}", serial)):
        raise ConfigError(f"gpus.{key}.unique_id must be the card's serial in quotes (8 to 32 hexadecimal digits; Update hardware writes it)")
    backend = entry.get("backend")
    if backend not in BACKENDS:
        raise ConfigError(f"gpus.{key}.backend must be one of: {', '.join(BACKENDS)}")
    if backend == "nvidia":
        index = entry.get("index")
        if "devices" in entry:
            raise ConfigError(f"gpus.{key}: an nvidia card is chosen by 'index', not by 'devices' (no /dev/dri is handed over)")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ConfigError(f"gpus.{key}.index must be the card number shown by nvidia-smi (0, 1, ...)")
        return GpuSpec("nvidia", (), index, serial, installed)
    if "index" in entry:
        raise ConfigError(f"gpus.{key}: 'index' is only for backend nvidia; use 'devices' for {backend}")
    prefix = "/dev/" if backend == "rocm" else "/dev/dri/"
    return GpuSpec(backend, _device_files(key, entry.get("devices"), prefix), unique_id=serial, installed=installed)


def load_config(path: str | Path) -> NodeConfig:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror}") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping of settings")
    unknown = sorted(set(raw) - _KEYS)
    if unknown:
        raise ConfigError(f"unknown setting(s) in {path.name}: {', '.join(unknown)}")
    for key in ("name", "bind", "port"):
        if key not in raw:
            raise ConfigError(f"missing setting '{key}' in {path.name}")
    port = raw["port"]
    if not isinstance(port, int) or isinstance(port, bool) or not 1024 <= port <= 65535:
        raise ConfigError("port must be a number between 1024 and 65535")
    try:
        mode = Mode(raw.get("mode", "operational"))
    except ValueError:
        raise ConfigError("mode must be 'read_only' or 'operational'") from None
    base = path.resolve().parent
    token = raw.get("token_sha256")
    token = token.lower() if isinstance(token, str) else token                # sha256sum writes it in lower case, other tools do not
    if token is not None and (not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{64}", token)):
        raise ConfigError("token_sha256 must be the 64-character hex SHA-256 of the token (see: ainode token)")
    prefix = raw.get("container_prefix", "ainode-")
    if not isinstance(prefix, str) or not _PREFIX.match(prefix):
        raise ConfigError("container_prefix must be lowercase letters/digits/-/_/. and end with '-' (for example \"ainode-\")")
    gpus = raw.get("gpus") or {}
    if not isinstance(gpus, dict):
        raise ConfigError("gpus must map a card number to a list of device files")
    parsed_gpus: dict[str, tuple[str, ...]] = {}
    gpu_specs: dict[str, GpuSpec] = {}
    for key, entry in gpus.items():
        key = str(key)
        if not re.fullmatch(r"\d+", key):
            raise ConfigError(f"gpus: card key {key!r} must be a number")
        spec = _parse_gpu(key, entry)
        gpu_specs[key] = spec
        parsed_gpus[key] = spec.devices if spec.installed else ()          # the device files of a card that is gone may belong to another one now
    engine_paths = raw.get("engine_paths") or {}
    if (not isinstance(engine_paths, dict)
            or any(not isinstance(k, str) or not _IMAGE_NAME.fullmatch(k) or not engine_path_ok(v)
                   for k, v in engine_paths.items())):
        raise ConfigError("engine_paths must map an image name to the absolute path of the engine binary inside that image, "
                          "for example ghcr.io/ggml-org/llama.cpp:server: /app/llama-server (letters, digits, . _ - /, no '..')")
    cpu_threads = raw.get("cpu_threads")
    if cpu_threads is not None and (isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or not 1 <= cpu_threads <= 1024):
        raise ConfigError("cpu_threads must be a whole number of threads between 1 and 1024 (or left out: physical cores - 1)")
    disk_warn_pct, disk_crit_pct = raw.get("disk_warn_pct", 80), raw.get("disk_crit_pct", 90)
    if any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 100 for v in (disk_warn_pct, disk_crit_pct)) or disk_warn_pct >= disk_crit_pct:
        raise ConfigError("disk_warn_pct and disk_crit_pct must be whole percentages between 1 and 100, the first lower than the second (default 80 and 90)")
    fan_stop_ok_below_c = raw.get("fan_stop_ok_below_c", 60)
    if isinstance(fan_stop_ok_below_c, bool) or not isinstance(fan_stop_ok_below_c, int) or not 0 <= fan_stop_ok_below_c <= 100:
        raise ConfigError("fan_stop_ok_below_c must be a whole number of degrees from 0 to 100 (0 = a fan at 0 RPM is always an alarm)")
    sensors_ignore = raw.get("sensors_ignore") or []
    if not isinstance(sensors_ignore, list) or len(sensors_ignore) > 64 or any(not isinstance(s, str) or not _SENSOR_PATTERN.fullmatch(s) for s in sensors_ignore):
        raise ConfigError("sensors_ignore must be a list of fans to leave out of the alarms, such as fan4 or nct6779-isa-0290:fan5 (letters, digits and . _ : * ? + - only; at most 64)")
    model_metrics = raw.get("model_metrics", False)
    if not isinstance(model_metrics, bool):
        raise ConfigError("model_metrics must be true or false")
    history_interval = raw.get("history_interval_seconds", 15)
    if isinstance(history_interval, bool) or not isinstance(history_interval, int) or not (history_interval == 0 or 5 <= history_interval <= 3600):
        raise ConfigError("history_interval_seconds must be 0 (no history) or a whole number of seconds between 5 and 3600 (default 15)")
    history_hours = raw.get("history_hours", 24)
    if isinstance(history_hours, bool) or not isinstance(history_hours, int) or not 1 <= history_hours <= 168:
        raise ConfigError("history_hours must be a whole number of hours between 1 and 168 (default 24)")
    history_name = raw.get("history_file", "history.jsonl")
    if history_name in (None, "", False):
        history_name = None
    elif not isinstance(history_name, str):
        raise ConfigError("history_file must be a file name (default history.jsonl), or empty to keep the readings in memory only")
    trend_name = raw.get("trend_file", "trend.jsonl")
    if trend_name in (None, "", False):
        trend_name = None
    elif not isinstance(trend_name, str):
        raise ConfigError("trend_file must be a file name (default trend.jsonl), or empty to keep no hourly summary")
    doubt_hours = raw.get("clock_doubt_hours", 6)
    if isinstance(doubt_hours, bool) or not isinstance(doubt_hours, int) or not 1 <= doubt_hours <= 168:
        raise ConfigError("clock_doubt_hours must be a whole number of hours between 1 and 168 (default 6)")
    audit_max_mb, bench_rows = raw.get("audit_max_mb", 20), raw.get("benchmarks_max_rows", 500)
    if isinstance(audit_max_mb, bool) or not isinstance(audit_max_mb, int) or not 0 <= audit_max_mb <= 10_000:
        raise ConfigError("audit_max_mb must be a whole number of MB between 0 (never archived) and 10000 (default 20)")
    if isinstance(bench_rows, bool) or not isinstance(bench_rows, int) or not 0 <= bench_rows <= 100_000:
        raise ConfigError("benchmarks_max_rows must be a whole number between 0 (never archived) and 100000 (default 500)")
    archive_dir = raw.get("archive_dir", "_archive")
    if not isinstance(archive_dir, str) or not archive_dir.strip():
        raise ConfigError("archive_dir must be the path of a folder (default _archive, next to config.yaml)")
    pcie_warn = raw.get("pcie_warn_per_hour", 20)
    if isinstance(pcie_warn, bool) or not isinstance(pcie_warn, int) or not 1 <= pcie_warn <= 100000:
        raise ConfigError("pcie_warn_per_hour must be a whole number of errors per hour between 1 and 100000 (default 20)")
    pcie_name = raw.get("pcie_file", "pcie_errors.jsonl")
    if pcie_name in (None, "", False):
        pcie_name = None
    elif not isinstance(pcie_name, str):
        raise ConfigError("pcie_file must be a file name (default pcie_errors.jsonl), or empty to keep the samples in memory only")
    try:
        gpu_health = parse_gpu_health(raw.get("gpu_health"))
        gpu_no_read = raw.get("gpu_no_read") or []
        if not isinstance(gpu_no_read, list) or len(gpu_no_read) > 16 or any(not isinstance(g, str) or not (gpuid.normalise(g) or re.fullmatch(r"[0-9a-fA-F]{8,32}", g)) for g in gpu_no_read):
            raise ValueError("gpu_no_read must be a list of cards in quotes, each by its unique_id (\"0123456789abcd01\") or PCI address (\"0000:46:00.0\")")
        gpu_heat = parse_gpu_heat(raw.get("gpu_heat"), map(str, gpus))
    except ValueError as e:
        raise ConfigError(str(e)) from None
    alert_hours = raw.get("alert_memory_hours", 24)
    if isinstance(alert_hours, bool) or not isinstance(alert_hours, int) or not 0 <= alert_hours <= 720:
        raise ConfigError("alert_memory_hours must be a whole number of hours between 0 (off) and 720 (default 24)")
    fans_name = raw.get("fans_state_file", "/run/ainode-fans/state.json")
    if fans_name in (None, "", False):
        fans_name = None
    elif not isinstance(fans_name, str) or not fans_name.startswith("/run/"):
        raise ConfigError("fans_state_file must be an absolute path under /run/ (default /run/ainode-fans/state.json), or empty to not read the fan daemon")
    fans_age = raw.get("fans_state_max_age_s", 60)
    if isinstance(fans_age, bool) or not isinstance(fans_age, int) or not 10 <= fans_age <= 86400:
        raise ConfigError("fans_state_max_age_s must be a whole number of seconds between 10 and 86400 (default 60)")
    net_interval = raw.get("network_check_interval_seconds", 900)
    if isinstance(net_interval, bool) or not isinstance(net_interval, int) or not (net_interval == 0 or 60 <= net_interval <= 86400):
        raise ConfigError("network_check_interval_seconds must be 0 (no checks) or a whole number of seconds between 60 and 86400 (default 900)")
    for key in ("network_check_lan", "network_check_internet"):
        if not isinstance(raw.get(key, True), bool):
            raise ConfigError(f"{key} must be true or false")
    from .netcheck import valid_host
    internet_host, lan_host = raw.get("internet_check_host", "one.one.one.one"), raw.get("lan_check_host")
    if not valid_host(internet_host) or (lan_host is not None and not valid_host(lan_host)):
        raise ConfigError("internet_check_host and lan_check_host must be a host name or an address (letters, digits, dots and dashes)")
    lan_trust = parse_lan_trust(raw.get("lan_trust"), parse_trusted_networks(raw.get("trusted_networks")))
    ui_control = raw.get("ui_control", False)
    if not isinstance(ui_control, bool):
        raise ConfigError("ui_control must be true or false")
    if ui_control and token is None and not lan_trust:
        raise ConfigError("ui_control: true is refused without a token: the page loads and stops models, so a browser must first be trusted with the token.")
    shell_access = raw.get("shell_access", False)
    if not isinstance(shell_access, bool):
        raise ConfigError("shell_access must be true or false")
    shell_accepted = raw.get("shell_risk_accepted", "")
    if not isinstance(shell_accepted, str):
        raise ConfigError("shell_risk_accepted must be text (written by `ainode shell --enable`)")
    shell_until = None
    if raw.get("shell_access_until") is not None:
        try:
            shell_until = datetime.fromisoformat(str(raw["shell_access_until"]))
        except ValueError:
            raise ConfigError("shell_access_until must be a date and time such as 2026-11-20T18:30:00+01:00") from None
        if shell_until.tzinfo is None:
            shell_until = shell_until.astimezone()                    # no zone written: this machine's
    if shell_access and token is None and not lan_trust:
        raise ConfigError("shell_access: true is refused without a token: it lets a caller run any command as this node's user, so only a caller with the token may. "
                          f"Run `ainode token --write {path.name}` first, or leave shell access off")
    if shell_access and not shell_accepted.strip():
        raise ConfigError("shell_access: true is refused without shell_risk_accepted: do not write it by hand, run `ainode shell --enable`, which shows the risks and asks you to type ACCETTO")
    recipes_enabled = raw.get("recipes_enabled", False)
    if not isinstance(recipes_enabled, bool):
        raise ConfigError("recipes_enabled must be true or false")
    if recipes_enabled and token is None and not lan_trust:
        raise ConfigError("recipes_enabled: true is refused without a token: recipes install software, so only a caller with the token may use them. "
                          f"Run `ainode token --write {path.name}` first, list your LAN in `lan_trust` (low protection), or leave recipes off")
    adhoc_port = raw.get("adhoc_port_start", 8200)
    if isinstance(adhoc_port, bool) or not isinstance(adhoc_port, int) or not 1024 <= adhoc_port <= 65000:
        raise ConfigError("adhoc_port_start must be a port number between 1024 and 65000 (default 8200)")
    adhoc_context = raw.get("adhoc_context", 0)
    if isinstance(adhoc_context, bool) or not isinstance(adhoc_context, int) or not (adhoc_context == 0 or 512 <= adhoc_context <= 1_048_576):
        raise ConfigError("adhoc_context must be 0 (the engine fits it to memory) or a whole number of tokens between 512 and 1048576")
    adhoc_fit_ctx = raw.get("adhoc_fit_min_context", 32768)
    if isinstance(adhoc_fit_ctx, bool) or not isinstance(adhoc_fit_ctx, int) or not 512 <= adhoc_fit_ctx <= 1_048_576:
        raise ConfigError("adhoc_fit_min_context must be a whole number of tokens between 512 and 1048576 (default 32768)")
    adhoc_fit_margin = raw.get("adhoc_fit_margin_mb", 1024)
    if isinstance(adhoc_fit_margin, bool) or not isinstance(adhoc_fit_margin, int) or not 0 <= adhoc_fit_margin <= 16384:
        raise ConfigError("adhoc_fit_margin_mb must be a whole number of MiB between 0 and 16384 (default 1024)")
    update_repo = raw.get("update_repo", "Caerleus/AI-Launcher-Pro")
    if not isinstance(update_repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", update_repo):
        raise ConfigError("update_repo must be a GitHub repo as owner/name")
    update_branch = raw.get("update_branch", "main")
    if not isinstance(update_branch, str) or not re.fullmatch(r"[A-Za-z0-9_./-]{1,100}", update_branch):
        raise ConfigError("update_branch must be a branch name")
    update_check = raw.get("update_check_seconds", 600)
    if isinstance(update_check, bool) or not isinstance(update_check, int) or not 30 <= update_check <= 86400:
        raise ConfigError("update_check_seconds must be a whole number of seconds between 30 and 86400 (default 600)")
    log_name = raw.get("log_file", "node.log" if sys.platform == "win32" else "")
    if not isinstance(log_name, str) or any(c in log_name for c in "/\\") or log_name in (".", ".."):
        raise ConfigError("log_file must be a file name (node.log on Windows by default), or empty for no log file")
    watchdog_seconds = raw.get("watchdog_seconds", 60)
    if isinstance(watchdog_seconds, bool) or not isinstance(watchdog_seconds, int) or not (watchdog_seconds == 0 or 5 <= watchdog_seconds <= 3600):
        raise ConfigError("watchdog_seconds must be 0 (off) or a whole number of seconds between 5 and 3600 (default 60)")
    watchdog_failures = raw.get("watchdog_failures", 3)
    if isinstance(watchdog_failures, bool) or not isinstance(watchdog_failures, int) or not 1 <= watchdog_failures <= 20:
        raise ConfigError("watchdog_failures must be a whole number between 1 and 20 (default 3)")
    watchdog_exit = raw.get("watchdog_exit", False)
    if not isinstance(watchdog_exit, bool):
        raise ConfigError("watchdog_exit must be true or false (default false)")
    cache_ram = raw.get("adhoc_cache_ram_mb", 0)
    if isinstance(cache_ram, bool) or not isinstance(cache_ram, int) or not 0 <= cache_ram <= 1_048_576:
        raise ConfigError("adhoc_cache_ram_mb must be a whole number of MiB between 0 (off) and 1048576")
    cache_ram_choices = raw.get("adhoc_cache_ram_choices_mb", [0, 2048, 8192, 16384])
    if (not isinstance(cache_ram_choices, list) or not cache_ram_choices or len(cache_ram_choices) > 12
            or any(isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= 1_048_576 for n in cache_ram_choices)):
        raise ConfigError("adhoc_cache_ram_choices_mb must be a short list of sizes in MiB between 0 (off) and 1048576")
    rescan_retry = raw.get("engine_rescan_retry_seconds", 600)
    if isinstance(rescan_retry, bool) or not isinstance(rescan_retry, int) or not 0 <= rescan_retry <= 86400:
        raise ConfigError("engine_rescan_retry_seconds must be a whole number of seconds between 0 and 86400 (default 600)")
    adhoc_cache = raw.get("adhoc_cache_type", "q8_0")
    if not isinstance(adhoc_cache, str) or not re.fullmatch(r"[a-z0-9_]{2,8}", adhoc_cache):
        raise ConfigError("adhoc_cache_type must be a cache type such as f16, q8_0 or q4_0")
    model_folders = raw.get("model_folders") or []
    if not isinstance(model_folders, list) or any(not isinstance(f, str) or not f.startswith("/") or ".." in f.split("/") or "\x00" in f for f in model_folders):
        raise ConfigError("model_folders must be a list of absolute folder paths without '..', for example [/mnt/models, /home/me/llama]")
    search_depth = raw.get("model_search_depth", 3)
    if isinstance(search_depth, bool) or not isinstance(search_depth, int) or not 0 <= search_depth <= 6:
        raise ConfigError("model_search_depth must be a whole number of levels between 0 and 6 (default 3)")
    headers_name = raw.get("model_headers_file", "model_headers.json")
    if headers_name in (None, "", False):
        headers_name = None
    elif not isinstance(headers_name, str) or "/" in headers_name or "\\" in headers_name:
        raise ConfigError("model_headers_file must be a file name (default model_headers.json), or empty to keep what the headers say in memory only")
    engine_scan_unlisted = raw.get("engine_scan_unlisted", False)
    if not isinstance(engine_scan_unlisted, bool):
        raise ConfigError("engine_scan_unlisted must be true or false")
    engine_caps_name = raw.get("engine_caps_file", "engine_caps.json")
    if not isinstance(engine_caps_name, str) or not engine_caps_name or "/" in engine_caps_name or "\\" in engine_caps_name:
        raise ConfigError("engine_caps_file must be a file name (default engine_caps.json)")
    suspend_enabled = raw.get("suspend_enabled", False)
    if not isinstance(suspend_enabled, bool):
        raise ConfigError("suspend_enabled must be true or false")
    power = raw.get("power", "sudo")
    if power not in ("sudo", "systemd"):
        raise ConfigError("power must be sudo or systemd: sudo runs node_shutdown and node_suspend through the sudoers rule install.sh writes; "
                          "systemd runs systemctl as this user with no sudo, and needs a polkit rule that allows it")
    recipe_images = raw.get("recipe_images") or []
    if not isinstance(recipe_images, list) or any(not isinstance(i, str) or not _IMAGE_NAME.fullmatch(i) for i in recipe_images):
        raise ConfigError("recipe_images must be a list of image names such as llama-cpp-rocm63:v2 (letters, digits, . _ / : -)")
    model_share = raw.get("model_share", False)
    if not isinstance(model_share, bool):
        raise ConfigError("model_share must be true or false")
    share_token = raw.get("share_token_sha256")
    share_token = share_token.lower() if isinstance(share_token, str) else share_token
    if share_token is not None and (not isinstance(share_token, str) or not re.fullmatch(r"[0-9a-f]{64}", share_token)):
        raise ConfigError("share_token_sha256 must be the 64-character hex SHA-256 of the share token (see: ainode token --share)")
    if model_share and share_token is None:
        raise ConfigError("model_share: true needs share_token_sha256: the neighbour presents a token of its own (ainode token --write config.yaml --share)")
    if share_token is not None and share_token == token:
        raise ConfigError("share_token_sha256 must be a different token from token_sha256: the share token only reads model files, the main token controls the node")
    hashes_name = raw.get("hashes_file", "model_hashes.json")
    if hashes_name in (None, "", False):
        hashes_name = None
    elif not isinstance(hashes_name, str):
        raise ConfigError("hashes_file must be a file name (default model_hashes.json), or empty to keep no cache of the SHA-256 of the models")
    hf_repos = raw.get("hf_repos") or []
    if not isinstance(hf_repos, list) or any(not isinstance(i, str) or not HF_REPO.fullmatch(i) for i in hf_repos):
        raise ConfigError("hf_repos must be a list of Hugging Face repos written owner/name, such as unsloth/Qwen3-4B-GGUF")
    hf_token_file = raw.get("hf_token_file")
    if hf_token_file is not None and (not isinstance(hf_token_file, str) or not _SSH_PATH.fullmatch(hf_token_file)):
        raise ConfigError("hf_token_file must be a file path without spaces (relative to config.yaml, or absolute)")
    rocm_render_group = raw.get("rocm_render_group", False)
    if not isinstance(rocm_render_group, bool):
        raise ConfigError("rocm_render_group must be true or false")
    nvidia_mode = raw.get("nvidia_mode", "gpus")
    if nvidia_mode not in NVIDIA_MODES:
        raise ConfigError("nvidia_mode must be 'gpus' (--gpus device=N, needs nvidia-container-toolkit) or 'cdi' (--device nvidia.com/gpu=N)")
    bind_text, bind_interface = resolve_bind(raw["bind"], _bind_resolver[0])
    trusted = parse_trusted_networks(raw.get("trusted_networks"))
    publish = raw.get("publish", "bind")
    if publish not in ("bind", "all"):
        raise ConfigError("publish must be 'bind' (model ports only on the node's address) or 'all'")
    model_bind = raw.get("model_bind")
    if model_bind is not None:
        if not isinstance(model_bind, str):
            raise ConfigError("model_bind must be an IP address written as text, for example \"127.0.0.1\"")
        try:
            model_bind = ipaddress.ip_address(model_bind)
        except ValueError:
            raise ConfigError(f"model_bind {model_bind!r} is not an IP address (host names are not accepted)") from None
        if publish == "all":
            raise ConfigError("model_bind and `publish: all` contradict each other: use model_bind alone (0.0.0.0 means every interface)")
    timeout = raw.get("load_timeout_seconds", 180)
    interval = raw.get("health_interval_seconds", 2)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 10 <= timeout <= 3600:
        raise ConfigError("load_timeout_seconds must be a number between 10 and 3600")
    if not isinstance(interval, (int, float)) or isinstance(interval, bool) or not 0 <= interval <= 60:
        raise ConfigError("health_interval_seconds must be a number between 0 and 60")
    network = raw.get("network", "private")
    if network not in ("private", "any"):
        raise ConfigError("network must be 'private' (one private IPv4 address, the default) or 'any' (any address, needs a token)")
    if network == "any" and publish == "all":
        raise ConfigError("`publish: all` is for private networks only: with `network: any` the models have no authentication, "
                          "so they stay on this machine unless you choose an address with model_bind")
    if network == "any" and token is None:
        raise ConfigError("network: any is refused without a token: the node would be open to anyone who can reach it. "
                          f"Run `ainode token --write {path.name}` first, or use `network: private`")
    if network == "any" and lan_trust:
        raise ConfigError("lan_trust (low protection) is refused with `network: any`: it is only for a node on a private LAN. Remove lan_trust, or use `network: private`")
    tls: dict[str, Path | None] = {}
    for key in ("tls_cert", "tls_key"):
        value = raw.get(key)
        if value is None:
            tls[key] = None
            continue
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{key} must be the path of a file")
        tls[key] = (base / value).resolve()
        if not tls[key].is_file():
            raise ConfigError(f"{key}: {tls[key]} does not exist")
    if (tls["tls_cert"] is None) != (tls["tls_key"] is None):
        raise ConfigError("tls_cert and tls_key must be given together")
    if model_share and network == "any" and tls["tls_cert"] is None:
        raise ConfigError("model_share: true with network: any needs TLS (tls_cert and tls_key): the share token would travel in clear text")
    hosts = raw.get("allowed_hosts") or []
    if not isinstance(hosts, list) or any(not isinstance(h, str) or not _HOSTNAME.match(h) for h in hosts):
        raise ConfigError("allowed_hosts must be a list of host names or IP addresses without scheme or port (for example node.example.com)")
    return NodeConfig(
        name=str(raw["name"]),
        bind=validate_bind_address(bind_text, network, trusted),
        bind_interface=bind_interface,
        port=port,
        mode=mode,
        presets_dir=(base / raw.get("presets_dir", "presets")).resolve(),
        audit_log=(base / raw.get("audit_log", "audit.jsonl")).resolve(),
        audit_max_mb=audit_max_mb,
        clock_doubt_hours=doubt_hours,
        archive_dir=(base / archive_dir).resolve(),
        benchmarks_max_rows=bench_rows,
        token_sha256=token,
        container_prefix=prefix,
        gpus=parsed_gpus,
        gpu_specs=gpu_specs,
        nvidia_mode=nvidia_mode,
        rocm_render_group=rocm_render_group,
        config_file=path,
        cpu_threads=cpu_threads,
        engine_paths=dict(engine_paths),
        ui_control=ui_control,
        shell_access=shell_access,
        shell_risk_accepted=shell_accepted.strip(),
        shell_until=shell_until,
        recipes_enabled=recipes_enabled,
        suspend_enabled=suspend_enabled,
        power=power,
        recipe_images=tuple(dict.fromkeys(recipe_images)),
        model_share=model_share,
        share_token_sha256=share_token,
        share_peers=parse_share_peers(raw.get("share_peers"), base),
        hashes_file=(base / hashes_name).resolve() if hashes_name else None,
        hf_repos=tuple(dict.fromkeys(hf_repos)),
        hf_token_file=(base / Path(hf_token_file).expanduser()).resolve() if hf_token_file else None,
        ssh_sources=parse_ssh_sources(raw.get("ssh_sources"), base),
        publish=publish,
        load_timeout_seconds=timeout,
        health_interval_seconds=float(interval),
        profiles_dir=(base / raw.get("profiles_dir", "profiles")).resolve(),
        network=network,
        tls_cert=tls["tls_cert"],
        tls_key=tls["tls_key"],
        allowed_hosts=tuple(h.lower() for h in hosts),
        model_bind=model_bind,
        trusted_networks=trusted,
        lan_trust=lan_trust,
        peers=parse_peers(raw.get("peers"), trusted),
        engines_file=(base / raw.get("engines_file", "engines.json")).resolve(),
        devices_file=(base / raw.get("devices_file", "devices.json")).resolve(),
        disk_warn_pct=disk_warn_pct,
        disk_crit_pct=disk_crit_pct,
        fan_stop_ok_below_c=fan_stop_ok_below_c,
        sensors_ignore=tuple(dict.fromkeys(sensors_ignore)),
        model_metrics=model_metrics,
        history_interval_seconds=history_interval,
        history_hours=history_hours,
        trend_file=(base / trend_name).resolve() if trend_name else None,
        history_file=(base / history_name).resolve() if history_name else None,
        pcie_warn_per_hour=pcie_warn,
        pcie_file=(base / pcie_name).resolve() if pcie_name else None,
        gpu_health=gpu_health,
        gpu_heat=gpu_heat,
        gpu_no_read=tuple(gpu_no_read),
        alert_memory_hours=alert_hours,
        fans_state_file=Path(fans_name) if fans_name else None,
        fans_state_max_age_s=fans_age,
        adhoc_port_start=adhoc_port,
        adhoc_context=adhoc_context,
        adhoc_cache_type=adhoc_cache,
        adhoc_fit_min_context=adhoc_fit_ctx,
        adhoc_fit_margin_mb=adhoc_fit_margin,
        engine_rescan_retry_seconds=rescan_retry,
        adhoc_cache_ram_mb=cache_ram,
        update_repo=update_repo,
        update_branch=update_branch,
        update_check_seconds=update_check,
        log_file=(base / log_name).resolve() if log_name else None,
        watchdog_seconds=watchdog_seconds,
        watchdog_failures=watchdog_failures,
        watchdog_exit=watchdog_exit,
        adhoc_cache_ram_choices_mb=tuple(dict.fromkeys(cache_ram_choices)),
        model_folders=tuple(dict.fromkeys(f.rstrip("/") or "/" for f in model_folders)),
        model_search_depth=search_depth,
        model_headers_file=(base / headers_name).resolve() if headers_name else None,
        engine_caps_file=(base / engine_caps_name).resolve(),
        engine_scan_unlisted=engine_scan_unlisted,
        network_check_interval_seconds=net_interval,
        network_check_lan=raw.get("network_check_lan", True),
        network_check_internet=raw.get("network_check_internet", True),
        internet_check_host=internet_host,
        lan_check_host=lan_host,
        prefs_file=(base / raw.get("prefs_file", "ui_prefs.json")).resolve(),
        benchmarks_file=(base / raw.get("benchmarks_file", "benchmarks.jsonl")).resolve(),
        base_dir=base,
    )


def find_duplicate_keys(path: str | Path) -> list[str]:
    """Keys written twice in the same mapping (YAML silently keeps the last one). One message per duplicate, with line numbers."""
    try:
        root = yaml.compose(Path(path).read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except (OSError, yaml.YAMLError):
        return []
    found: list[str] = []

    def walk(node, where: str = ""):
        if isinstance(node, yaml.MappingNode):
            first: dict = {}
            for key_node, value_node in node.value:
                if isinstance(key_node, yaml.ScalarNode):
                    name = key_node.value
                    if name in first:
                        found.append(f"'{where + name}' appears twice (line {first[name]} and line {key_node.start_mark.line + 1}); "
                                     "the last one wins")
                    else:
                        first[name] = key_node.start_mark.line + 1
                    walk(value_node, f"{where}{name}.")
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                walk(item, where)

    walk(root)
    return found

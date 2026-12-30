"""Command line: `ainode serve`, `ainode doctor`, `ainode token`."""
from __future__ import annotations

import argparse
import errno
import importlib
import os
import secrets
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .audit import AuditLog
from . import cpumon, gpubackends, gpudetect, identity, shellaccess, tokens
from . import inventory as inventory_mod
from . import recipes as recipes_mod
from .config import ConfigError, find_duplicate_keys, hash_token, is_private_address, load_config, url_host
from .executor import Executor, SubprocessExecutor
from .launcher import BadRequest, cards_for
from .service import SHUTDOWN_BIN, SHUTDOWN_MESSAGE, SUSPEND_COMMAND
from .inventory import collect
from .presets import PresetError, load_presets
from .profiles import ProfileError, load_profiles

_MODULES = ("mcp", "uvicorn", "starlette", "yaml", "pydantic")


@dataclass(frozen=True)
class Check:
    name: str
    status: str          # "ok" | "warn" | "fail"
    detail: str


def _network_identity_checks(cfg, executor) -> list[Check]:
    """Wake-on-LAN on the interface(s) the node listens on, and whether the configured peers are on a network this node is connected to."""
    try:
        interfaces = identity.collect(executor)["interfaces"]
    except Exception as e:                                           # a diagnostic must not break the others
        return [Check("wake-on-LAN", "warn", f"could not read the network interfaces ({e.__class__.__name__})")]
    checks: list[Check] = []
    if not cfg.bind.is_unspecified:
        owner = next(((i, e) for i in interfaces for e in i["ipv4"] if e["address"] == str(cfg.bind)), None)
        if cfg.bind_interface:
            checks.append(Check("bind address", "ok", f"interface {cfg.bind_interface}, which has {cfg.bind} now: the node takes the address the interface has when it starts "
                                                      "(if DHCP gives it another one later, restart the service)"))
        elif owner and owner[1].get("dynamic"):
            checks.append(Check("bind address", "warn",
                                f"{cfg.bind} on {owner[0]['name']} was given by DHCP and can change. The node listens on exactly this address, so after a change the service "
                                f"keeps failing to start (it stays 'activating'). Reserve this address for the machine in the router, or write the interface name instead: bind: {owner[0]['name']}"))
    if cfg.bind.is_unspecified:
        mine = [i for i in interfaces if i["ipv4"] and i["state"] == "up"]
    else:
        mine = [i for i in interfaces if any(e["address"] == str(cfg.bind) for e in i["ipv4"])]
    mine = [i for i in mine if i["kind"] == "physical"]               # a virtual interface cannot receive a magic packet
    if mine:
        off = [i for i in mine if not i["wol"]["enabled"]]
        if off:
            how = "; ".join(f"{i['name']}: {i['wol'].get('note') or 'the kernel flag is off'}" for i in off)
            first = off[0]["name"]
            checks.append(Check("wake-on-LAN", "warn",
                                f"not enabled ({how}). To be able to wake this machine from another one on the LAN: `sudo ethtool -s {first} wol g` and "
                                f"`echo enabled | sudo tee /sys/class/net/{first}/device/power/wakeup` (both are lost at reboot unless made persistent; "
                                "the planned recipe `wol_enable` will do it), and enable Wake on LAN in the BIOS/UEFI. Not needed if this machine is never woken remotely"))
        else:
            checks.append(Check("wake-on-LAN", "ok", f"the kernel allows wake on {', '.join(i['name'] for i in mine)} (best effort: the card and the BIOS must allow it too)"))
    if cfg.peers:
        networks = identity.local_networks(interfaces)
        lost = [p.name for p in cfg.peers if not any(p.broadcast in n for n in networks)]
        checks.append(Check("peers", "warn" if lost else "ok",
                            (f"no interface of this node is on the network of {', '.join(lost)}: a magic packet is a LAN broadcast and cannot reach it "
                             "(wake it from a machine on its own LAN)") if lost
                            else f"{len(cfg.peers)} peer(s): {', '.join(p.name for p in cfg.peers)}, each on a network this node is connected to"))
    return checks


SHUTDOWN_PENDING = "/run/systemd/shutdown/scheduled"          # exists while a shutdown is planned
_SUDO_REFUSED = ("password is required", "authentication is required", "not allowed", "not in the sudoers", "may not run")


class _Proof:
    """Result of the real call: truthy when sudo accepted it, falsy with the reason when sudo refused it."""

    def __init__(self, accepted: bool, reason: str = ""):
        self.accepted, self.reason = accepted, reason

    def __bool__(self) -> bool:
        return self.accepted


def _sudo_real_call(executor) -> "_Proof | None":
    """The only harmless way to prove a sudoers rule on this machine: RUN the cancel (`shutdown -c`), which changes nothing when no shutdown is planned.
    None when one is planned (the call would cancel it: it is not made). `sudo -n -l` alone can say yes where sudo-rs then refuses the real call."""
    if executor.run(["test", "-e", SHUTDOWN_PENDING]).ok:
        return None
    result = executor.run(["sudo", "-n", SHUTDOWN_BIN, "-c"])
    text = (result.stderr or "").strip()
    if not result.ok and any(w in text.lower() for w in _SUDO_REFUSED):
        return _Proof(False, text.splitlines()[0] if text else "refused")
    return _Proof(True)                                      # it ran (an error of shutdown itself, such as "no shutdown scheduled", still means sudo let it through)


def _sudo_full_proof(names: str, executor) -> Check:
    """`doctor --prove-sudo`: the exact call `node_shutdown` makes, then the cancel at once. The case seen on NODE_A (sudo-rs) was `shutdown -h +1 <message>` refused while
    `shutdown -c` passed, so only this call proves the rule. It schedules a power-off for one minute and cancels it in the same breath; it is not made when one is planned already."""
    if executor.run(["test", "-e", SHUTDOWN_PENDING]).ok:
        return Check("sudo", "warn", "--prove-sudo was not run: a shutdown is already scheduled (cancel it, or let it happen, then ask again)")
    planned = executor.run(["sudo", "-n", SHUTDOWN_BIN, "-h", "+1", SHUTDOWN_MESSAGE])
    cancelled = executor.run(["sudo", "-n", SHUTDOWN_BIN, "-c"])
    if planned.ok and not cancelled.ok:
        return Check("sudo", "fail", f"the one-minute shutdown was scheduled and could NOT be cancelled ({(cancelled.stderr or '').strip()}): run `sudo shutdown -c` NOW")
    if not planned.ok:
        return Check("sudo", "warn", f"the real `shutdown -h +1` call was refused although `sudo -n -l` lists it: {(planned.stderr or '').strip().splitlines()[0] if planned.stderr else 'refused'}. "
                                     "node_shutdown will fail: compare /etc/sudoers.d/ainode with `readlink -f /usr/sbin/shutdown`.")
    return Check("sudo", "ok", f"sudo allows without a password: {names} (proved: `shutdown -h +1` was accepted and cancelled at once)")


def _sudo_checks(cfg, executor, prove: bool = False) -> list[Check]:
    """Can the node run, without a password, the root commands its own tools need? Asked with `sudo -n -l <command>`, which runs nothing.

    Found on NODE_A (Ubuntu 26.04): node_shutdown failed with "interactive authentication is required" although the sudoers file
    was exactly what install.sh writes. That wording is sudo-rs, the Rust sudo newer Ubuntu releases ship; it did not accept the rule.
    Caution: with sudo-rs `sudo -n -l` said yes where the real call was refused (a message of several words), so an ok here is necessary, not proof.
    """
    if sys.platform == "win32" or cfg.mode.value != "operational":
        return []                                             # read_only never runs these commands; Windows has no sudo
    if cfg.power == "systemd":
        return [Check("power", "ok", "power: systemd, so node_shutdown and node_suspend run `systemctl` as this user with no sudo. Doctor does not check "
                                     "the polkit rule that must allow it: test node_shutdown_cancel and node_suspend by hand")]
    wanted = [("shutdown", [SHUTDOWN_BIN, "-h", "+1", SHUTDOWN_MESSAGE]), ("shutdown cancel", [SHUTDOWN_BIN, "-c"])]
    if cfg.suspend_enabled:
        wanted.append(("suspend", list(SUSPEND_COMMAND[2:])))
    denied = [name for name, command in wanted if not executor.run(["sudo", "-n", "-l", *command]).ok]
    if not denied:
        names = ", ".join(name for name, _ in wanted)
        proof = _sudo_real_call(executor)
        if prove and proof:
            return [_sudo_full_proof(names, executor)]
        if proof is None:
            return [Check("sudo", "ok", f"sudo allows without a password: {names} (listed by `sudo -n -l`; the real call was not tried because a shutdown is scheduled)")]
        if proof:
            return [Check("sudo", "ok", f"sudo allows without a password: {names} (listed, and the real `shutdown -c` was accepted)")]
        return [Check("sudo", "warn", f"`sudo -n -l` lists {names}, but the real call `sudo -n {SHUTDOWN_BIN} -c` was refused: {proof.reason}. node_shutdown / node_suspend will fail. "
                                      "This is what sudo-rs does with a rule it lists but does not apply: compare /etc/sudoers.d/ainode with `readlink -f /usr/sbin/shutdown`.")]
    version = executor.run(["sudo", "--version"])
    rs = " This machine uses sudo-rs, which can read the same rule differently from classic sudo: compare `sudo -n -l` with /etc/sudoers.d/ainode and the real path of /usr/sbin/shutdown (`readlink -f`)." if "sudo-rs" in version.stdout else ""
    return [Check("sudo", "warn", f"sudo does not allow this user to run, without a password: {', '.join(denied)}. node_shutdown / node_suspend will fail "
                                  f"(run sudo ./install.sh again, or check /etc/sudoers.d/ainode).{rs}")]


def _cards_exist(gpu: str, cfg) -> bool:
    """Whether the node would accept this GPU choice of a preset: one card, "both", a set such as "1,2", or the cpu."""
    try:
        return bool(cards_for(gpu, list(cfg.gpus)))
    except BadRequest:
        return False


def _no_image(preset, cfg, card: str) -> bool:
    try:
        preset.image_for(cfg.spec_for(card).backend)
    except KeyError:
        return True
    return False


def _probe_health(cfg) -> str | None:
    """Is the process that holds the node's port this node? Ask it: GET /health. Returns a short description, or None when it is not (or cannot be told)."""
    import json
    import ssl
    import urllib.request
    scheme = "https" if cfg.tls else "http"
    context = ssl.create_default_context(cafile=str(cfg.tls_cert)) if cfg.tls else None           # the node's own certificate is trusted, nothing is switched off
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))      # the node's own address: never through a proxy
        with opener.open(f"{scheme}://{url_host(cfg.bind)}:{cfg.port}/health", timeout=2) as r:
            body = json.loads(r.read().decode())
    except Exception:
        return None
    if not isinstance(body, dict) or body.get("status") != "alive" or ("node" in body and body["node"] != cfg.name):
        return None
    return f"answers /health as '{body.get('node', cfg.name)}'"


def _gpu_detect_checks(cfg, sys_root: Path, host_root: Path) -> list[Check]:
    """The GPUs the machine has (sysfs), against the ones in config.yaml. Detection only: nothing is enabled for the person."""
    found = gpudetect.detect(sys_root, host_root / "dev")
    if not found:
        return [Check("detected gpus", "ok", "no GPU render node found: a node without a GPU runs models on the cpu")]
    configured = gpudetect.configured_nodes(cfg.gpus)
    unusable = [g for g in found if g["usable"] is False]
    loose = [g for g in found if g["usable"] is not False and g["suggested_backend"] and g["render_node"] not in configured]
    checks = []
    names = lambda gs: "; ".join(f"{g['render_node']} {g['vendor']} {g['vendor_id']}:{g['device_id']}" + (f" -> {g['suggested_backend']}" if g["suggested_backend"] else "") for g in gs)  # noqa: E731
    if unusable:
        checks.append(Check("detected gpus (seen but not usable)", "ok", "; ".join(f"{g['render_node']} {g['vendor_id']}:{g['device_id']}: {g['reason']}" for g in unusable)))
    if loose:
        checks.append(Check("detected gpus", "warn", f"found but not in config.yaml 'gpus': {names(loose)}. Nothing is enabled automatically: run `ainode gpus` for a block to paste once you have checked it"))
    elif not unusable or len(found) > len(unusable):
        checks.append(Check("detected gpus", "ok", f"{len(found) - len(unusable)} found and configured: {names([g for g in found if g['usable'] is not False])}"))
    return checks


def _cpu_checks(cfg, presets: dict, proc_root: Path, sys_root: Path) -> list[Check]:
    """The CPU: its instruction-set level (the thing that crashes an image built for a newer one), presets it cannot run, threads, battery."""
    info = inventory_mod.cpu_info(proc_root)
    checks = [Check("cpu", "ok" if info["model"] else "warn",
                    f"{info['model'] or 'unknown model'}: {info['logical_cores'] or '?'} logical / {info['physical_cores'] or '?'} physical cores, instruction-set level {info['level']}"
                    + ("" if info["x86"] else " (not an x86 CPU: the levels do not apply, treated as baseline)"))]
    level = inventory_mod.LEVELS.index(info["level"])
    stuck = []
    for p in presets.values():
        need = inventory_mod.LEVELS.index(p.requires_cpu) if p.requires_cpu else 0
        if need > level:
            stuck.append(f"{p.id} (needs {p.requires_cpu})")
        elif p.allows_cpu:
            try:
                p.image_for("cpu", info["level"])
            except KeyError:
                stuck.append(f"{p.id} (no image for the {info['level']} level)")
    checks.append(Check("preset cpu levels", "warn" if stuck else "ok",
                        f"this CPU is {info['level']} and cannot run: {', '.join(stuck)} (they would crash or be refused)" if stuck else f"every preset has an image its CPU ({info['level']}) can run"))
    if cfg.cpu_threads and info["logical_cores"] and cfg.cpu_threads > info["logical_cores"]:
        checks.append(Check("cpu_threads", "warn", f"cpu_threads is {cfg.cpu_threads} but this CPU has {info['logical_cores']} logical cores: {info['logical_cores']} will be used"))
    bat = cpumon.battery(sys_root)
    if bat is not None:
        pct = ", ".join(f"{b['name']} {b['capacity_pct']}% {b['status']}" for b in bat["batteries"])
        checks.append(Check("power", "warn" if bat["on_battery"] else "ok",
                            f"running on battery ({pct}): a node that stays up should be on AC power" if bat["on_battery"] else f"on AC power ({pct})"))
    return checks


def run_doctor(config_path: str, executor: Executor | None = None, check_port: bool = True,
               token_file: str | None = None, sys_root: str | Path = "/sys", proc_root: str | Path = "/proc", host_root: str | Path = "/",
               health_probe=None, prove_sudo: bool = False) -> list[Check]:
    """Everything that commonly stops a node from starting, checked without starting it."""
    executor = executor or SubprocessExecutor()
    checks: list[Check] = []
    # The service runs with THIS interpreter: a missing module here is the classic "extension cannot connect".
    missing = []
    for m in _MODULES:
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
    checks.append(Check("python modules", "fail" if missing else "ok",
                        f"missing in {sys.executable}: {', '.join(missing)} (pip install -e .)" if missing else f"all present in {sys.executable}"))
    dupes = find_duplicate_keys(config_path)
    checks.append(Check("duplicate keys", "fail" if dupes else "ok", "; ".join(dupes) if dupes else "none"))
    try:
        cfg = load_config(config_path)
    except ConfigError as e:
        return checks + [Check("config", "fail", str(e))]
    checks.append(Check("config", "ok", f"{cfg.name} on {url_host(cfg.bind)}:{cfg.port}"
                                        + (f" (bind: interface {cfg.bind_interface})" if cfg.bind_interface else "") + f", mode {cfg.mode.value}, network {cfg.network}"))
    if check_port:
        s = socket.socket(socket.AF_INET6 if cfg.bind.version == 6 else socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((str(cfg.bind), cfg.port))
            checks.append(Check("listen address", "ok", f"{url_host(cfg.bind)}:{cfg.port} is free"))
        except OSError as e:
            if e.errno == errno.EADDRINUSE and (mine := (health_probe or _probe_health)(cfg)) is not None:
                checks.append(Check("listen address", "ok", f"{url_host(cfg.bind)}:{cfg.port} is in use by this node itself, which is running ({mine})"))
            else:
                why = ("this address is not assigned to the machine (did DHCP give it another one? see `ip -4 addr`; write the interface name as bind to follow it)"
                       if e.errno == errno.EADDRNOTAVAIL
                       else "the port is already in use by another program" if e.errno == errno.EADDRINUSE else e.strerror)
                checks.append(Check("listen address", "fail", f"{url_host(cfg.bind)}:{cfg.port}: {why}"))
        finally:
            s.close()
    try:
        presets = load_presets(cfg.presets_dir)
        checks.append(Check("presets", "ok" if presets else "warn", f"{len(presets)} preset(s) in {cfg.presets_dir}"))
        bad = sorted(f"{p.id}:{k}" for p in presets.values() for k in p.gpus if not _cards_exist(k, cfg))
        cpu_only = bool(presets) and not cfg.gpus and any(p.allows_cpu for p in presets.values())
        checks.append(Check("preset GPUs", "fail" if bad else ("ok" if cfg.gpus or cpu_only else "warn"),
                            f"preset(s) use GPUs missing from config.yaml 'gpus': {', '.join(bad)}" if bad
                            else (f"configured: {', '.join(sorted(cfg.gpus, key=int))}" if cfg.gpus
                                  else "no presets found" if not presets
                                  else "no GPU configured: this node runs models on the cpu" if cpu_only else "no GPU configured: presets cannot be loaded")))
        checks += _cpu_checks(cfg, presets, Path(proc_root), Path(sys_root))
        checks += _gpu_detect_checks(cfg, Path(sys_root), Path(host_root))
        no_image = sorted(f"{p.id}:{k}" for p in presets.values() for k in (p.gpus or cfg.gpus) if k in cfg.gpus and not p.is_command and _no_image(p, cfg, k))
        if no_image:
            checks.append(Check("preset images", "warn", f"no image for the backend of: {', '.join(no_image)} (loading a model there is refused)"))
        missing = sorted(f"{p.id} ({p.file})" for p in presets.values() if not p.is_command and not any((Path(f) / p.file).is_file() for f in p.folders))
        checks.append(Check("model files", "warn" if missing else "ok",
                            f"not found: {', '.join(missing)}" if missing else "all present"))
        try:
            profiles = load_profiles(cfg.profiles_dir, presets, cfg)
            checks.append(Check("profiles", "ok", f"{len(profiles)} profile(s) in {cfg.profiles_dir}" if profiles else "none (no profiles to load)"))
        except ProfileError as e:
            checks.append(Check("profiles", "fail", str(e)))
    except PresetError as e:
        checks.append(Check("presets", "fail", str(e)))
    v6 = [i["name"] for i in collect()["interfaces"] if i["ipv6_enabled"]] if cfg.network == "private" else []
    checks.append(Check("IPv6", "warn" if v6 else "ok",
                        f"IPv6 is enabled on {', '.join(v6)}: switch it off on the node's interface" if v6
                        else ("off on every interface" if cfg.network == "private" else "not checked: `network: any` allows IPv6 on purpose")))
    exposure = cfg.model_exposure()
    if exposure:
        severity, problem = exposure
        advice = ("it is what the old script did and the node is bound to a private address, but set model_bind to a private address if you can"
                  if severity == "warn" else "set model_bind to 127.0.0.1 or a private address")
        checks.append(Check("model ports", severity, f"{problem}. The model servers have no authentication of their own, so the node token does "
                                                     f"not protect them: {advice}"))
    else:
        addr = cfg.model_address
        kind = ("this machine only" if addr.is_loopback else
                "inside trusted_networks" if not is_private_address(addr) else "private address")
        checks.append(Check("model ports", "ok", f"published on {url_host(addr)} ({kind})"))
    if cfg.lan_trust:
        elevated = [n for n, on in (("recipes", cfg.recipes_enabled), ("shell", cfg.shell_access), ("ui_control", cfg.ui_control)) if on]
        checks.append(Check("low protection", "warn", "callers from " + ", ".join(str(n) for n in cfg.lan_trust) + " need no token"
                            + (f"; {', '.join(elevated)} on" + ("" if cfg.token_sha256 else " WITHOUT a token: the node answers only that LAN") if elevated else "")
                            + ". Check that nothing untrusted (guest wifi, a router that forwards ports) is inside those networks"))
    if cfg.trusted_networks:
        checks.append(Check("trusted networks", "ok", "addresses inside " + ", ".join(str(n) for n in cfg.trusted_networks) + " count as private"))
    checks += _network_identity_checks(cfg, executor)
    if cfg.network == "any":
        checks.append(Check("tls", "ok" if cfg.tls else "warn",
                            "HTTPS is on" if cfg.tls else "no TLS: with `network: any` the token travels in clear text; set tls_cert and tls_key (or put a TLS proxy in front)"))
    elif cfg.tls:
        checks.append(Check("tls", "ok", "HTTPS is on"))
    r = executor.run(["docker", "version", "--format", "{{.Server.Version}}"])
    checks.append(Check("docker", "ok" if r.ok else "warn", f"server {r.stdout.strip()}" if r.ok else (r.stderr.strip() or "not available")))
    if cfg.gpu_no_read:
        unread = cfg.unread(sys_root)
        checks.append(Check("gpu_no_read", "ok" if len(unread) == len(cfg.gpu_no_read) else "warn",
                            f"never read by the node: {', '.join(sorted(unread)) or 'none found'} (of {', '.join(cfg.gpu_no_read)}). The fan daemon has its own config and still reads its sensors"))
    for backend, cards in gpubackends.backends_in_use(cfg, executor, sys_root, host_root):          # a missing tool or file is a warning, never a failure
        checks += [Check(name, status, detail) for name, status, detail in backend.doctor(cards)]
    checks += _sudo_checks(cfg, executor, prove_sudo)
    checks.append(Check("recipes", "ok", (f"on (level 2); image_pull may pull: {', '.join(cfg.recipe_images) or 'nothing, recipe_images is empty'}")
                        if cfg.recipes_enabled else "off (recipes_enabled: false)"))
    if cfg.recipes_enabled:                                  # the root recipes need the helper; without it only image_pull and the detection work
        problems = recipes_mod.helper_problems()
        if problems:
            checks.append(Check("recipe helper", "warn", "; ".join(problems) + ". The recipes that need root will not be offered"))
        else:
            missing = [r for r in (*recipes_mod.ROOT_STEPS, "--wol-interfaces") if not executor.run(["sudo", "-n", "-l", recipes_mod.HELPER_PATH, r]).ok]
            checks.append(Check("recipe helper", "warn" if missing else "ok",
                                f"installed, but sudo does not allow this user to run it for: {', '.join(missing)} (run install.sh --with-recipes again)" if missing
                                else f"{recipes_mod.HELPER_PATH} is root-owned, not writable by others, and sudo allows its {len(recipes_mod.ROOT_STEPS)} recipes"))
    checks.append(Check("token", "ok" if cfg.token_sha256 else "warn",
                        "configured" if cfg.token_sha256 else "none configured: anyone on the LAN can call this node (fine for early tests)"))
    tfile = tokens.token_path(Path(config_path), token_file)
    if cfg.token_sha256 and tfile.exists():
        matches, why = tokens.check_token(config_path, tfile)
        checks.append(Check("token file", "ok" if matches else "fail", why))
        if tokens.token_file_is_open_to_others(tfile):
            checks.append(Check("token file permissions", "warn", f"{tfile} can be read by other users: chmod 600 {tfile}"))
    return checks


def identity_report(cfg, executor: Executor | None = None) -> list[str]:
    """Human-readable lines about the interface(s) the node listens on (what a person needs to wake this machine from another one)."""
    interfaces = identity.collect(executor or SubprocessExecutor())["interfaces"]
    if cfg.bind.is_unspecified:
        mine = [i for i in interfaces if i["ipv4"] and i["state"] == "up" and i["kind"] == "physical"]
    else:
        mine = [i for i in interfaces if any(e["address"] == str(cfg.bind) for e in i["ipv4"])]
    if not mine:
        return [f"no network interface of this machine has the address {url_host(cfg.bind)} (is it the right one?)"]
    lines = []
    for i in mine:
        wol = i["wol"]
        state = ("enabled" if wol["enabled"] else "not enabled") + (" (best effort: the kernel's flag)" if wol["supported"] else f" ({wol.get('note', 'not supported')})")
        for e in i["ipv4"] or [{"address": "-", "prefix": "-", "broadcast": None}]:
            lines += [f"interface:    {i['name']} ({i['kind']}, {i['state']})", f"mac:          {i['mac']}",
                      f"address:      {e['address']}/{e['prefix']}", f"broadcast:    {e['broadcast'] or '-'}", f"wake-on-LAN:  {state}"]
    return lines


def uvicorn_options(cfg) -> dict:
    """How uvicorn is started for a node (also used by the tests, so they exercise the same wiring)."""
    options = {"host": str(cfg.bind), "port": cfg.port, "log_level": "info"}
    if cfg.tls:
        options.update(ssl_certfile=str(cfg.tls_cert), ssl_keyfile=str(cfg.tls_key))
    if cfg.log_file:
        from uvicorn.config import LOGGING_CONFIG
        from .watchdog import log_config
        options["log_config"] = log_config(LOGGING_CONFIG, cfg.log_file)
    return options


def _serve(config_path: str) -> int:
    import uvicorn
    from .server import build_app
    from .service import NodeService
    try:
        cfg = load_config(config_path)
        presets = load_presets(cfg.presets_dir)
        profiles = load_profiles(cfg.profiles_dir, presets, cfg)
    except (ConfigError, PresetError, ProfileError) as e:
        print(f"ainode: not starting: {e}", file=sys.stderr)
        return 2
    for d in find_duplicate_keys(config_path):
        print(f"ainode: WARNING {d}", file=sys.stderr)
    if cfg.token_sha256 is None:
        print("ainode: WARNING no token configured, anyone on the LAN can call this node", file=sys.stderr)
    if cfg.model_exposure_problem():
        print(f"ainode: WARNING {cfg.model_exposure_problem()}; the model servers have no authentication of their own", file=sys.stderr)
    if cfg.network == "any" and not cfg.tls:
        print("ainode: WARNING network: any without TLS, the token travels in clear text (set tls_cert and tls_key)", file=sys.stderr)
    service = NodeService(cfg, presets, SubprocessExecutor(), AuditLog(cfg.audit_log, cfg.audit_max_mb * 1_000_000, cfg.archive_dir), profiles=profiles)
    service.restore_alarms()
    if cfg.history_interval_seconds:
        from .history import Sampler
        Sampler(service.sample, service.history).start()                 # curves for the web page, in memory only
    service.network.start()                                              # one slow reading every 15 minutes by default
    service.start_gpu_health()                                           # the gpu_health load test, once, a while after the start (only with gpu_health.load_test)
    if cfg.watchdog_seconds:
        from .watchdog import Watchdog, probe_url
        Watchdog(probe_url(str(cfg.bind), cfg.port, cfg.tls), cfg.watchdog_seconds, cfg.watchdog_failures, cfg.watchdog_exit,
                 dump_path=cfg.log_file).start()
    uvicorn.run(build_app(service), **uvicorn_options(cfg))
    return 0


def _is_terminal() -> bool:
    return sys.stdin.isatty()


def _shell_command(a) -> int:
    """`ainode shell`: show whether shell access is on; --enable shows the risks and asks for ACCETTO typed by a person; --disable removes it."""
    import getpass
    try:
        if a.disable:
            shellaccess.disable(a.config)
            print("shell access is off in the config; restart the node to apply it (the service: sudo systemctl restart <name>)")
            return 0
        if a.enable:
            if not _is_terminal():
                print("ainode: shell access is accepted by a person at a terminal: run this command yourself, it cannot be fed from a script", file=sys.stderr)
                return 1
            until = shellaccess.parse_until(a.until) if a.until else None
            if input(shellaccess.RISKS).strip() != shellaccess.ACCEPT_WORD:
                print("cancelled: shell access stays as it was")
                return 1
            accepted = shellaccess.enable(a.config, getpass.getuser(), until)
            print(f"shell access is ON in the config (accepted: {accepted}" + (f", until {until.replace(microsecond=0).isoformat()}" if until else ", no end time") + ")\n"
                  "restart the node to apply it; stop it with: ainode shell --disable")
            return 0
        cfg = load_config(a.config)
    except (shellaccess.ShellAccessError, ConfigError) as e:
        print(f"ainode: {e}", file=sys.stderr)
        return 1
    d = shellaccess.describe(cfg)
    print(f"shell access: {d['state']}" + (f" (accepted {d['accepted']}" + (f", until {d['until']}" if d.get('until') else ", no end time") + ")" if cfg.shell_access else ""))
    return 0


def _update_command(a) -> int:
    from . import update
    from .executor import SubprocessExecutor
    try:
        cfg = load_config(a.config)
        ex = SubprocessExecutor()
        state = update.check(cfg, ex, fresh=True)
        print(f"{state['repo']}@{state['branch']}: installed {(state['installed'] or 'unknown')[:7]}, latest {(state['latest'] or 'unknown')[:7]}"
              + (" (update available)" if state["update_available"] else " (up to date)" if state["update_available"] is False else ""))
        if state["error"]:
            print(f"note: {state['error']}")
        if not a.apply:
            return 0 if state["latest"] else 1
        r = update.apply(cfg, ex, windows=os.name == "nt")
        print(r["note"])
        return 0
    except (update.UpdateError, ConfigError) as e:
        print(f"ainode: {e}", file=sys.stderr)
        return 1


def _gpu_health_command(a) -> int:
    """`ainode gpu-health`: the node's own check, run here so it works with the node stopped; the exit code (0 ok, 1 warn, 2 crit) is for scripts."""
    from . import gpuhealth
    try:
        cfg = load_config(a.config)
        settings, base_dir, no_read = cfg.gpu_health, cfg.base_dir, cfg.gpu_no_read
    except ConfigError:
        settings, base_dir, no_read = gpuhealth.GpuHealthSettings(), None, ()      # no (valid) config yet: the defaults still answer
    health = gpuhealth.GpuHealth(Path("/sys"), settings, base_dir=base_dir, no_read=no_read)
    tested = health.load_saved()                                      # the load test is the running node's: this process only reads what it found
    r = health.report()
    if a.json:
        import json
        print(json.dumps(r, indent=2, default=str))
    elif not r["available"]:
        print(r["note"])
    else:
        for g in r["gpus"]:
            c = g["clocks"] or {}
            clk = " / ".join(f"{n} {c[n]['mhz']}/{c[n]['max_mhz']} MHz" for n in ("sclk", "mclk", "fclk") if n in c) or "no clock readings"
            print(f"{g['address']}  {g['card'] or '-':<6} {g['level'].upper():<4} busy {g['busy_pct']}%  {clk}  cap {g['power']['cap_w']} W (default {g['power']['default_w']})  "
                  f"level {g['perf_level']}  link {g['link']['speed_gt']} GT/s x{g['link']['width']}")
            for f in g["findings"]:
                print(f"    {f['level']}: {f['message']}")
        for f in r["findings"]:
            if not f["address"]:                                                     # a configured card no GPU matches: it belongs to no card line above
                print(f"{f['card']}  {f['level'].upper()}: {f['message']}")
        if settings.load_test:
            print("\nload test: " + (f"the node's last one, {time.strftime('%Y-%m-%d %H:%M', time.localtime(tested))}" if tested else "none saved yet (the node runs it after it starts)")
                  + "".join(f"\n  {a}: not tested, {why}" for a, why in health.skipped.items()))
        print(f"\n{r['level'].upper()}: {len(r['findings'])} finding(s). {r['note']}")
    return {"ok": 0, "warn": 1, "crit": 2}[r["level"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ainode", description="AI-Launcher-Pro node daemon")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("serve", "doctor"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="config.yaml")
        if name == "doctor":
            p.add_argument("--token-file", help="token file to check (default: token.txt next to the config)")
            p.add_argument("--prove-sudo", action="store_true", help="also make the real shutdown call (one minute) and cancel it at once, to prove the sudoers rule; not made if a shutdown is planned")
            p.add_argument("--no-port-check", action="store_true", help="do not test whether the listen port is free (use it while the node itself is running)")
    up = sub.add_parser("update", help="check GitHub for a newer commit (update_repo / update_branch in config.yaml); with --apply install it. Only when you run it: the node never updates itself")
    up.add_argument("--config", default="config.yaml")
    up.add_argument("--apply", action="store_true", help="install the newest commit (Windows: the node stops and starts again in about a minute; config and token are kept)")
    gp = sub.add_parser("gpus", help="list the GPUs this machine has (PCI vendor and device) and print a gpus: block to paste into config.yaml; changes nothing")
    gp.add_argument("--config", default="config.yaml", help="used only to say which of them are already configured")
    gh = sub.add_parser("gpu-health", help="is every GPU running at its speed? clocks under load, power cap, level, PCIe link and errors per card (the same answer as node_gpu_health); changes nothing. Exit code 0 ok, 1 warn, 2 crit")
    gh.add_argument("--config", default="config.yaml", help="its gpu_health block holds the thresholds and the values the owner declared")
    gh.add_argument("--json", action="store_true", help="print the whole answer as JSON")
    hw = sub.add_parser("hardware", help="look at the GPUs again and write them into config.yaml (a block between the hardware markers; the rest is kept, a backup is made); without --write it only shows what it would do")
    hw.add_argument("--config", default="config.yaml")
    hw.add_argument("--write", action="store_true", help="really write config.yaml")
    ident = sub.add_parser("identity", help="show the network interface(s) the node listens on: MAC, address, broadcast, wake-on-LAN flag")
    ident.add_argument("--config", default="config.yaml")
    tk = sub.add_parser("token", help="generate a token; with --write put it in a 0600 file and its hash in the config; with --check verify them")
    group = tk.add_mutually_exclusive_group()
    group.add_argument("--write", metavar="CONFIG", help="write token_sha256 into CONFIG (one line, comments kept) and the token into a 0600 file")
    group.add_argument("--check", metavar="CONFIG", help="say whether the token file matches the hash in CONFIG")
    tk.add_argument("--token-file", help="token file (default: token.txt next to the config; share_token.txt with --share)")
    tk.add_argument("--share", action="store_true", help="the SHARE token of the node's own door (model_share): share_token_sha256 in the config, share_token.txt; it only reads model files")
    tk.add_argument("--force", action="store_true", help="replace an existing token file (the old token stops working)")
    tk.add_argument("--print", dest="show", action="store_true", help="also print the token (never printed otherwise)")
    dv = sub.add_parser("devices", help="list the browsers registered as trusted for the web page; --revoke ID removes one")
    dv.add_argument("--config", default="config.yaml")
    dv.add_argument("--revoke", metavar="ID", help="stop trusting this device (its browser will ask for the token again)")
    sh = sub.add_parser("shell", help="level 3, a free shell for an AI: show its state; --enable shows the risks and asks you to type ACCETTO; --disable turns it off")
    sh.add_argument("--config", default="config.yaml")
    shg = sh.add_mutually_exclusive_group()
    shg.add_argument("--enable", action="store_true", help="turn it on (a person must type ACCETTO)")
    shg.add_argument("--disable", action="store_true", help="turn it off")
    sh.add_argument("--until", metavar="WHEN", help="with --enable: stop by itself after a duration (90m, 4h, 2d) or at a date and time (2026-11-20T18:30)")
    imp = sub.add_parser("import-presets", help="one-time import of presets from the existing flux_model.sh")
    imp.add_argument("script", help="path of flux_model.sh")
    imp.add_argument("--out", default="presets", help="directory for the YAML files (default: presets)")
    imp.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "token" and a.write:
        try:
            r = tokens.write_token(a.write, a.token_file, a.force, a.share)
        except tokens.TokenError as e:
            print(f"ainode: {e}", file=sys.stderr)
            return 1
        key = "share_token_sha256" if a.share else "token_sha256"
        print(f"{key} written to {r.config}\ntoken saved in {r.token_file} (mode 600); restart the node to use it")
        if a.share:
            print("on the node that will fetch models from this one, a curl config file (mode 600) named in its share_peers token_file, with the line:\n"
                  "  header = \"Authorization: Bearer <the token in " + str(r.token_file) + ">\"" + ("\n(token: " + r.token + ")" if a.show else ""))
        elif a.show:
            print(f"token: {r.token}")
        return 0
    if a.command == "token" and a.check:
        matches, why = tokens.check_token(a.check, a.token_file, a.share)
        print(("OK: " if matches else "FAIL: ") + why)
        return 0 if matches else 1
    if a.command == "token":
        t = secrets.token_urlsafe(32)
        print(f"token (keep it, it is not stored): {t}\n{'share_token_sha256' if a.share else 'token_sha256'}: {hash_token(t)}")
        return 0
    if a.command == "update":
        return _update_command(a)
    if a.command == "shell":
        if a.until and not a.enable:
            print("ainode: --until goes with --enable", file=sys.stderr)
            return 1
        return _shell_command(a)
    if a.command == "devices":
        from .devices import DeviceStore
        try:
            store = DeviceStore(load_config(a.config).devices_file)
        except ConfigError as e:
            print(f"ainode: {e}", file=sys.stderr)
            return 1
        if a.revoke:
            if not store.revoke(a.revoke):
                print(f"ainode: no device with id {a.revoke}", file=sys.stderr)
                return 1
            print(f"device {a.revoke} is no longer trusted")
            return 0
        rows = store.list()
        if not rows:
            print("No trusted devices. A browser becomes one when you enter the token on the node's web page and choose to trust it.")
        for r in rows:
            seen = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["last_seen"])) if r.get("last_seen") else "never"
            print(f"{r['id']}  {r['name']:<24} last seen {seen} from {r.get('last_ip') or '?'}")
        return 0
    if a.command == "import-presets":
        from pathlib import Path
        from . import importer
        try:
            parsed = importer.parse_script(Path(a.script).read_text(encoding="utf-8"))
            written = importer.write_presets(parsed, Path(a.out), a.overwrite)
        except (OSError, importer.ImportError_) as e:
            print(f"ainode: import failed: {e}", file=sys.stderr)
            return 1
        print(f"{len(written)} preset(s) written to {a.out}: {', '.join(p.stem for p in written)}")
        print("Put the GPU device map in config.yaml:\n" + importer.gpus_snippet(parsed))
        return 0
    if a.command == "gpus":
        found = gpudetect.detect()
        configured = set()
        try:
            configured = gpudetect.configured_nodes(load_config(a.config).gpus)
        except ConfigError:
            pass                                                      # no (valid) config yet: that is when this command is most useful
        if not found:
            print("No GPU render node (/dev/dri/renderD*) found: this machine runs models on the cpu.")
        for g in found:
            state = "configured" if g["render_node"] in configured else ("NOT USABLE" if g["usable"] is False else "found, not configured")
            print(f"{g['render_node']}  {g['vendor']} {g['vendor_id']}:{g['device_id']}  pci {g['pci_address'] or '?'}  driver {g['driver'] or '?'}"
                  f"{'  integrated' if g['integrated'] else ''}  [{state}]  backends: {', '.join(g['backends']) or 'none known'}\n    {g['reason']}")
        print("\nPaste into config.yaml once you have checked it (nothing was changed; the node enables no GPU by itself):\n")
        print(gpudetect.gpus_block(found), end="")
        return 0
    if a.command == "gpu-health":
        return _gpu_health_command(a)
    if a.command == "hardware":
        from . import hwconfig
        try:
            result = hwconfig.write(a.config, gpudetect.with_serials(gpudetect.detect()), dry_run=not a.write)      # a string: this function imports Path further down
        except (ConfigError, OSError) as e:
            print(f"ainode hardware: {e}", file=sys.stderr)
            return 1
        print(hwconfig.describe(result, dry_run=not a.write))
        return 0
    if a.command == "identity":
        try:
            lines = identity_report(load_config(a.config))
        except ConfigError as e:
            print(f"ainode: {e}", file=sys.stderr)
            return 1
        print("\n".join(lines))
        return 0
    if a.command == "doctor":
        checks = run_doctor(a.config, token_file=a.token_file, check_port=not a.no_port_check, prove_sudo=a.prove_sudo)
        for c in checks:
            print(f"[{c.status:>4}] {c.name}: {c.detail}")
        return 1 if any(c.status == "fail" for c in checks) else 0
    return _serve(a.config)


if __name__ == "__main__":
    sys.exit(main())

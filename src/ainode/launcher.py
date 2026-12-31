"""Starting and stopping model containers from presets.

Behaviour mirrors the existing NODE_B scripts (flux_ctl.sh + flux_model.sh):
- loading a model first removes the containers that occupy the requested GPUs, then starts the new one;
- the container is published on the model's port and the node waits for /health = 200 (3 minutes by default);
- one container per preset, named <prefix><preset id>.
Difference by design: when the model does not become ready, the new container is removed instead of being left half-started.
"""
from __future__ import annotations

import json
import posixpath
import threading
from contextlib import contextmanager
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import gpuid, inventory, models
from .config import ConfigError, NodeConfig, url_host
from .inventory import LEVELS
from .engines import EngineStore
from .executor import TIMED_OUT, Executor
from .gpubackends import GPU_LABEL, backend_for
from .presets import CommandSpec, Preset


class LaunchError(Exception):
    """The request cannot be carried out; the message says why."""


class BadRequest(LaunchError):
    """Wrong preset, GPU or context: refused before anything runs."""


class Busy(LaunchError):
    pass


class ImageUnavailable(LaunchError):
    """The Docker image is not on this machine (or cannot be checked). Raised before anything is changed."""


ENGINE_BINARY = "/workspace/llama.cpp/build/bin/llama-server"
ENGINE_WORKDIR = "/workspace/llama.cpp"
# name | state | devices | port on this machine: the port comes from docker, so a model that outlived its preset (it was in the node's memory) still has one
CONTAINER_FORMAT = ('{{.Name}}|{{.State.Status}}|{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}'
                    '|{{with index .HostConfig.PortBindings "8080/tcp"}}{{(index . 0).HostPort}}{{end}}')


@dataclass(frozen=True)
class LoadPlan:
    preset_id: str
    gpu: str
    cards: tuple[str, ...]
    context: int
    container: str
    host_port: int
    model_dir: str
    argv: tuple[str, ...]
    image: str = ""
    cpu_exclusive: bool = True
    node_args: tuple[str, ...] = ()                # llama-server arguments written by the node, then the preset's, then the backend's: the last one wins
    preset_args: tuple[str, ...] = ()
    backend_args: tuple[str, ...] = ()
    backend: str = ""
    command: CommandSpec | None = None             # a command preset: argv is its `start`, and nothing runs in docker


@dataclass(frozen=True)
class ContainerInfo:
    name: str
    preset: str
    state: str
    gpus: tuple[str, ...]
    port: int | None


def cards_for(gpu: str, known: list[str]) -> tuple[str, ...]:
    """The concrete cards behind a GPU choice: one card, every configured card for 'both', or the cpu (not a card: it takes no GPU slot)."""
    if gpu == "cpu":
        return ("cpu",)
    known = sorted(known, key=int)
    if gpu == "both":
        if len(known) < 2:
            raise BadRequest("'both' needs at least two GPUs in the node configuration (gpus)")
        return tuple(known)
    if "," in gpu:                                              # an explicit set of cards, for example "1,2": the node's own choice of which ones work together
        parts = gpu.split(",")
        if len(set(parts)) != len(parts) or any(p not in known for p in parts) or len(parts) < 2:
            raise BadRequest(f"gpu '{gpu}' must name two or more different cards of: {', '.join(known) or 'none configured'}")
        return tuple(sorted(parts, key=int))
    if gpu not in known:
        raise BadRequest(f"gpu must be one of: {', '.join(known + ['both'] if len(known) > 1 else known) or 'none configured'} (or cpu, for a preset that lists it)")
    return (gpu,)


class ProfileLoadFailed(LaunchError):
    """A profile load stopped at one step; `steps` says what happened to each (ok, failed, rolled_back, not_run)."""

    def __init__(self, message: str, steps: list[dict]):
        super().__init__(message)
        self.steps = steps


def http_health(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{url_host(host)}:{port}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def http_get(host: str, port: int, path: str, timeout: float = 3.0) -> tuple[int, str] | None:
    """(status, body) of a GET on a model server, or None when it cannot be reached. Only the status of an HTTP error is kept (a body of up to 1 MB is read)."""
    import urllib.error
    try:
        with urllib.request.urlopen(f"http://{url_host(host)}:{port}{path}", timeout=timeout) as r:
            return r.status, r.read(1_000_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return None


def http_post_json(host: str, port: int, path: str, payload: dict, timeout: float = 30.0) -> tuple[int, str] | None:
    """(status, body) of a POST with a JSON body on a model server, or None when it cannot be reached (a long answer may take up to `timeout` seconds)."""
    import urllib.error
    req = urllib.request.Request(f"http://{url_host(host)}:{port}{path}", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(5_000_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return None


class Launcher:
    def __init__(self, config: NodeConfig, presets: dict[str, Preset], executor: Executor,
                 health: Callable[[str, int], bool] = http_health, sleep: Callable[[float], None] | None = None, proc_root: Path | str = "/proc"):
        import time
        self.config, self.presets, self.executor = config, presets, executor
        self.proc_root = Path(proc_root)
        self._health = health
        self._sleep = sleep or time.sleep
        self._lock = threading.Lock()          # one load/stop at a time
        self._stops = 0                        # how many times everything was stopped: a load that sees it change gives up (stop_all does not wait for the lock)
        self._held_for: str | None = None      # what holds the lock when it is not a load or a stop (reserve)
        self.engines = EngineStore(config.engines_file)      # where each image keeps llama-server, as the node registered it

    def busy_message(self) -> str:
        return self._held_for or "another load or stop is in progress"

    @contextmanager
    def reserve(self, why: str):
        """Keep loads and stops out for a moment (the GPU load test, one card at a time); whoever asks meanwhile is told `why`. Raises Busy when one is running."""
        if not self._lock.acquire(blocking=False):
            raise Busy(self.busy_message())
        self._held_for = why
        try:
            yield
        finally:
            self._held_for = None
            self._lock.release()

    # ── planning (pure: nothing runs) ───────────────────────────────────────────────────────────
    def name_of(self, preset_id: str) -> str:
        return f"{self.config.container_prefix}{preset_id}"

    def _cards(self, gpu: str) -> tuple[str, ...]:
        """The cards behind a choice, all of them in the machine: 'both' means the installed ones, and a card that was taken out is refused by name."""
        absent = self.config.absent_cards()
        cards = cards_for(gpu, sorted(set(self.config.gpus) - absent if gpu == "both" else self.config.gpus, key=int))
        gone = [c for c in cards if c in absent]
        if gone:
            raise BadRequest(f"GPU {', '.join(gone)} is not installed in this machine (config.yaml: installed: false). When it is back, run Update hardware and restart the node")
        return cards

    def plan(self, preset_id: str, gpu: str, context: int | None = None) -> LoadPlan:
        preset = self.presets.get(preset_id)
        if preset is None:
            raise BadRequest(f"unknown preset '{preset_id}' (available: {', '.join(sorted(self.presets)) or 'none'})")
        return self.plan_preset(preset, gpu, context)

    def plan_preset(self, preset: Preset, gpu: str, context: int | None = None) -> LoadPlan:
        """The plan for a preset object (one from the preset files, or one the node built from a chosen engine and model: model_load_start)."""
        preset_id = preset.id
        cards = self._cards(gpu)
        if gpu == "cpu" and not preset.allows_cpu:
            raise BadRequest(f"preset '{preset_id}' cannot run on the cpu (it needs \"cpu\" under gpus and an image for the cpu)")
        variant = preset.gpus.get(gpu)
        if preset.gpus and variant is None:
            raise BadRequest(f"preset '{preset_id}' does not allow gpu '{gpu}' (allowed: {', '.join(sorted(preset.gpus))})")
        if preset.command is not None:
            if context is not None:
                raise BadRequest(f"preset '{preset_id}' is started by a command: it has no context to choose")
            spec = preset.command
            return LoadPlan(preset_id, gpu, cards, 0, self.name_of(preset_id), preset.port, "", self._command_argv(spec, spec.start), "", False, command=spec)
        chosen = context if context is not None else (variant.context if variant and variant.context else preset.context)
        if not 512 <= chosen <= preset.context_limit:
            raise BadRequest(f"context {chosen} is outside the allowed range 512..{preset.context_limit} for '{preset_id}'")
        cache = variant.cache if variant and variant.cache else preset.cache
        model_dir = next((f for f in preset.folders if (Path(f) / preset.file).is_file()), None)
        if model_dir is None:
            raise LaunchError(f"model file {preset.file} not found in: {', '.join(preset.folders)}")
        cpu = inventory.cpu_info(self.proc_root)
        try:
            backend = self.config.backend_of(cards)
            if preset.requires_cpu and LEVELS.index(cpu["level"]) < LEVELS.index(preset.requires_cpu):
                raise KeyError(f"this CPU is {cpu['level']}; preset '{preset_id}' needs {preset.requires_cpu} or an image for the {cpu['level']} level")
            image = preset.image_for(backend, cpu["level"])
        except (ConfigError, KeyError) as e:
            raise BadRequest(e.args[0] if isinstance(e, KeyError) else str(e)) from None
        extras = preset.extras_for(backend)
        address = self.config.model_address                    # where the model's own port (no authentication) is reachable
        publish = f"{url_host(address)}:{preset.port}:8080" if address is not None else f"{preset.port}:8080"
        container = self.name_of(preset_id)
        engine, _ = self.engine_of(image)                      # where THIS image keeps llama-server (the public images use /app/llama-server)
        argv = ["docker", "run", f"--name={container}", "--volume", f"{model_dir}:/models:ro", "--network=bridge",
                f"--workdir={posixpath.dirname(engine) if engine else ENGINE_WORKDIR}", "-p", publish]
        argv += self.gpu_args(backend, cards)
        for name, value in extras.env.items():
            argv += ["--env", f"{name}={value}"]
        node_args = ["-m", f"/models/{preset.file}", "--host", "0.0.0.0", "--port", "8080", "--ctx-size", str(chosen),
                     "--cache-type-k", cache.k, "--cache-type-v", cache.v, "--flash-attn", "on", "-ngl", "0" if backend == "cpu" else "99", "--jinja",
                     *(["--threads", str(self.cpu_threads(cpu))] if backend == "cpu" else []), "--parallel", "1", *(["--metrics"] if self.config.model_metrics else [])]
        for volume in models.link_volumes(model_dir, [*node_args, *preset.args, *extras.args]):      # a model moved to another disk and linked here
            argv += ["--volume", volume]
        argv += ["--detach=true", image, engine or ENGINE_BINARY, *node_args, *preset.args, *extras.args]
        return LoadPlan(preset_id, gpu, cards, chosen, container, preset.port, model_dir, tuple(argv), image, preset.cpu_exclusive,
                        tuple(node_args), tuple(preset.args), tuple(extras.args), backend)

    @staticmethod
    def _command_argv(spec: CommandSpec, argv: list[str]) -> tuple[str, ...]:
        """A command of a command preset, run in its folder and with its variables through `env` (the executor takes only an argument list)."""
        prefix = ["env"] + (["-C", spec.workdir] if spec.workdir else []) + [f"{k}={v}" for k, v in spec.env.items()]
        return tuple(prefix + list(argv)) if len(prefix) > 1 else tuple(argv)

    def _command_preset_of(self, name: str) -> Preset | None:
        """The command preset behind a container name, or None for anything else (a docker container, or a name the node does not know)."""
        if not name.startswith(self.config.container_prefix):
            return None
        preset = self.presets.get(name.removeprefix(self.config.container_prefix))
        return preset if preset is not None and preset.command is not None else None

    def _command_answers(self, preset: Preset) -> bool:
        got = http_get(self.host_of(preset.id), preset.port, preset.command.health_path)
        return got is not None and got[0] == 200

    def _remove(self, name: str) -> str | None:
        """Take a model away: `docker rm -f` for a container, the `stop` command for a command preset. None when it is gone, else why it is still there."""
        preset = self._command_preset_of(name)
        if preset is None:
            r = self.executor.run(["docker", "rm", "-f", name])
            if r.ok or "no such container" in r.stderr.lower():
                return None
        else:
            r = self.executor.run(self._command_argv(preset.command, preset.command.stop), timeout=120)
            if r.ok or not self._command_answers(preset):
                return None
        return r.stderr.strip() or f"exit code {r.returncode}"

    def _check_not_stopped(self, stops: int, plan: LoadPlan, started: bool = False) -> None:
        """Everything was stopped (a shutdown, a suspend) since this load began: whatever it started goes away too, and nothing else starts."""
        if self._stops == stops:
            return
        if started:
            self._remove(plan.container)
        raise LaunchError(f"{plan.preset_id} was not loaded: every model was stopped meanwhile (the machine is being shut down or suspended)")

    def engine_of(self, image: str) -> tuple[str | None, str]:
        """Where `image` keeps the engine and who said so: (path, "config") from engine_paths in config.yaml, (path, "registered") from the node's own
        engines.json, or (None, "default") for the node's own images (ENGINE_BINARY). config.yaml wins."""
        if image in self.config.engine_paths:
            return self.config.engine_paths[image], "config"
        registered = self.engines.get(image)
        return (registered, "registered") if registered else (None, "default")

    def cpu_threads(self, cpu: dict | None = None) -> int:
        """--threads for a model on the cpu: the configured number, else physical cores - 1; at least 1 and never more than the logical cores."""
        cpu = cpu or inventory.cpu_info(self.proc_root)
        logical = cpu["logical_cores"] or 1
        wanted = self.config.cpu_threads or max(1, (cpu["physical_cores"] or logical) - 1)
        return max(1, min(wanted, logical))

    def gpu_args(self, backend: str, cards: tuple[str, ...]) -> list[str]:
        """The part of `docker run` that hands the cards over (see gpubackends.py); nothing from /dev/dri is passed for nvidia."""
        return backend_for(backend, self.config, self.executor).docker_args(cards)

    def _probe_host(self) -> str:
        """Where this node can reach a model it just published: the published address, or loopback when that is every interface."""
        address = self.config.model_address
        if address is None:
            return "127.0.0.1"
        if address.is_unspecified:
            return "::1" if address.version == 6 else "127.0.0.1"
        return str(address)

    def host_of(self, preset_id: str | None) -> str:
        """Where the model of this preset answers: the address its command says, else the one every model is published on."""
        command = getattr(self.presets.get(preset_id), "command", None)
        return command.host if command is not None and command.host else self._probe_host()

    def image_problem(self, image: str) -> str | None:
        """Why `image` cannot be used on this machine (one `docker image inspect`), or None when it is here."""
        r = self.executor.run(["docker", "image", "inspect", "--format", "{{.Id}}", image])         # the id only, not the full JSON
        if r.ok:
            return None
        why = r.stderr.strip() or f"exit code {r.returncode}"
        if "no such image" in why.lower():
            return f"image '{image}' is not available on this machine (docker pull or build it first)"
        return f"could not check image '{image}': {why}"

    def check_images(self, plans: list[LoadPlan]) -> None:
        """Refuse, before anything is freed or started, a plan whose Docker image is not on this machine.
        One `docker image inspect` per distinct image; nothing is changed when this raises."""
        problems = [p for p in (self.image_problem(image) for image in dict.fromkeys(p.image for p in plans if p.image)) if p]
        if problems:
            raise ImageUnavailable("; ".join(problems) + ". Nothing was changed.")

    # ── what is running ─────────────────────────────────────────────────────────────────────────
    def _exited(self, container: str) -> bool:
        """True when docker says the container is no longer running (it exited or died); anything else, including docker not answering, is False."""
        r = self.executor.run(["docker", "inspect", "--format", "{{.State.Status}}", container])
        return r.ok and r.stdout.strip() in ("exited", "dead")

    def containers(self, running_only: bool = False) -> list[ContainerInfo]:
        flags = [] if running_only else ["-a"]
        r = self.executor.run(["docker", "ps", *flags, "--filter", f"name=^{self.config.container_prefix}", "--format", "{{.Names}}"])
        names = [n for n in r.stdout.split() if n.startswith(self.config.container_prefix)] if r.ok else []
        out = self._command_containers()
        if not names:
            return out
        r = self.executor.run(["docker", "inspect", "--format",
                               CONTAINER_FORMAT, *names])
        labels = self._gpu_labels(names)
        for line in r.stdout.splitlines() if r.ok else []:
            name, _, rest = line.partition("|")
            state, _, devices = rest.partition("|")
            devices, _, published = devices.partition("|")
            published = published.strip()
            name = name.lstrip("/")
            label = labels.get(name, "")
            pid = name.removeprefix(self.config.container_prefix)
            preset = self.presets.get(pid)
            labelled = set(label.strip().split(","))
            used = tuple(k for k in sorted(self.config.gpus, key=int)
                         if (self.config.spec_for(k).backend == "nvidia" and k in labelled)
                         or (self.config.spec_for(k).backend != "nvidia" and any(d in devices.split() for d in gpuid.identifying_nodes(self.config.gpus[k]))))
            used += ("cpu",) if "cpu" in labelled else ()
            out.append(ContainerInfo(name, pid, state, used, int(published) if published.isdigit() else preset.port if preset else None))
        return out

    def _command_containers(self) -> list[ContainerInfo]:
        """The command presets whose server answers now, shown like a running container (name, cards, port). A card the preset names and the machine does not have is left out."""
        out = []
        here = set(self.config.gpus) - self.config.absent_cards() | {"cpu"}
        for p in self.presets.values():
            if p.command is None or not self._command_answers(p):
                continue
            named = {c for k in p.gpus for c in (here - {"cpu"} if k == "both" else k.split(","))} & here
            cards = tuple(sorted(named, key=lambda c: (c == "cpu", c if c == "cpu" else int(c))))
            out.append(ContainerInfo(self.name_of(p.id), p.id, "running", cards, p.port))
        return out

    def _gpu_labels(self, names: list[str]) -> dict[str, str]:
        """Which cards each nvidia container holds (its label); asked only when the node has an nvidia card."""
        if not (any(self.config.spec_for(k).backend == "nvidia" for k in self.config.gpus) or any(p.allows_cpu for p in self.presets.values())):
            return {}
        r = self.executor.run(["docker", "inspect", "--format", '{{.Name}}|{{index .Config.Labels "' + GPU_LABEL + '"}}', *names])
        out = {}
        for line in r.stdout.splitlines() if r.ok else []:
            name, _, label = line.partition("|")
            out[name.lstrip("/")] = label
        return out

    # ── actions ─────────────────────────────────────────────────────────────────────────────────
    def load(self, plan: LoadPlan, progress: Callable[[str], None] = lambda phase: None) -> dict:
        stops = self._stops
        if not self._lock.acquire(blocking=False):
            raise Busy(self.busy_message())
        try:
            return self._load_locked(plan, stops, progress)
        finally:
            self._lock.release()

    def load_many(self, plans: list[LoadPlan], progress: Callable[[str], None] = lambda phase: None,
                  on_step: Callable[[int, LoadPlan, str, str | None], None] = lambda *a: None) -> list[dict]:
        """Load several plans one after the other under a single lock (nothing can slip in between).
        If a step fails, the containers started by THIS call are removed again; other GPUs are never touched."""
        stops = self._stops
        if not self._lock.acquire(blocking=False):
            raise Busy(self.busy_message())
        try:
            self.check_images(plans)                               # every step's image, before the first step starts
            steps = [{"step": i, "preset": p.preset_id, "gpu": p.gpu, "status": "not_run"} for i, p in enumerate(plans, 1)]
            for i, plan in enumerate(plans, 1):
                progress(f"step {i}/{len(plans)}: {plan.preset_id} on gpu {plan.gpu}")
                try:
                    steps[i - 1].update(status="ok", **self._load_locked(plan, stops, check_image=False))
                    on_step(i, plan, "ok", None)
                except LaunchError as e:
                    steps[i - 1].update(status="failed", error=str(e))
                    on_step(i, plan, "failed", str(e))
                    for done in reversed([s for s in steps[:i - 1] if s["status"] == "ok"]):
                        if (why := self._remove(done["container"])) is not None:
                            done["error"] = f"could not be removed again, it is still running: {why}"
                            continue
                        done["status"] = "rolled_back"
                        on_step(done["step"], plans[done["step"] - 1], "rolled_back", None)
                    raise ProfileLoadFailed(f"step {i}/{len(plans)} ({plan.preset_id} on gpu {plan.gpu}) failed: {e}", steps) from None
            return steps
        finally:
            self._lock.release()

    def _load_locked(self, plan: LoadPlan, stops: int, progress: Callable[[str], None] = lambda phase: None, check_image: bool = True) -> dict:
        if check_image:
            self.check_images([plan])                              # before freeing anything: a missing image must not cost a running model
        progress("freeing the requested GPUs")
        freed = []
        for c in self.containers(running_only=True):
            if c.name == plan.container:
                continue
            holds_port = c.port is not None and c.port == plan.host_port     # on another card, but the new model could not bind the port
            if not set(c.gpus) & set(plan.cards) and not holds_port:
                continue
            if plan.cards == ("cpu",) and not plan.cpu_exclusive and not holds_port:
                continue                                          # this preset shares the cpu with the others
            if (why := self._remove(c.name)) is not None:            # its card is not free: a second model on it would fail or slow both down
                raise LaunchError(f"{plan.preset_id} was not loaded: could not stop {c.name}, which holds what it needs: {why}")
            freed.append(c.name)
        self._check_not_stopped(stops, plan)
        if plan.command is not None:
            return self._start_command(plan, stops, freed, progress)
        progress("starting the container")
        self.executor.run(["docker", "rm", "-f", plan.container])          # replace our own previous one, if any
        r = self.executor.run(plan.argv, timeout=120)
        if not r.ok:
            self.executor.run(["docker", "rm", "-f", plan.container])      # docker leaves it created when only the start failed (a port in use, a card that is gone)
            raise LaunchError(f"could not start {plan.container}: {r.stderr.strip() or 'exit code ' + str(r.returncode)}")
        self._check_not_stopped(stops, plan, started=True)
        progress("waiting for the model to answer /health")
        host = self._probe_host()
        interval = self.config.health_interval_seconds
        steps = max(1, round(self.config.load_timeout_seconds / interval)) if interval else 1
        gave_up = False
        for n in range(1, steps + 1):
            self._sleep(interval)
            self._check_not_stopped(stops, plan, started=True)
            if self._exited(plan.container):                               # the engine gave up (unknown architecture, no memory ...): no reason to wait for /health
                gave_up = True
                break
            if self._health(host, plan.host_port):
                return {"ready": True, "preset": plan.preset_id, "gpu": plan.gpu, "port": plan.host_port,
                        "context": plan.context, "container": plan.container, "stopped": freed,
                        "address": str(self.config.model_address) if self.config.model_address is not None else "all interfaces",
                        "seconds": round(n * interval, 1)}
        logs = self.executor.run(["docker", "logs", "--tail", "15", plan.container])
        self.executor.run(["docker", "rm", "-f", plan.container])          # never leave a half-started container behind
        raise LaunchError(f"{plan.preset_id} {'stopped on its own' if gave_up else 'was not ready after ' + str(self.config.load_timeout_seconds) + 's'} and was removed. "
                          f"Last log lines:\n{(logs.stdout + logs.stderr).strip()}")

    def _start_command(self, plan: LoadPlan, stops: int, freed: list[str], progress: Callable[[str], None]) -> dict:
        spec = plan.command
        if plan.container not in freed and self._command_answers(self.presets[plan.preset_id]):
            self.executor.run(self._command_argv(spec, spec.stop), timeout=120)      # a copy of itself is already running: replace it, as a container is replaced
        progress("starting the command")
        r = self.executor.run(plan.argv, timeout=max(120, spec.timeout_seconds or 0))
        if not r.ok:
            if r.returncode == TIMED_OUT:                                            # cut off half way: what it had started may still be coming up
                self.executor.run(self._command_argv(spec, spec.stop), timeout=120)
            said = "\n".join(t for t in (r.stdout.strip(), r.stderr.strip()) if t)      # both: a script may print its reason on one and a tool it calls a detail on the other
            raise LaunchError(f"could not start {plan.preset_id}: {said or 'exit code ' + str(r.returncode)}")
        self._check_not_stopped(stops, plan, started=True)
        progress("waiting for the server to answer " + spec.health_path)
        interval = self.config.health_interval_seconds
        limit = spec.timeout_seconds or self.config.load_timeout_seconds
        steps = max(1, round(limit / interval)) if interval else 1
        preset = self.presets[plan.preset_id]
        for n in range(1, steps + 1):
            self._sleep(interval)
            self._check_not_stopped(stops, plan, started=True)
            if self._command_answers(preset):
                return {"ready": True, "preset": plan.preset_id, "gpu": plan.gpu, "port": plan.host_port, "context": 0, "container": plan.container,
                        "stopped": freed, "command": True, "address": spec.host or str(self.config.model_address) if self.config.model_address is not None else "all interfaces",
                        "seconds": round(n * interval, 1)}
        self.executor.run(self._command_argv(spec, spec.stop), timeout=120)          # never leave a half-started server behind
        raise LaunchError(f"{plan.preset_id} was not ready after {limit}s and was stopped (GET {spec.health_path} on port {plan.host_port} never answered 200)."
                          + (f" See its log: {spec.log}" if spec.log else ""))

    def _require_known(self, preset_id: str) -> None:
        """A preset the node knows, or a container of its own that outlived it (a model loaded with model_load_start before a restart: its preset lived in memory)."""
        if preset_id in self.presets or any(c.preset == preset_id for c in self.containers()):
            return
        raise BadRequest(f"unknown preset '{preset_id}' (available: {', '.join(sorted(self.presets)) or 'none'})")

    def stop(self, preset_id: str) -> dict:
        self._require_known(preset_id)
        if not self._lock.acquire(blocking=False):
            raise Busy(self.busy_message())
        try:
            name = self.name_of(preset_id)
            if self._command_preset_of(name) is not None:
                if (why := self._remove(name)) is not None:
                    raise LaunchError(f"could not stop {name}: {why}")
                return {"stopped": name}
            r = self.executor.run(["docker", "rm", "-f", name])
            if not r.ok:
                raise LaunchError(r.stderr.strip() or f"could not stop {name}")
            return {"stopped": name}
        finally:
            self._lock.release()

    def stop_names(self, names: list[str]) -> dict:
        """Remove the named containers that exist (a profile stop). Under the same lock as a load."""
        if not self._lock.acquire(blocking=False):
            raise Busy(self.busy_message())
        try:
            existing = {c.name for c in self.containers()}
            stopped = [n for n in names if n in existing]
            failed = [f"{n}: {why}" for n in stopped if (why := self._remove(n)) is not None]
            if failed:
                raise LaunchError(f"could not stop {'; '.join(failed)}")
            return {"stopped": stopped, "not_found": [n for n in names if n not in existing]}
        finally:
            self._lock.release()

    def stop_all(self) -> list[str]:
        """Stop every model, for a shutdown or a suspend: at once, also while a load is running. That load sees it and gives up, taking away what it had started. -> the ones that are gone."""
        self._stops += 1
        return [c.name for c in self.containers(running_only=True) if self._remove(c.name) is None]

    def logs(self, preset_id: str, lines: int = 40) -> dict:
        self._require_known(preset_id)
        preset = self.presets.get(preset_id)
        if preset is not None and preset.command is not None:
            log = preset.command.log
            if not log:
                return {"preset": preset_id, "log": "this command preset has no log file set (command.log in its preset file)"}
            r = self.executor.run(["tail", "-n", str(max(1, min(lines, 500))), log])
            return {"preset": preset_id, "log": (r.stdout + r.stderr).strip()}
        r = self.executor.run(["docker", "logs", "--tail", str(max(1, min(lines, 500))), self.name_of(preset_id)])
        return {"preset": preset_id, "log": (r.stdout + r.stderr).strip()}
